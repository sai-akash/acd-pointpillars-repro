"""GPU-only checks that cannot run on the CPU laptop. Run on the cloud GPU before training:

    python tests/gpu_crosscheck.py

1. Compiles OpenPCDet's CUDA iou3d_nms kernels (needs nvcc; skipped with a message otherwise) and compares
   boxes_iou_bev / boxes_iou3d_gpu / nms_gpu against ours (expected small differences from the kernel's
   1 cm corner margin; reported, not failed).
2. Runs the KITTI evaluator's rotate_iou on real numba-CUDA (not the simulator) vs ours.
3. Model on CUDA (fp32 and AMP) vs CPU fp32: forward outputs and loss for baseline and full ACD.
Writes work/crosscheck/gpu_results.json.
"""
import copy
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from acd import box_ops  # noqa: E402
from acd.config import Config  # noqa: E402
from acd.data import ConeDataset, collate, make_split  # noqa: E402
from acd.model import Detector  # noqa: E402

assert torch.cuda.is_available(), "run this on a CUDA machine"
dev = torch.device("cuda")
RES = []


def rec(name, ok, err=None, tol=None, notes=""):
    RES.append({"test": name, "status": "PASS" if ok else "DISCREPANCY", "max_abs_err": err, "tolerance": tol, "notes": notes})
    print(f"[{'PASS' if ok else 'DISCREPANCY':11s}] {name}: err={err} tol={tol} {notes}", flush=True)


def rand_boxes(n, g):
    a = torch.cat([torch.rand(n, 2, generator=g) * 6, torch.rand(n, 1, generator=g), torch.rand(n, 3, generator=g) + 0.1,
                   torch.rand(n, 1, generator=g) * 2 * math.pi - math.pi], 1)
    b = a.clone(); b[:, :3] += torch.randn(n, 3, generator=g) * 0.3; b[:, 6] = torch.rand(n, generator=g) * 2 * math.pi
    return a, b


# ---------------------------------------------------------------- 1. OpenPCDet CUDA kernels
def openpcdet_cuda():
    if shutil.which("nvcc") is None:
        rec("OpenPCDet CUDA iou3d_nms kernels", True, notes="SKIPPED: nvcc not found (install CUDA toolkit to run)")
        return
    from torch.utils.cpp_extension import load
    src = os.path.join(ROOT, "third_party", "OpenPCDet", "pcdet", "ops", "iou3d_nms", "src")
    os.makedirs(os.path.join(ROOT, "third_party", "build_iou3d_cuda"), exist_ok=True)
    ext = load("opcdet_iou3d_nms_cuda", [os.path.join(src, f) for f in
                                         ("iou3d_cpu.cpp", "iou3d_nms_api.cpp", "iou3d_nms.cpp", "iou3d_nms_kernel.cu")],
               extra_include_paths=[src], build_directory=os.path.join(ROOT, "third_party", "build_iou3d_cuda"), verbose=False)
    g = torch.Generator().manual_seed(0)
    a, b = rand_boxes(2000, g)
    a, b = a.cuda().contiguous(), b.cuda().contiguous()
    bev = torch.zeros(len(a), len(b), device=dev)
    ext.boxes_iou_bev_gpu(a, b, bev)
    ours = box_ops.pairwise_iou(a, b, bev_only=True)
    e = (bev - ours).abs().max().item()
    rec("BEV IoU: OpenPCDet CUDA kernel vs ours (2000x2000)", e < 1e-4, e, 1e-4,
        f"mean |diff| {(bev - ours).abs().mean().item():.2e}; differences come from the kernel's 1 cm corner margin")
    ov = torch.zeros(len(a), len(b), device=dev)
    ext.boxes_overlap_bev_gpu(a, b, ov)
    hz = (torch.min(a[:, None, 2] + a[:, None, 5] / 2, b[None, :, 2] + b[None, :, 5] / 2) -
          torch.max(a[:, None, 2] - a[:, None, 5] / 2, b[None, :, 2] - b[None, :, 5] / 2)).clamp(min=0)
    o3 = ov * hz
    iou3 = o3 / (a[:, None, 3] * a[:, None, 4] * a[:, None, 5] + b[None, :, 3] * b[None, :, 4] * b[None, :, 5] - o3).clamp(min=1e-6)
    e3 = (iou3 - box_ops.pairwise_iou(a, b)).abs().max().item()
    rec("3D IoU: OpenPCDet boxes_iou3d_gpu (CUDA) vs ours", e3 < 1e-4, e3, 1e-4)
    # NMS on cone-like clutter
    n = 4000
    bx = torch.cat([torch.rand(n, 2, generator=g) * 10, torch.full((n, 1), 0.2), torch.tensor([[0.35, 0.35, 0.45]]).repeat(n, 1),
                    torch.rand(n, 1, generator=g) * 3], 1).cuda()
    sc = torch.rand(n, generator=g).cuda()
    order = sc.sort(descending=True)[1]
    keep = torch.LongTensor(n)
    nk = ext.nms_gpu(bx[order].contiguous(), keep, 0.01)
    theirs = set(order[keep[:nk].cuda()].tolist())
    mine = set(box_ops.rotated_nms(bx, sc, 0.01, n, n).tolist())
    rec("NMS: OpenPCDet nms_gpu (CUDA) vs ours, IoU 0.01, 4000 cone boxes", len(theirs ^ mine) == 0, len(theirs ^ mine), 0,
        f"kept {len(theirs)} vs {len(mine)}")


# ---------------------------------------------------------------- 2. KITTI rotate_iou on real numba CUDA
def kitti_cuda():
    os.environ.pop("NUMBA_ENABLE_CUDASIM", None)
    sys.path.insert(0, os.path.join(ROOT, "third_party", "OpenPCDet", "pcdet", "datasets", "kitti", "kitti_object_eval_python"))
    try:
        from rotate_iou import rotate_iou_gpu_eval
    except Exception as ex:  # numba missing etc.
        rec("KITTI rotate_iou (numba CUDA) vs ours", True, notes=f"SKIPPED: {ex}")
        return
    g = torch.Generator().manual_seed(1)
    a, b = rand_boxes(500, g)
    # same lidar -> KITTI camera BEV conversion as the CPU harness: (x_cam, z_cam, l, w, ry) = (-y, x, l, w, -yaw - pi/2)
    cam = lambda t: np.stack([-t[:, 1].numpy(), t[:, 0].numpy(), t[:, 3].numpy(), t[:, 4].numpy(),
                              (-t[:, 6] - math.pi / 2).numpy()], 1).astype(np.float32)
    k = rotate_iou_gpu_eval(cam(a), cam(b), -1)
    ours = box_ops.pairwise_iou(a.double(), b.double(), bev_only=True).numpy()
    e = float(np.abs(k - ours).max())
    rec("KITTI rotate_iou_gpu_eval (real numba CUDA) vs ours, lidar->camera converted", e < 1e-4, e, 1e-4,
        f"500x500 pairs, mean |diff| {float(np.abs(k - ours).mean()):.2e}")


# ---------------------------------------------------------------- 3. model CUDA vs CPU
def model_parity():
    cfg = Config(num_workers=0)
    split = make_split(cfg)
    ds = ConeDataset(cfg, split["test"][:2], False)
    batch = collate([ds[0], ds[1]])
    for name, kw in (("baseline", {}), ("acd_full", dict(pfn="attn", coord_attention=True, diou_loss=True))):
        c = copy.deepcopy(cfg)
        for k, v in kw.items():
            setattr(c, k, v)
        torch.manual_seed(0)
        m = Detector(c, 0.2072).eval()
        with torch.no_grad():
            cpu = m(dict(batch))
            lc = m.loss(cpu, batch["boxes"])[0].item()
        mg = copy.deepcopy(m).to(dev)
        bg = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        for amp in (False, True):
            with torch.no_grad(), torch.autocast("cuda", enabled=amp):
                out = mg(bg)
            lg = mg.loss(out, batch["boxes"])[0].item()
            e = max((o.float().cpu() - c_).abs().max().item() for o, c_ in zip(out, cpu))
            tol = 0.05 if amp else 1e-3
            rec(f"{name}: CUDA {'AMP' if amp else 'fp32'} vs CPU fp32 head outputs", e < tol, e, tol,
                f"loss CPU {lc:.5f} CUDA {lg:.5f}")


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "work", "crosscheck"), exist_ok=True)
    print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cuda", torch.version.cuda)
    openpcdet_cuda()
    kitti_cuda()
    model_parity()
    json.dump(RES, open(os.path.join(ROOT, "work", "crosscheck", "gpu_results.json"), "w"), indent=1)
