"""Numerical cross-check of the pure-PyTorch implementation against official OpenPCDet code.

Runs OpenPCDet's own Python modules (third_party/OpenPCDet, git submodule pinned at commit 233f849) on CPU,
with matched weights and identical synthetic inputs, plus OpenPCDet's CPU rotated-IoU kernel compiled
from pcdet/ops/iou3d_nms/src/iou3d_cpu.cpp, and the official KITTI evaluator (numba CUDA simulator).

Run with the isolated venv:   third_party/.venv/bin/python tests/crosscheck_openpcdet.py
Writes work/crosscheck/results.json. Every entry says whether it is NUMERICAL (executed) or
INSPECTION (source reading) and gives max error and tolerance.
"""
import copy
import importlib
import json
import math
import os
import sys
import types

os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")   # run KITTI eval's CUDA rotate-IoU kernel on CPU

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPC = os.path.join(ROOT, "third_party", "OpenPCDet")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party"))
torch.manual_seed(0)
np.random.seed(0)

# ------------------------------------------------------------------ OpenPCDet import shim (CPU only)
from build_iou3d_cpu import build as build_iou3d_cpu   # noqa: E402

_ext = build_iou3d_cpu()


def _pkg(name):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(OPC, *name.split("."))]
    sys.modules[name] = m


for _n in ["pcdet", "pcdet.models", "pcdet.models.backbones_3d", "pcdet.models.backbones_3d.vfe",
           "pcdet.models.backbones_2d", "pcdet.models.backbones_2d.map_to_bev", "pcdet.models.dense_heads",
           "pcdet.models.dense_heads.target_assigner", "pcdet.models.model_utils", "pcdet.utils", "pcdet.ops",
           "pcdet.ops.iou3d_nms", "pcdet.ops.roiaware_pool3d", "pcdet.datasets", "pcdet.datasets.kitti",
           "pcdet.datasets.kitti.kitti_object_eval_python"]:
    _pkg(_n)
sys.modules["SharedArray"] = types.ModuleType("SharedArray")
sys.modules["pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda"] = types.ModuleType("roiaware_pool3d_cuda")
_cu = types.ModuleType("iou3d_nms_cuda")
_cu.boxes_iou_bev_cpu = _ext.boxes_iou_bev_cpu
_cu.boxes_aligned_iou_bev_cpu = _ext.boxes_aligned_iou_bev_cpu
sys.modules["pcdet.ops.iou3d_nms.iou3d_nms_cuda"] = _cu
torch.Tensor.cuda = lambda self, *a, **k: self        # OpenPCDet calls .cuda() when building anchors

from easydict import EasyDict  # noqa: E402

pillar_vfe = importlib.import_module("pcdet.models.backbones_3d.vfe.pillar_vfe")
pp_scatter = importlib.import_module("pcdet.models.backbones_2d.map_to_bev.pointpillar_scatter")
bev_backbone = importlib.import_module("pcdet.models.backbones_2d.base_bev_backbone")
anchor_gen = importlib.import_module("pcdet.models.dense_heads.target_assigner.anchor_generator")
assigner_mod = importlib.import_module("pcdet.models.dense_heads.target_assigner.axis_aligned_target_assigner")
coder_mod = importlib.import_module("pcdet.utils.box_coder_utils")
head_mod = importlib.import_module("pcdet.models.dense_heads.anchor_head_single")
nms_utils = importlib.import_module("pcdet.models.model_utils.model_nms_utils")
iou3d_utils = importlib.import_module("pcdet.ops.iou3d_nms.iou3d_nms_utils")

from acd import box_ops  # noqa: E402
from acd.config import Config  # noqa: E402
from acd.model import BEVBackbone, CoordAttention, Detector, PillarFeatureNet, decode, encode, scatter  # noqa: E402

RESULTS = []


def record(name, kind, ok, max_err=None, tol=None, notes=""):
    RESULTS.append({"test": name, "kind": kind, "status": "PASS" if ok else "DISCREPANCY",
                    "max_abs_err": None if max_err is None else float(max_err), "tolerance": tol, "notes": notes})
    tag = "PASS" if ok else "DISCREPANCY"
    print(f"[{tag:11s}] {kind:10s} {name}: max_err={max_err} tol={tol} {notes}", flush=True)


def maxerr(a, b):
    return (a.double() - b.double()).abs().max().item() if a.numel() else 0.0


cfg = Config()
NX, NY = cfg.grid_size
VZ = cfg.pc_range[5] - cfg.pc_range[2]
STRIDE = cfg.layer_strides[0] // cfg.upsample_strides[0]
FX, FY = NX // STRIDE, NY // STRIDE
ANCHOR_Z = 0.2072


def opc_anchor_cfg(align_center):
    l, w, h = cfg.anchor_size
    return [{"class_name": "cone", "anchor_sizes": [[l, w, h]], "anchor_rotations": list(cfg.anchor_rotations),
             "anchor_bottom_heights": [ANCHOR_Z - h / 2], "align_center": align_center, "feature_map_stride": STRIDE,
             "matched_threshold": cfg.pos_iou, "unmatched_threshold": cfg.neg_iou}]


def opc_anchors(align_center):
    gen = anchor_gen.AnchorGenerator(cfg.pc_range, opc_anchor_cfg(align_center))
    a, _ = gen.generate_anchors([np.array([FX, FY])])
    return a[0]                     # (1, FY, FX, 1, n_rot, 7)


def random_voxels(P, N=32, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = cfg.pc_range
    lin = torch.randperm(NX * NY, generator=g)[:P]
    iy, ix = lin // NX, lin % NX
    b = torch.randint(0, B, (P,), generator=g)
    num = torch.randint(1, N + 1, (P,), generator=g)
    vox = torch.zeros(P, N, 4)
    u = torch.rand(P, N, 4, generator=g)
    vox[..., 0] = r[0] + (ix[:, None] + u[..., 0]) * cfg.pillar_xy
    vox[..., 1] = r[1] + (iy[:, None] + u[..., 1]) * cfg.pillar_xy
    vox[..., 2] = r[2] + u[..., 2] * VZ
    vox[..., 3] = u[..., 3]
    vox[torch.arange(N)[None] >= num[:, None]] = 0
    return vox, num, torch.stack([b, iy, ix], 1).int()


def randomize_bn(module, seed=0):
    g = torch.Generator().manual_seed(seed)
    for m in module.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.running_mean.copy_(torch.randn(m.running_mean.shape, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(m.running_var.shape, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.weight.shape, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(m.bias.shape, generator=g) * 0.1)


# ================================================================== 1. pillar feature encoding
def test_pfn():
    vox, num, c3 = random_voxels(3000)
    ours = PillarFeatureNet(cfg)
    theirs = pillar_vfe.PillarVFE(EasyDict(WITH_DISTANCE=False, USE_ABSLOTE_XYZ=True, USE_NORM=True, NUM_FILTERS=[64]),
                                  num_point_features=4, voxel_size=[cfg.pillar_xy, cfg.pillar_xy, VZ],
                                  point_cloud_range=cfg.pc_range)
    randomize_bn(theirs)
    ours.linear.weight.data.copy_(theirs.pfn_layers[0].linear.weight.data)
    ours.norm.load_state_dict(theirs.pfn_layers[0].norm.state_dict())
    c4 = torch.stack([c3[:, 0], torch.zeros_like(c3[:, 0]), c3[:, 1], c3[:, 2]], 1)
    for mode in ("eval", "train"):
        getattr(ours, mode)(); getattr(theirs, mode)()
        a = ours(vox.clone(), num, c3)
        bt = theirs({"voxels": vox.clone(), "voxel_num_points": num, "voxel_coords": c4})["pillar_features"]
        record(f"PFN (max) vs PillarVFE, BN {mode}", "NUMERICAL", maxerr(a, bt) < 1e-5, maxerr(a, bt), 1e-5,
               f"in-dim 10 both, out {tuple(a.shape)} vs {tuple(bt.shape)}")


# ================================================================== 2. scatter / BEV convention
def test_scatter():
    P = 4000
    vox, num, c3 = random_voxels(P, B=3, seed=1)
    feat = torch.randn(P, 64)
    ours = scatter(feat, c3, 3, NX, NY)
    c4 = torch.stack([c3[:, 0], torch.zeros_like(c3[:, 0]), c3[:, 1], c3[:, 2]], 1)
    theirs = pp_scatter.PointPillarScatter(EasyDict(NUM_BEV_FEATURES=64), grid_size=[NX, NY, 1])(
        {"pillar_features": feat, "voxel_coords": c4})["spatial_features"]
    record("Scatter vs PointPillarScatter", "NUMERICAL", torch.equal(ours, theirs), maxerr(ours, theirs), 0.0,
           f"BEV tensor {tuple(ours.shape)} = (B, C, ny, nx)")
    # convention: pillar at metric (x,y) lands at canvas[.., iy, ix]; anchor above it has the same (x,y)
    from acd.data import voxelize
    pts = np.array([[12.34, -3.21, 0.3, 0.5]], np.float32)
    v, n, c = voxelize(pts, cfg, False, np.random.default_rng(0))
    iy, ix = int(c[0, 0]), int(c[0, 1])
    m = Detector(cfg, ANCHOR_Z)
    a = m.anchors.view(FY, FX, -1, 7)[iy // STRIDE, ix // STRIDE, 0]
    ok = abs(a[0] - 12.34) <= cfg.pillar_xy * STRIDE and abs(a[1] + 3.21) <= cfg.pillar_xy * STRIDE
    record("BEV convention: point -> pillar (iy,ix) -> anchor (x,y)", "NUMERICAL", bool(ok),
           float(max(abs(a[0] - 12.34), abs(a[1] + 3.21))), cfg.pillar_xy * STRIDE,
           f"point (12.34,-3.21) -> pillar ({iy},{ix}) -> anchor ({a[0]:.3f},{a[1]:.3f}); dim2=y, dim3=x")


# ================================================================== 3. backbone
def test_backbone():
    bcfg = EasyDict(LAYER_NUMS=cfg.layer_nums, LAYER_STRIDES=cfg.layer_strides, NUM_FILTERS=cfg.num_filters,
                    UPSAMPLE_STRIDES=cfg.upsample_strides, NUM_UPSAMPLE_FILTERS=cfg.upsample_filters)
    theirs = bev_backbone.BaseBEVBackbone(bcfg, input_channels=64)
    randomize_bn(theirs, 3)
    ours = BEVBackbone(cfg)
    missing, unexpected = ours.load_state_dict(theirs.state_dict(), strict=True), None
    x = torch.randn(2, 64, 64, 80)
    for mode in ("eval", "train"):
        getattr(ours, mode)(); getattr(theirs, mode)()
        a = ours(x)
        b = theirs({"spatial_features": x})["spatial_features_2d"]
        record(f"Backbone vs BaseBEVBackbone (strict state_dict load), BN {mode}", "NUMERICAL",
               maxerr(a, b) < 1e-4, maxerr(a, b), 1e-4, f"out {tuple(a.shape)}")
    ours.eval()
    with torch.no_grad():
        full = ours(torch.zeros(1, 64, NY, NX))
    exp = (1, sum(cfg.upsample_filters), NY // STRIDE, NX // STRIDE)
    record("Backbone full-size feature map shape", "NUMERICAL", tuple(full.shape) == exp, None, None,
           f"input (1,64,{NY},{NX}) -> {tuple(full.shape)}, expected {exp}; params identical: "
           f"{sum(p.numel() for p in ours.parameters())} vs {sum(p.numel() for p in theirs.parameters())}")


# ================================================================== 4. anchors
def test_anchors():
    m = Detector(cfg, ANCHOR_Z)
    for ac in (True, False):
        t = opc_anchors(ac).reshape(-1, 7)
        same_shape = t.shape == m.anchors.shape
        e = maxerr(t, m.anchors) if same_shape else float("inf")
        if ac != cfg.anchor_align_center:
            m2 = Detector(copy.deepcopy(cfg).__class__(**{**cfg.to_dict(), "anchor_align_center": ac}), ANCHOR_Z)
            e = maxerr(t, m2.anchors)
        record(f"Anchors vs AnchorGenerator(align_center={ac})", "NUMERICAL", e < 1e-4, e, 1e-4,
               f"ours align_center={cfg.anchor_align_center}; layout (y, x, rot) both; "
               f"OpenPCDet KITTI PointPillars config uses align_center=False")


# ================================================================== 5. target assignment
def _assigner():
    return assigner_mod.AxisAlignedTargetAssigner(
        EasyDict(ANCHOR_GENERATOR_CONFIG=opc_anchor_cfg(False), TARGET_ASSIGNER_CONFIG=EasyDict(
            POS_FRACTION=-1.0, SAMPLE_SIZE=512, NORM_BY_NUM_EXAMPLES=False, MATCH_HEIGHT=False, BOX_CODER="ResidualCoder")),
        class_names=["cone"], box_coder=coder_mod.ResidualCoder(code_size=7), match_height=False)


def gt_cases(anchors_flat):
    """Real levelled test frames + adversarial synthetic cases."""
    from acd.data import load_frame
    split = json.load(open(os.path.join(ROOT, cfg.split_file)))
    cases = {}
    for sid in split["test"][::77][:4]:
        _, b, _ = load_frame(cfg, sid)
        cases[f"real {sid}"] = torch.from_numpy(b)
    a = anchors_flat
    exact = a[[1000, 52345, 120000], :].clone()
    between = exact.clone(); between[:, 0] += 0.05; between[:, 1] += 0.05
    rot45 = exact.clone(); rot45[:, 6] = math.pi / 4; rot45[:, 0] += 0.02
    tiny = exact.clone(); tiny[:, 3] = 0.02                          # like frame_000704
    big = exact.clone(); big[:, 3:5] = 1.2
    overlap = torch.cat([exact[:1], exact[:1] + torch.tensor([0.12, 0, 0, 0, 0, 0, 0])])
    cases.update({"synthetic exact-on-anchor": exact, "synthetic between anchors": between,
                  "synthetic yaw=pi/4": rot45, "synthetic tiny l=0.02": tiny, "synthetic large 1.2 m": big,
                  "synthetic overlapping pair": overlap, "synthetic empty": torch.zeros(0, 7)})
    return cases


def test_assignment():
    t_anchors = opc_anchors(False)
    flat = t_anchors.reshape(-1, 7)
    m = Detector(cfg, ANCHOR_Z)
    m.anchors = flat.clone()
    m.anchor_aabb = box_ops.nearest_bev_aabb(flat)
    A = _assigner()
    for name, g in gt_cases(flat).items():
        gtc = torch.cat([g, torch.ones(len(g), 1)], 1)[None] if len(g) else torch.zeros(1, 0, 8)
        tt = A.assign_targets([t_anchors], gtc)
        tl = tt["box_cls_labels"][0]
        labels, ign, matched = m.assign(g.float())
        ol = labels.long().clone(); ol[ign] = -1
        n_diff = int((ol != tl.long()).sum())
        pos = tl > 0
        if pos.any() and n_diff == 0:
            ot = encode(g[matched[pos]].float(), flat[pos])
            e = maxerr(ot, tt["box_reg_targets"][0][pos])
        else:
            e = 0.0 if n_diff == 0 else None
        record(f"Target assignment vs AxisAlignedTargetAssigner [{name}]", "NUMERICAL",
               n_diff == 0 and (e is None or e < 1e-5), e, 1e-5,
               f"gt={len(g)} pos={int(pos.sum())} ign={int((tl < 0).sum())} label mismatches={n_diff}")


# ================================================================== 6. box coder
def test_coder():
    g = torch.Generator().manual_seed(5)
    n = 5000
    an = torch.cat([torch.rand(n, 3, generator=g) * 20, torch.rand(n, 3, generator=g) + 0.2,
                    torch.rand(n, 1, generator=g) * 3], 1)
    gt = torch.cat([an[:, :3] + torch.randn(n, 3, generator=g) * 0.3, an[:, 3:6] * (torch.rand(n, 3, generator=g) + 0.5),
                    torch.rand(n, 1, generator=g) * 6 - 3], 1)
    C = coder_mod.ResidualCoder(code_size=7)
    te = C.encode_torch(gt.clone(), an.clone())
    oe = encode(gt, an)
    record("Box encode vs ResidualCoder.encode_torch", "NUMERICAL", maxerr(te, oe) < 1e-5, maxerr(te, oe), 1e-5)
    d = torch.randn(n, 7, generator=g) * 0.5
    td = C.decode_torch(d.clone(), an.clone())
    od = decode(d, an)
    record("Box decode vs ResidualCoder.decode_torch (|code|~N(0,0.5))", "NUMERICAL", maxerr(td, od) < 1e-5, maxerr(td, od), 1e-5)
    d2 = d.clone(); d2[:5, 3:6] = 6.0
    td2, od2 = C.decode_torch(d2.clone(), an.clone()), decode(d2, an)
    record("Box decode, extreme size codes (log-size=6)", "NUMERICAL", maxerr(td2, od2) < 1e-4, maxerr(td2, od2), 1e-4,
           "OpenPCDet does not clamp exp(); a clamp in ours would show here")


# ================================================================== 7. losses
def _head():
    hcfg = EasyDict(CLASS_AGNOSTIC=False, USE_DIRECTION_CLASSIFIER=True, DIR_OFFSET=cfg.dir_offset, DIR_LIMIT_OFFSET=0.0,
                    NUM_DIR_BINS=2, ANCHOR_GENERATOR_CONFIG=opc_anchor_cfg(False),
                    TARGET_ASSIGNER_CONFIG=EasyDict(NAME="AxisAlignedTargetAssigner", POS_FRACTION=-1.0, SAMPLE_SIZE=512,
                                                    NORM_BY_NUM_EXAMPLES=False, MATCH_HEIGHT=False, BOX_CODER="ResidualCoder"),
                    LOSS_CONFIG=EasyDict(LOSS_WEIGHTS={"cls_weight": cfg.w_cls, "loc_weight": cfg.w_loc,
                                                       "dir_weight": cfg.w_dir, "code_weights": [1.0] * 7}))
    return head_mod.AnchorHeadSingle(hcfg, input_channels=384, num_class=1, class_names=["cone"],
                                     grid_size=np.array([NX, NY, 1]), point_cloud_range=np.array(cfg.pc_range),
                                     predict_boxes_when_training=False)


def _sync_head(m, h):
    m.cls.load_state_dict(h.conv_cls.state_dict()); m.box.load_state_dict(h.conv_box.state_dict())
    m.dir.load_state_dict(h.conv_dir_cls.state_dict())
    flat = h.anchors[0].reshape(-1, 7)
    m.anchors = flat.clone(); m.anchor_aabb = box_ops.nearest_bev_aabb(flat)


def _head_out(m, x):
    B = x.shape[0]
    return (m.cls(x).permute(0, 2, 3, 1).reshape(B, -1), m.box(x).permute(0, 2, 3, 1).reshape(B, -1, 7),
            m.dir(x).permute(0, 2, 3, 1).reshape(B, -1, 2))


def test_losses():
    h = _head(); h.train()
    torch.nn.init.normal_(h.conv_box.weight, std=0.01); torch.nn.init.normal_(h.conv_dir_cls.weight, std=0.05)
    m = Detector(cfg, ANCHOR_Z)
    _sync_head(m, h)
    cases = gt_cases(m.anchors)
    gts = [cases[k] for k in list(cases)[:2]]
    x = torch.randn(2, 384, FY, FX) * 0.5
    M = max(len(g) for g in gts)
    gtb = torch.zeros(2, M, 8)
    for i, g in enumerate(gts):
        gtb[i, :len(g), :7] = g; gtb[i, :len(g), 7] = 1
    h({"spatial_features_2d": x, "gt_boxes": gtb, "batch_size": 2})
    t_loss, tb = h.get_loss()
    out = _head_out(m, x)
    o_loss, parts = m.loss(out, gts)
    pairs = [("cls", tb["rpn_loss_cls"], cfg.w_cls * parts["cls"]), ("loc (SmoothL1, sin-diff)", tb["rpn_loss_loc"], cfg.w_loc * parts["reg"]),
             ("dir", tb["rpn_loss_dir"], cfg.w_dir * parts["dir"]), ("total", float(t_loss), float(o_loss))]
    for n, a, b in pairs:
        rel = abs(a - b) / max(abs(a), 1e-12)
        record(f"Loss {n} vs AnchorHeadSingle.get_loss", "NUMERICAL", rel < 1e-5, abs(a - b), "rel 1e-5",
               f"OpenPCDet {a:.6f} ours {b:.6f}")
    # gradient of total loss wrt head weights
    h.zero_grad(); m.zero_grad()
    h({"spatial_features_2d": x, "gt_boxes": gtb, "batch_size": 2}); h.get_loss()[0].backward()
    m.loss(_head_out(m, x), gts)[0].backward()
    e = max(maxerr(m.box.weight.grad, h.conv_box.weight.grad), maxerr(m.cls.weight.grad, h.conv_cls.weight.grad),
            maxerr(m.dir.weight.grad, h.conv_dir_cls.weight.grad))
    record("Loss gradients wrt head weights vs OpenPCDet", "NUMERICAL", e < 1e-6, e, 1e-6)
    return h, m, x


# ================================================================== 7b. decoding + NMS
def _opc_nms_cpu(boxes, scores, thresh, pre_maxsize=None, **kw):
    """Replica of OpenPCDet nms_gpu semantics (iou3d_nms_kernel.cu: suppress if iou_bev > thresh, greedy by
    score) using OpenPCDet's CPU IoU kernel. The CUDA kernel itself is exercised in tests/gpu_crosscheck.py."""
    order = scores.sort(0, descending=True)[1]
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    b = boxes[order].contiguous()
    iou = iou3d_utils.boxes_bev_iou_cpu(b, b)
    keep, sup = [], torch.zeros(len(b), dtype=torch.bool)
    for i in range(len(b)):
        if sup[i]:
            continue
        keep.append(i); sup |= iou[i] > thresh
    return order[torch.as_tensor(keep, dtype=torch.long)].contiguous(), None


def test_decode_nms(h, m, x):
    h.eval()
    with torch.no_grad():
        d = h({"spatial_features_2d": x[:1], "batch_size": 1})
        ts, tb = torch.sigmoid(d["batch_cls_preds"][0, :, 0]), d["batch_box_preds"][0]
        os_, ob = m.decode_all(_head_out(m, x[:1]))
    record("Decoded boxes (incl. direction classifier) vs generate_predicted_boxes", "NUMERICAL",
           maxerr(ob[0], tb) < 1e-4, maxerr(ob[0], tb), 1e-4)
    record("Scores vs generate_predicted_boxes", "NUMERICAL", maxerr(os_[0], ts) < 1e-6, maxerr(os_[0], ts), 1e-6)
    iou3d_utils.nms_gpu = _opc_nms_cpu
    ncfg = EasyDict(NMS_TYPE="nms_gpu", NMS_THRESH=cfg.nms_iou, NMS_PRE_MAXSIZE=cfg.nms_pre_max, NMS_POST_MAXSIZE=cfg.nms_post_max)
    g = torch.Generator().manual_seed(9)
    for name, (sc, bx) in {"head output": (ts, tb),
                           "dense clutter": (torch.rand(3000, generator=g),
                                             torch.cat([torch.rand(3000, 2, generator=g) * 8, torch.zeros(3000, 1),
                                                        torch.full((3000, 3), 0.4), torch.rand(3000, 1, generator=g) * 3], 1))}.items():
        sel, _ = nms_utils.class_agnostic_nms(sc, bx, ncfg, score_thresh=cfg.score_thresh)
        ref = set(map(tuple, bx[sel].numpy().round(5).tolist()))
        obx, _ = m.postprocess(sc, bx)
        got = set(map(tuple, obx.numpy().round(5).tolist()))
        record(f"Score threshold + NMS vs class_agnostic_nms [{name}]", "NUMERICAL", ref == got,
               len(ref ^ got), 0, f"kept OpenPCDet {len(ref)} ours {len(got)} (nms_gpu replaced by CPU replica)")


# ================================================================== 8. rotated IoU
def test_iou():
    g = torch.Generator().manual_seed(11)
    n = 3000
    a = torch.cat([torch.rand(n, 2, generator=g) * 4, torch.rand(n, 1, generator=g), torch.rand(n, 3, generator=g) * 1.5 + 0.05,
                   torch.rand(n, 1, generator=g) * 2 * math.pi - math.pi], 1)
    b = a.clone(); b[:, :3] += torch.randn(n, 3, generator=g) * 0.4
    b[:, 3:6] *= torch.rand(n, 3, generator=g) + 0.5; b[:, 6] = torch.rand(n, generator=g) * 2 * math.pi - math.pi
    ed = torch.tensor([[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, math.pi / 4], [0, 0, 0, 2, 1, 1, 0.3], [0.5, 0, 0, 1, 1, 1, 0],
                       [1.0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0.35, 0.02, 0.45, 0], [0, 0, 0.3, 1, 1, 1, math.pi / 2]], dtype=torch.float32)
    eb = torch.tensor([[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0.5, 0.5, 1, 0], [0, 0, 0, 1, 1, 1, 0],
                       [0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0.35, 0.35, 0.45, 0], [0, 0, 0, 1, 1, 1, 0]], dtype=torch.float32)
    a, b = torch.cat([a, ed]), torch.cat([b, eb])
    t_bev = torch.diagonal(iou3d_utils.boxes_bev_iou_cpu(a.contiguous(), b.contiguous()))
    o_bev = box_ops.paired_iou3d(a, b, bev_only=True)
    e = maxerr(o_bev, t_bev)
    record("BEV rotated IoU vs OpenPCDet boxes_iou_bev_cpu (3007 pairs incl. edge cases)", "NUMERICAL", e < 1e-4, e, 1e-4,
           "expected to differ: OpenPCDet kernel uses a 1 cm corner margin (iou3d_cpu.cpp check_in_box2d MARGIN=1e-2)")
    # where do ours and OpenPCDet's kernel differ? cone-sized boxes, typical prediction offsets
    cn = 5000
    ca_ = torch.cat([torch.rand(cn, 2, generator=g) * 20, torch.full((cn, 1), 0.2), torch.tensor([[0.35, 0.35, 0.45]]).repeat(cn, 1),
                     torch.zeros(cn, 1)], 1)
    cb_ = ca_.clone(); cb_[:, :2] += torch.randn(cn, 2, generator=g) * 0.08; cb_[:, 6] = torch.randn(cn, generator=g) * 0.3
    tk = torch.diagonal(iou3d_utils.boxes_bev_iou_cpu(ca_.contiguous(), cb_.contiguous()))
    ok_ = box_ops.paired_iou3d(ca_, cb_, bev_only=True)
    flips = int(((tk > 0.5) != (ok_ > 0.5)).sum())
    record("INFO: cone boxes (0.35 m), BEV IoU ours vs OpenPCDet kernel", "NUMERICAL", True, maxerr(ok_, tk), "informational",
           f"mean |diff| {(ok_ - tk).abs().mean():.2e}; IoU>0.5 decision flips {flips}/{cn}. Kernel counts corners within "
           f"1 cm as inside (MARGIN=1e-2); ours matches shapely. Affects only NMS in OpenPCDet (eval uses KITTI rotate_iou)")
    # 3D IoU: OpenPCDet boxes_iou3d_gpu formula, with BEV overlap recovered from the CPU kernel's IoU
    sa, sb = a[:, 3] * a[:, 4], b[:, 3] * b[:, 4]
    ov = t_bev * (sa + sb) / (1 + t_bev)
    hz = (torch.min(a[:, 2] + a[:, 5] / 2, b[:, 2] + b[:, 5] / 2) - torch.max(a[:, 2] - a[:, 5] / 2, b[:, 2] - b[:, 5] / 2)).clamp(min=0)
    o3 = ov * hz
    t3 = o3 / (a[:, 3] * a[:, 4] * a[:, 5] + b[:, 3] * b[:, 4] * b[:, 5] - o3).clamp(min=1e-6)
    e3 = maxerr(box_ops.paired_iou3d(a, b), t3)
    record("3D rotated IoU vs OpenPCDet boxes_iou3d_gpu formula (BEV overlap from CPU kernel)", "NUMERICAL", e3 < 1e-4, e3, 1e-4,
           "CUDA kernel boxes_overlap_bev_gpu not executed on CPU; see gpu_crosscheck.py")
    # independent reference: shapely polygons
    from shapely.geometry import Polygon
    ca, cb = box_ops.bev_corners(a.double()).numpy(), box_ops.bev_corners(b.double()).numpy()
    sh = []
    for i in range(len(a)):
        pa, pb = Polygon(ca[i]), Polygon(cb[i])
        it = pa.intersection(pb).area
        sh.append(it / (pa.area + pb.area - it))
    es = maxerr(o_bev, torch.tensor(sh))
    record("BEV rotated IoU vs shapely polygons (independent)", "NUMERICAL", es < 1e-4, es, 1e-4)


# ================================================================== 9. AP|R40 vs official KITTI evaluator
def _to_kitti(boxes, scores=None, ignore=None):
    """lidar boxes -> KITTI camera annos. ignore: GT -> 'Person_sitting' (ignored_gt=1 for Pedestrian);
    det -> 2D height 10 px < MIN_HEIGHT (ignored_det=1). Emulates our range/distance-bin ignore flags."""
    b = boxes.numpy().astype(np.float64)
    n = len(b)
    ign = np.zeros(n, bool) if ignore is None else ignore
    loc = np.stack([-b[:, 1], -(b[:, 2] - b[:, 5] / 2), b[:, 0]], 1) if n else np.zeros((0, 3))
    names = np.array(["Pedestrian"] * n, dtype=object)
    bbox = np.tile([0, 0, 100, 300.0], (n, 1)) if n else np.zeros((0, 4))
    if scores is None:
        names[ign] = "Person_sitting"
    else:
        bbox[ign, 3] = 10.0
    d = {"name": names.astype(str), "truncated": np.zeros(n), "occluded": np.zeros(n, int),
         "alpha": np.full(n, -10.0), "bbox": bbox,
         "dimensions": np.stack([b[:, 3], b[:, 5], b[:, 4]], 1) if n else np.zeros((0, 3)), "location": loc,
         "rotation_y": -b[:, 6] - np.pi / 2 if n else np.zeros(0)}
    if scores is not None:
        d["score"] = scores.numpy().astype(np.float64)
    return d


def synthetic_eval_set(seed, frames=25):
    g = torch.Generator().manual_seed(seed)
    preds, gts = [], []
    for _ in range(frames):
        k = int(torch.randint(0, 15, (1,), generator=g))
        gt = torch.cat([torch.rand(k, 1, generator=g) * 25 + 1, torch.rand(k, 1, generator=g) * 20 - 10,
                        torch.full((k, 1), 0.22), torch.tensor([[0.35, 0.35, 0.45]]).repeat(k, 1), torch.zeros(k, 1)], 1)
        keep = torch.rand(k, generator=g) > 0.15
        det = gt[keep].clone()
        det[:, :2] += torch.randn(len(det), 2, generator=g) * 0.07
        det[:, 2] += torch.randn(len(det), generator=g) * 0.08
        det[:, 6] += torch.randn(len(det), generator=g) * 0.2
        nf = int(torch.randint(0, 5, (1,), generator=g))
        fp = torch.cat([torch.rand(nf, 1, generator=g) * 25 + 1, torch.rand(nf, 1, generator=g) * 20 - 10,
                        torch.full((nf, 1), 0.22), torch.tensor([[0.35, 0.35, 0.45]]).repeat(nf, 1), torch.zeros(nf, 1)], 1)
        dd = torch.cat([det, fp])
        sc = torch.cat([torch.rand(len(det), generator=g) * 0.6 + 0.4, torch.rand(nf, generator=g) * 0.7 + 0.1])
        preds.append((dd, sc)); gts.append(gt)
    return preds, gts


def test_ap():
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as keval
    from acd.evaluate import evaluate
    # first: KITTI's own rotated IoU (camera frame) must equal ours on the converted boxes
    preds, gts = synthetic_eval_set(0, 6)
    e_iou = 0.0
    for (d, s), g in zip(preds, gts):
        if len(d) == 0 or len(g) == 0:
            continue
        kd, kg = _to_kitti(d, s), _to_kitti(g)
        kb = lambda k: np.concatenate([k["location"], k["dimensions"], k["rotation_y"][:, None]], 1)
        bev_k = keval.bev_box_overlap(kb(kd)[:, [0, 2, 3, 5, 6]], kb(kg)[:, [0, 2, 3, 5, 6]]).astype(np.float64)
        d3_k = keval.d3_box_overlap(kb(kd), kb(kg)).astype(np.float64)
        e_iou = max(e_iou, np.abs(bev_k - box_ops.pairwise_iou(d.double(), g.double(), bev_only=True).numpy()).max(),
                    np.abs(d3_k - box_ops.pairwise_iou(d.double(), g.double()).numpy()).max())
    record("KITTI evaluator's rotated BEV/3D IoU (numba CUDA sim) vs ours, lidar->camera converted", "NUMERICAL",
           e_iou < 1e-4, e_iou, 1e-4)
    worst, rows = 0.0, []
    r = cfg.pc_range
    for seed in range(4):
        preds, gts = synthetic_eval_set(seed + 10)
        if seed == 3:   # push some GT outside the point-cloud range (must be ignored)
            gts = [torch.cat([g, torch.tensor([[40.0, 0, 0.22, 0.35, 0.35, 0.45, 0]])]) for g in gts]
        ours = evaluate(preds, gts, cfg)
        for name, rng in [("all", None)] + [(f"{a}-{b}m", (a, b)) for a, b in cfg.distance_bins]:
            kg, kd = [], []
            for (d, sc), g in zip(preds, gts):
                gin = (g[:, 0] >= r[0]) & (g[:, 0] < r[3]) & (g[:, 1] >= r[1]) & (g[:, 1] < r[4])
                gd, dd = torch.hypot(g[:, 0], g[:, 1]), torch.hypot(d[:, 0], d[:, 1])
                gv = gin if rng is None else gin & (gd >= rng[0]) & (gd < rng[1])
                dv = torch.ones(len(d), dtype=torch.bool) if rng is None else (dd >= rng[0]) & (dd < rng[1])
                kg.append(_to_kitti(g, ignore=(~gv).numpy())); kd.append(_to_kitti(d, sc, ignore=(~dv).numpy()))
            _, kres = keval.get_official_eval_result(kg, kd, ["Pedestrian"])
            for mode, key in (("bev", "Pedestrian_bev/moderate_R40"), ("3d", "Pedestrian_3d/moderate_R40")):
                diff = abs(ours[name][f"AP_{mode}"] - kres[key])
                worst = max(worst, diff)
                if name == "all" or diff > 1e-3:
                    rows.append(f"s{seed} {name} {mode}: KITTI {kres[key]:.4f} ours {ours[name][f'AP_{mode}']:.4f}")
    record("AP|R40 @IoU0.5 vs official KITTI evaluator (4 synthetic sets x 25 frames; all + 3 distance bins; "
           "out-of-range GT)", "NUMERICAL", worst < 1e-3, worst, "1e-3 AP points", "; ".join(rows))


# ================================================================== 10. ACD modules vs paper equations
def test_acd_modules():
    # Attention-PFN (Eqs. 2-8)
    c = copy.deepcopy(cfg); c.pfn = "attn"
    pf = PillarFeatureNet(c).eval()
    vox, num, c3 = random_voxels(500, seed=4)
    out = pf(vox, num, c3)
    with torch.no_grad():
        mask = torch.arange(32)[None] < num[:, None]
        xyz = vox[..., :3]
        mean = (xyz * mask[..., None]).sum(1, keepdim=True) / num.view(-1, 1, 1).float()
        r = cfg.pc_range
        fc = torch.stack([xyz[..., 0] - (c3[:, 2:3] * cfg.pillar_xy + cfg.pillar_xy / 2 + r[0]),
                          xyz[..., 1] - (c3[:, 1:2] * cfg.pillar_xy + cfg.pillar_xy / 2 + r[1]), xyz[..., 2] - (VZ / 2 + r[2])], -1)
        feat = torch.cat([vox, xyz - mean, fc], -1) * mask[..., None]
        H = torch.relu(pf.norm(pf.linear(feat).view(-1, 64)).view(500, 32, 64))       # Eq. 2
        ref = torch.zeros(500, 64)
        for i in range(500):                                                            # Eqs. 3-8 explicitly
            n = int(num[i]); s = H[i, :n] @ pf.score.weight[0] + pf.score.bias[0]
            ref[i] = (torch.softmax(s, 0)[:, None] * H[i, :n]).sum(0)
    e = maxerr(out, ref)
    record("Attention-PFN vs explicit Eqs. 2-8 (masked softmax over valid points, weighted sum)", "NUMERICAL", e < 1e-5, e, 1e-5,
           f"output {tuple(out.shape)} = M x C, same as max-pool PFN")
    with torch.no_grad():
        pf.score.weight.zero_(); pf.score.bias.zero_()
        H2 = torch.relu(pf.norm(pf.linear(feat).view(-1, 64)).view(500, 32, 64))
        mean_valid = (H2 * mask[..., None]).sum(1) / num[:, None].float()
        e2 = maxerr(pf(vox, num, c3), mean_valid)
    record("Attention-PFN: zero scores -> mean over valid points only (padding gets weight 0)", "NUMERICAL", e2 < 1e-5, e2, 1e-5)
    pf = PillarFeatureNet(c).train()
    pf(vox, num, c3).sum().backward()
    g = pf.score.weight.grad
    record("Attention-PFN: gradient reaches score layer w", "NUMERICAL", bool(g is not None and g.abs().sum() > 0),
           None, None, f"|grad|={g.abs().sum():.3e}")

    # Coordinate attention (Hou et al. 2021, official reference structure)
    class OfficialCA(torch.nn.Module):          # transcribed from github.com/houqb/CoordAttention coordatt.py
        def __init__(self, inp, oup, reduction=32):
            super().__init__()
            mip = max(8, inp // reduction)
            self.pool_h, self.pool_w = torch.nn.AdaptiveAvgPool2d((None, 1)), torch.nn.AdaptiveAvgPool2d((1, None))
            self.conv1 = torch.nn.Conv2d(inp, mip, 1); self.bn1 = torch.nn.BatchNorm2d(mip)
            self.conv_h = torch.nn.Conv2d(mip, oup, 1); self.conv_w = torch.nn.Conv2d(mip, oup, 1)

        def forward(self, x):
            n, c, h, w = x.size()
            x_h = self.pool_h(x); x_w = self.pool_w(x).permute(0, 1, 3, 2)
            y = self.conv1(torch.cat([x_h, x_w], 2)); y = self.bn1(y); y = y * torch.nn.functional.relu6(y + 3) / 6
            x_h, x_w = torch.split(y, [h, w], 2); x_w = x_w.permute(0, 1, 3, 2)
            return x * self.conv_w(x_w).sigmoid() * self.conv_h(x_h).sigmoid()
    for C in (64, 128, 256):
        ours = CoordAttention(C, cfg.ca_reduction); off = OfficialCA(C, C, cfg.ca_reduction)
        randomize_bn(off, C)
        ours.conv1.weight.data.copy_(off.conv1.weight.data)
        ours.bn.load_state_dict(off.bn1.state_dict())
        ours.conv_h.load_state_dict(off.conv_h.state_dict()); ours.conv_w.load_state_dict(off.conv_w.state_dict())
        x = torch.randn(2, C, 24, 40)
        for mode in ("eval", "train"):
            getattr(ours, mode)(); getattr(off, mode)()
            e = maxerr(ours(x), off(x))
            # official conv1 has a bias, ours does not (followed by BN): exact only when bias==0 in train mode
            note = "official conv1 bias ignored (BN follows; cancels in train mode)" if mode == "train" else "official conv1 bias zeroed"
            if mode == "eval":
                off.conv1.bias.data.zero_(); e = maxerr(ours(x), off(x))
            record(f"Coordinate Attention C={C} r={cfg.ca_reduction} vs official CA structure, BN {mode}", "NUMERICAL",
                   e < 1e-5, e, 1e-5, note)

    # 3D DIoU (Eqs. 18-24) and gradient flow
    from shapely.geometry import Polygon
    g = torch.Generator().manual_seed(21)
    n = 300
    gt = torch.cat([torch.rand(n, 2, generator=g) * 20, torch.rand(n, 1, generator=g) * 0.4,
                    torch.tensor([[0.35, 0.35, 0.45]]).repeat(n, 1), torch.zeros(n, 1)], 1).double()
    pr = gt.clone(); pr[:, :3] += torch.randn(n, 3, generator=g).double() * 0.1
    pr[:, 3:6] *= (torch.rand(n, 3, generator=g).double() * 0.4 + 0.8); pr[:, 6] = torch.randn(n, generator=g).double() * 0.3
    L = box_ops.diou3d_loss(pr, gt)
    ref = []
    cp, cg = box_ops.bev_corners(pr).numpy(), box_ops.bev_corners(gt).numpy()
    for i in range(n):
        pa, pb = Polygon(cp[i]), Polygon(cg[i])
        zl = max(0, min(pr[i, 2] + pr[i, 5] / 2, gt[i, 2] + gt[i, 5] / 2) - max(pr[i, 2] - pr[i, 5] / 2, gt[i, 2] - gt[i, 5] / 2))
        it = pa.intersection(pb).area * zl
        iou = it / (pa.area * pr[i, 5] + pb.area * gt[i, 5] - it)
        allc = np.concatenate([cp[i], cg[i]])
        z0 = min(pr[i, 2] - pr[i, 5] / 2, gt[i, 2] - gt[i, 5] / 2); z1 = max(pr[i, 2] + pr[i, 5] / 2, gt[i, 2] + gt[i, 5] / 2)
        D2 = ((allc.max(0) - allc.min(0)) ** 2).sum() + (z1 - z0) ** 2
        ref.append(1 - iou + float(((pr[i, :3] - gt[i, :3]) ** 2).sum()) / D2)
    e = maxerr(L, torch.tensor(ref))
    record("3D-DIoU loss vs independent shapely implementation of 1 - IoU3D + rho^2/D^2", "NUMERICAL", e < 1e-6, e, 1e-6,
           "D = diagonal of axis-aligned enclosing cuboid (paper: 'smallest enclosing cuboid'; rotated variant not specified)")
    p = pr[:20].clone().requires_grad_()
    ok = torch.autograd.gradcheck(lambda q: box_ops.diou3d_loss(q, gt[:20]), (p,), eps=1e-6, atol=1e-5, rtol=1e-4)
    record("3D-DIoU gradcheck (float64 finite differences, 20 generic box pairs, all 7 params)", "NUMERICAL", bool(ok), None,
           "atol 1e-5 rtol 1e-4", "gradient flows to x,y,z,l,w,h,yaw")
    # through the full detector: DIoU term changes box-head gradients by exactly w_loc * alpha * d(DIoU)
    c2 = copy.deepcopy(cfg); c2.diou_loss = True
    md = Detector(c2, ANCHOR_Z); mb = Detector(cfg, ANCHOR_Z)
    mb.load_state_dict(md.state_dict())
    torch.nn.init.normal_(md.box.weight, std=0.01); mb.box.weight.data.copy_(md.box.weight.data)
    from acd.data import load_frame
    split = json.load(open(os.path.join(ROOT, cfg.split_file)))
    _, gtb, _ = load_frame(cfg, split["test"][0])
    x = torch.randn(1, 384, FY, FX) * 0.3
    ld, pdict = md.loss(_head_out(md, x), [torch.from_numpy(gtb)])
    lb, _ = mb.loss(_head_out(mb, x), [torch.from_numpy(gtb)])
    diff = float(ld - lb) - cfg.w_loc * cfg.diou_alpha * pdict["diou"]
    record("Total loss: L_diou_on - L_diou_off == 2.0 * 1.0 * L_DIoU (paper Eq. total loss)", "NUMERICAL", abs(diff) < 1e-5,
           abs(diff), 1e-5, f"L_DIoU={pdict['diou']:.4f}")
    ld.backward(); lb.backward()
    gd = (md.box.weight.grad - mb.box.weight.grad).abs().sum().item()
    record("3D-DIoU gradient reaches box regression head (end-to-end)", "NUMERICAL", gd > 0, None, None,
           f"|grad(diou on) - grad(off)|_1 = {gd:.3e}; cls head unaffected: "
           f"{(md.cls.weight.grad - mb.cls.weight.grad).abs().max().item():.1e}")


def main():
    os.makedirs(os.path.join(ROOT, "work", "crosscheck"), exist_ok=True)
    for fn in (test_pfn, test_scatter, test_backbone, test_anchors, test_assignment, test_coder):
        fn()
    h, m, x = test_losses()
    test_decode_nms(h, m, x)
    test_iou()
    test_ap()
    test_acd_modules()
    out = os.path.join(ROOT, "work", "crosscheck", "results.json")
    json.dump(RESULTS, open(out, "w"), indent=1)
    n_bad = sum(r["status"] != "PASS" for r in RESULTS)
    print(f"\n{len(RESULTS)} checks, {n_bad} discrepancies -> {out}")


if __name__ == "__main__":
    main()
