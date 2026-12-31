"""Short GPU benchmark (~10-15 min): measures what a full run will cost before launching it.

    python tests/gpu_benchmark.py --data_root ../pointcloud_annotation_3000/dataset [--iters 150] [--num_workers 8]

For baseline PointPillars and full ACD-PointPillars (real data, real augmentation, AMP, batch 4):
  - data-loader throughput alone (batches/s), to see if the CPU is the bottleneck
  - training step time (forward+loss+backward+step) with data loading, after warm-up
  - peak GPU memory
  - inference FPS at batch 1 on test frames (model + post-processing, as in the paper)
and extrapolates one 80-epoch run and the 18-run ablation. Writes work/benchmark.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from acd.config import Config  # noqa: E402
from acd.data import ConeDataset, build_gt_db, collate, ground_alignment, load_boxes, make_split  # noqa: E402
from acd.model import Detector  # noqa: E402


def to_dev(b, dev):
    for k in ("voxels", "num", "coords"):
        b[k] = b[k].to(dev, non_blocking=True)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="../pointcloud_annotation_3000/dataset")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--num_workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    base = Config(data_root=a.data_root, num_workers=a.num_workers)
    split = make_split(base)
    ground_alignment(base)
    db = build_gt_db(base, split["train"])
    anchor_z = float(np.median(np.concatenate([load_boxes(base, s)[:, 2] for s in split["train"]])))
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cpu_count": os.cpu_count(), "num_workers": a.num_workers, "train_frames": len(split["train"])}

    dl = DataLoader(ConeDataset(base, split["train"], True, db), base.batch_size, shuffle=True, num_workers=a.num_workers,
                    collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=True)
    it = iter(dl)
    for _ in range(a.warmup):
        next(it)
    t = time.perf_counter()
    for _ in range(a.iters):
        next(it)
    res["dataloader_batches_per_s"] = a.iters / (time.perf_counter() - t)
    print(f"data loader alone: {res['dataloader_batches_per_s']:.2f} batches/s", flush=True)

    iters_per_epoch = len(split["train"]) // base.batch_size
    for name, kw in (("pp_baseline", {}), ("acd_full", dict(pfn="attn", coord_attention=True, diou_loss=True))):
        cfg = Config(data_root=a.data_root, num_workers=a.num_workers, **kw)
        torch.manual_seed(0)
        m = Detector(cfg, anchor_z).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, betas=(0.95, 0.99), weight_decay=cfg.weight_decay)
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
        torch.cuda.reset_peak_memory_stats()
        it = iter(dl)
        times = []
        for i in range(a.warmup + a.iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            b = to_dev(next(it), dev)
            with torch.autocast("cuda"):
                out = m(b)
            loss, _ = m.loss(out, b["boxes"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            torch.cuda.synchronize()
            if i >= a.warmup:
                times.append(time.perf_counter() - t0)
        step = float(np.median(times))
        mem = torch.cuda.max_memory_allocated() / 2 ** 30
        # inference FPS, batch 1, test frames, model + post-processing (paper Eq. 31)
        m.eval()
        dlt = DataLoader(ConeDataset(cfg, split["test"][:120], False), 1, num_workers=a.num_workers, collate_fn=collate, pin_memory=True)
        it_t, inf = [], []
        with torch.no_grad():
            for j, b in enumerate(dlt):
                b = to_dev(b, dev)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.autocast("cuda"):
                    o = m(b)
                m.predict(o)
                torch.cuda.synchronize()
                if j >= 10:
                    inf.append(time.perf_counter() - t0)
        ms = 1000 * float(np.mean(inf))
        epoch_min = step * iters_per_epoch / 60
        r = {"train_step_s_median": step, "train_step_s_p90": float(np.percentile(times, 90)), "peak_mem_GiB": mem,
             "epoch_min_est": epoch_min, "run_80ep_h_est": epoch_min * 80 / 60 * 1.08,   # +8% for validation passes
             "inference_ms_batch1": ms, "FPS": 1000 / ms}
        res[name] = r
        print(f"{name}: step {step*1000:.0f} ms (p90 {r['train_step_s_p90']*1000:.0f}), peak {mem:.2f} GiB, "
              f"epoch ~{epoch_min:.1f} min, 80 epochs ~{r['run_80ep_h_est']:.1f} h, inference {ms:.1f} ms = {1000/ms:.1f} FPS", flush=True)
        del m, opt
        torch.cuda.empty_cache()
    bottleneck = res["dataloader_batches_per_s"] < 1.0 / res["pp_baseline"]["train_step_s_median"] * 1.1
    res["data_loading_is_bottleneck"] = bool(bottleneck)
    per_seed = sum(res[k]["run_80ep_h_est"] for k in ("pp_baseline", "acd_full")) / 2 * 6
    res["ablation_6_configs_1_seed_h_est"] = per_seed
    res["ablation_18_runs_h_est_single_gpu"] = per_seed * 3
    json.dump(res, open(os.path.join(ROOT, "work", "benchmark.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))
    if bottleneck:
        print("NOTE: data loading limits throughput -> more CPU cores / --num_workers will speed training up.")


if __name__ == "__main__":
    main()
