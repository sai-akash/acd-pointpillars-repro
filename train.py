"""Train + select on val + evaluate once on test.

Examples
  python train.py --name baseline
  python train.py --name acd --pfn attn --ca --diou
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from acd.config import Config
from acd.data import ConeDataset, build_gt_db, collate, file_sha256, load_boxes, make_split, verify_overlay
from acd.evaluate import evaluate
from acd.model import Detector


def to_dev(batch, dev):
    for k in ("voxels", "num", "coords"):
        batch[k] = batch[k].to(dev, non_blocking=True)
    return batch


@torch.no_grad()
def run_eval(model, loader, cfg, dev, time_it=False):
    model.eval()
    preds, gts, times = [], [], []
    for batch in loader:
        batch = to_dev(batch, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
            out = model(batch)
        p = model.predict(out)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        preds += p
        gts += batch["boxes"]
    res = evaluate(preds, gts, cfg)
    if time_it:
        ms = 1000 * float(np.mean(times[5:] if len(times) > 10 else times))
        res["timing"] = {"ms_per_frame_model_postproc": ms, "FPS": 1000 / ms,
                         "note": "batch 1, excludes PCD reading/voxelisation (CPU, in DataLoader)"}
    return res, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data_root")
    ap.add_argument("--work_dir")
    ap.add_argument("--pfn", choices=["max", "attn"], default="max")
    ap.add_argument("--ca", action="store_true")
    ap.add_argument("--diou", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train_frames", type=int, default=0, help="smoke test only")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--eval_from_epoch", type=int)
    ap.add_argument("--eval_every", type=int)
    ap.add_argument("--eval_only", action="store_true",
                    help="skip training; re-evaluate this run's best.pth on the test split with the current label files")
    args = ap.parse_args()

    cfg = Config(pfn=args.pfn, coord_attention=args.ca, diou_loss=args.diou, seed=args.seed,
                 max_train_frames=args.max_train_frames)
    for k in ("data_root", "work_dir", "epochs", "batch_size", "num_workers", "eval_from_epoch", "eval_every"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    if args.no_amp:
        cfg.amp = False

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(cfg.work_dir, "runs", args.name)
    os.makedirs(out_dir, exist_ok=True)

    split = make_split(cfg)
    overlay_hash = verify_overlay(cfg, split)
    tr, va, te = split["train"], split["val"], split["test"]
    assert not (set(tr) & (set(va) | set(te))) and not (set(va) & set(te)), "split overlap"
    if cfg.max_train_frames:
        tr, va, te = tr[:cfg.max_train_frames], va[:max(2, cfg.max_train_frames // 4)], te[:max(2, cfg.max_train_frames // 4)]
    print(f"split train {len(tr)} val {len(va)} test {len(te)} excluded {len(split['excluded'])} | device {dev}")

    saved_cfg = os.path.join(out_dir, "config.json")
    if args.eval_only and os.path.exists(saved_cfg):   # anchors must match the trained model
        cfg.anchor_z = json.load(open(saved_cfg))["anchor_z"]
    if cfg.anchor_z is None:
        zs = np.concatenate([load_boxes(cfg, s)[:, 2] for s in split["train"]])   # train labels only
        cfg.anchor_z = float(np.median(zs))
    db = build_gt_db(cfg, tr) if cfg.gt_sampling else None
    if db is not None:
        print(f"gt database: {len(db['boxes'])} objects")
    if not args.eval_only:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=1)

    pin = dev.type == "cuda"
    ds_tr = ConeDataset(cfg, tr, True, db)
    # shuffling from its own seeded generator -> identical batch order for every configuration with this seed
    dl_tr = DataLoader(ds_tr, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=collate,
                       drop_last=True, pin_memory=pin, generator=torch.Generator().manual_seed(cfg.seed))
    dl_va = DataLoader(ConeDataset(cfg, va, False), 1, num_workers=cfg.num_workers, collate_fn=collate, pin_memory=pin)
    # NOTE: the test loader is created only after training; model selection sees validation data only.

    torch.manual_seed(cfg.seed)
    model = Detector(cfg, cfg.anchor_z).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.95, 0.99), weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(dl_tr),
                                                pct_start=cfg.pct_start, div_factor=cfg.div_factor,
                                                base_momentum=0.85, max_momentum=0.95)
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") \
        else torch.cuda.amp.GradScaler(enabled=use_amp)

    log = open(os.path.join(out_dir, "log.jsonl"), "a")
    best, best_ep = -1.0, -1
    if args.eval_only:
        prev = os.path.join(out_dir, "test_results.json")
        if os.path.exists(prev):
            old = json.load(open(prev))
            best, best_ep = old.get("best_val_APAvg", -1.0), old.get("best_val_epoch", -1)
    for ep in range(1, 0 if args.eval_only else cfg.epochs + 1):
        ds_tr.epoch = ep
        model.train()
        t0, agg, n = time.time(), {}, 0
        for it, batch in enumerate(dl_tr):
            batch = to_dev(batch, dev)
            with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
                out = model(batch)
            loss, parts = model.loss(out, batch["boxes"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            n += 1
            for k, v in {"loss": float(loss), **parts}.items():
                agg[k] = agg.get(k, 0) + v
            if it % 50 == 0:
                print(f"ep {ep} it {it}/{len(dl_tr)} loss {float(loss):.4f} {parts}", flush=True)
        rec = {"epoch": ep, "time_s": time.time() - t0, "lr": sched.get_last_lr()[0], **{k: v / n for k, v in agg.items()}}
        if ep % cfg.eval_every == 0 or ep >= cfg.eval_from_epoch or ep == cfg.epochs:
            res, _ = run_eval(model, dl_va, cfg, dev)
            rec["val"] = res
            score = res["all"]["APAvg"]
            if not np.isnan(score) and score > best:
                best, best_ep = score, ep
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
            print(f"[val] ep {ep} APAvg {score:.2f} (best {best:.2f} @ {best_ep})", flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pth"))

    # ---- held-out test: evaluated exactly once, with the checkpoint selected on validation APAvg
    ck = os.path.join(out_dir, "best.pth")
    if not os.path.exists(ck):
        raise SystemExit("no best.pth (validation never produced a finite APAvg); refusing to fall back to test-based choice")
    model.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
    dl_te = DataLoader(ConeDataset(cfg, te, False), 1, num_workers=cfg.num_workers, collate_fn=collate, pin_memory=pin)
    res, preds = run_eval(model, dl_te, cfg, dev, time_it=True)
    res["best_val_epoch"], res["best_val_APAvg"] = best_ep, best
    res["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["config"] = {"pfn": cfg.pfn, "ca": cfg.coord_attention, "diou": cfg.diou_loss, "seed": cfg.seed}
    res["test_label_snapshot_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["provenance"] = {"split_file": cfg.split_file, "split_sha256": file_sha256(cfg.split_file) if os.path.exists(cfg.split_file) else None,
                         "overlay_manifest_sha256": overlay_hash,
                         "ground_align_sha256": next((file_sha256(p) for p in (os.path.join(cfg.work_dir, "ground_align.json"),
                                                                              os.path.join("work", "ground_align.json")) if os.path.exists(p)), None)
                         if cfg.level_ground else None,
                         "selection": "best validation APAvg (val split only); test evaluated once after training"}
    with open(os.path.join(out_dir, "test_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    torch.save({s: (b.cpu(), sc.cpu()) for s, (b, sc) in zip(te, preds)}, os.path.join(out_dir, "test_preds.pt"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
