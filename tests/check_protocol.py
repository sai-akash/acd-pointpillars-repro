"""Protocol checks before GPU training (CPU, ~5 min).

A. Baseline vs ACD differ ONLY in the three proposed modifications:
   A1 configs built by train.py for all 6 run_ablation.sh flag sets differ only in pfn / coord_attention / diou_loss
   A2 same seed -> identical initial weights for every shared layer; extra params only Attention-PFN score + CA
   A3 same seed -> identical training batch order and identical augmented samples for every configuration
   A4 every code path that reads pfn / coord_attention / diou_loss (source scan)
B. Checkpoint selection uses validation only; test is evaluated exactly once, after training, with best.pth:
   runs train.py end-to-end (tiny, 2 epochs) with run_eval instrumented to record which split it saw.
"""
import ast
import copy
import json
import os
import re
import shlex
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from acd.config import Config  # noqa: E402
from acd.data import ConeDataset, build_gt_db, collate, make_split  # noqa: E402
from acd.model import Detector  # noqa: E402

OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond), info))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}", flush=True)


def ablation_flag_sets():
    txt = open("run_ablation.sh").read()
    return {m.group(1): m.group(2) for m in re.finditer(r'"(\w+)\|([^"]*)"', txt)}


def cfg_from_flags(flags, seed=0):
    """Replicates train.py argument -> Config mapping."""
    toks = shlex.split(flags)
    return Config(pfn="attn" if "--pfn" in toks and toks[toks.index("--pfn") + 1] == "attn" else "max",
                  coord_attention="--ca" in toks, diou_loss="--diou" in toks, seed=seed)


# ---------------------------------------------------------------- A1
sets = ablation_flag_sets()
check("A1 run_ablation.sh defines the 6 Table-4 configurations", len(sets) == 6, str(sets))
base = cfg_from_flags(sets["pp_baseline"]).to_dict()
allowed = {"pfn", "coord_attention", "diou_loss"}
for name, flags in sets.items():
    d = cfg_from_flags(flags).to_dict()
    diff = {k for k in d if d[k] != base[k]}
    check(f"A1 {name}: config differs from baseline only in {sorted(diff) or 'nothing'}", diff <= allowed)

# ---------------------------------------------------------------- B (end-to-end, instrumented)
probe = r'''
import sys, json, os
sys.path.insert(0, os.getcwd())
import train
calls = []
orig = train.run_eval
def traced(model, loader, cfg, dev, time_it=False):
    calls.append({"ids": list(loader.dataset.ids), "time_it": time_it})
    return orig(model, loader, cfg, dev, time_it)
train.run_eval = traced
orig_save = train.torch.save
saves = []
def traced_save(obj, path, *a, **k):
    saves.append((os.path.basename(path), len(calls)))
    return orig_save(obj, path, *a, **k)
train.torch.save = traced_save
sys.argv = ["train.py"] + sys.argv[1:]
train.main()
json.dump({"calls": calls, "saves": saves}, open(os.environ["PROBE_OUT"], "w"))
'''
work = os.path.join(ROOT, "work", "protocol_probe")
os.makedirs(work, exist_ok=True)
for f in ("ground_align.json",):
    if os.path.exists(os.path.join("work", f)):
        import shutil
        shutil.copy(os.path.join("work", f), work)
out_json = os.path.join(work, "probe.json")
cmd = [sys.executable, "-c", probe, "--name", "probe", "--pfn", "attn", "--ca", "--diou", "--work_dir", work,
       "--epochs", "2", "--batch_size", "2", "--num_workers", "0", "--max_train_frames", "8", "--eval_every", "1"]
r = subprocess.run(cmd, env={**os.environ, "PROBE_OUT": out_json}, capture_output=True, text=True)
if r.returncode != 0:
    print("returncode", r.returncode, r.stdout[-1500:], r.stderr[-3000:])
check("B train.py end-to-end run succeeded", r.returncode == 0)
if r.returncode == 0:
    pr = json.load(open(out_json))
    calls = pr["calls"]
    full = make_split(Config())  # noqa
    va, te = set(full["val"]), set(full["test"])
    kinds = ["test" if set(c["ids"]) <= te else "val" if set(c["ids"]) <= va else "other" for c in calls]
    check("B every evaluation during training used validation frames only", all(k == "val" for k in kinds[:-1]), str(kinds))
    check("B test evaluated exactly once, as the last evaluation", kinds.count("test") == 1 and kinds[-1] == "test")
    best_saves = [n for n, k in pr["saves"] if n == "best.pth"]
    check("B best.pth only written right after validation evaluations (before any test call)",
          all(k <= len(calls) - 1 for n, k in pr["saves"] if n == "best.pth") and len(best_saves) >= 1,
          f"saves: {pr['saves']}")
    res = json.load(open(os.path.join(work, "runs", "probe", "test_results.json")))
    check("B test_results.json records val-based selection + provenance hashes",
          "selection" in res.get("provenance", {}) and res["provenance"]["overlay_manifest_sha256"] is not None,
          json.dumps(res["provenance"]))
# ---------------------------------------------------------------- A2
cb, ca = cfg_from_flags(sets["pp_baseline"]), cfg_from_flags(sets["acd_full"])
torch.manual_seed(0); mb = Detector(cb, 0.2)
torch.manual_seed(0); ma = Detector(ca, 0.2)
sb, sa = mb.state_dict(), ma.state_dict()
shared = set(sb) & set(sa)
extra = sorted(set(sa) - set(sb))
same = all(torch.equal(sb[k], sa[k]) for k in shared)
check("A2 same seed -> all shared parameters/buffers identical at init", same and set(sb) <= set(sa),
      f"{len(shared)} shared tensors; baseline-only: {sorted(set(sb) - set(sa))}")
check("A2 ACD-only parameters are exactly Attention-PFN score + 3 CA modules",
      all(k.startswith("pfn.score.") or k.startswith("backbone.cas.") for k in extra) and
      {k.split(".")[2] for k in extra if k.startswith("backbone.cas.")} == {"0", "1", "2"},
      f"{len(extra)} tensors, +{sum(sa[k].numel() for k in extra)} values")

# ---------------------------------------------------------------- A3
split = make_split(cb)
ids = split["train"][:24]
db = build_gt_db(cb, ids)
outs = []
import gc
for c in (cb, ca):
    ds = ConeDataset(c, ids, True, db)
    dl = torch.utils.data.DataLoader(ds, 4, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True,
                                     generator=torch.Generator().manual_seed(c.seed))
    torch.manual_seed(123 if c is cb else 456)    # global RNG state must not matter
    seq = []
    for ep in (1, 2):
        ds.epoch = ep
        for b in dl:
            seq.append((tuple(b["ids"]), b["voxels"].sum().item(), b["num"].sum().item(),
                        tuple(round(float(x.sum()), 4) for x in b["boxes"])))
    outs.append(seq)
check("A3 identical batch order + augmented samples (GT-sampling, flip/rot/scale, pillar subset) for baseline and ACD, 2 epochs",
      outs[0] == outs[1], f"{len(outs[0])} batches compared")
check("A3 epochs differ from each other (augmentation is re-drawn per epoch)", outs[0][0] != outs[0][len(outs[0]) // 2])

# ---------------------------------------------------------------- A4 (source scan)
uses = []
for f in ["train.py", "acd/model.py", "acd/data.py", "acd/evaluate.py", "acd/box_ops.py"]:
    for i, line in enumerate(open(f), 1):
        if re.search(r"\.(pfn|coord_attention|diou_loss)\b", line) and "cfg.pfn_channels" not in line:
            uses.append(f"{f}:{i}: {line.strip()}")
check("A4 flags are read only in model construction / loss (source scan)",
      all(u.startswith(("acd/model.py", "train.py")) for u in uses), "\n      " + "\n      ".join(uses))

del mb, ma, db, outs, sb, sa
gc.collect()

# ---------------------------------------------------------------- C (paper Eqs. 9-24, numerical)
from acd.model import CoordAttention, decode  # noqa: E402
from acd.box_ops import diou3d_loss  # noqa: E402
from acd.data import load_boxes  # noqa: E402
torch.manual_seed(0)
m = Detector(ca, 0.2072).eval()
nx, ny = ca.grid_size
shapes = []
hooks = [mod.register_forward_hook(lambda mod, i, o: shapes.append((tuple(i[0].shape[1:]), tuple(o.shape[1:]))))
         for mod in m.backbone.cas]
with torch.no_grad():
    fused = m.backbone(torch.zeros(1, ca.pfn_channels, ny, nx))
for h in hooks:
    h.remove()
C = ca.num_filters[0]
exp = [(C, ny // 2, nx // 2), (2 * C, ny // 4, nx // 4), (4 * C, ny // 8, nx // 8)]
check("C Eqs.13-15: CA after all three downsampling blocks, inputs C@H/2, 2C@H/4, 4C@H/8 (same shape out)",
      [s_[0] for s_ in shapes] == exp and all(a == b for a, b in shapes), f"{[s_[0] for s_ in shapes]} (H,W = {ny},{nx})")
check("C Eqs.16-17: fused map = concat of upsampled CA outputs = 6C @ H/2",
      tuple(fused.shape[1:]) == (6 * C, ny // 2, nx // 2), str(tuple(fused.shape[1:])))
cam = m.backbone.cas[1]
check("C CA reduction ratio r = 16 (shared 1x1 conv: 2C -> 2C/16)", isinstance(cam, CoordAttention) and
      cam.conv1.out_channels == max(8, 2 * C // 16) and ca.ca_reduction == 16,
      f"mid channels per block: {[c_.conv1.out_channels for c_ in m.backbone.cas]} (min 8 as in the original CA code)")
# DIoU on decoded positive anchors vs their matched GT; total loss composition
sid = split["test"][0]
gt = torch.from_numpy(load_boxes(ca, sid))
m.train()
torch.nn.init.normal_(m.box.weight, std=0.01)
x = torch.randn(1, 384, ny // 2, nx // 2) * 0.3
B = 1
out = (m.cls(x).permute(0, 2, 3, 1).reshape(B, -1), m.box(x).permute(0, 2, 3, 1).reshape(B, -1, 7),
       m.dir(x).permute(0, 2, 3, 1).reshape(B, -1, 2))
loss, parts = m.loss(out, [gt])
lab, ign, matched = m.assign(gt.float())
pos = lab > 0
man = diou3d_loss(decode(out[1][0][pos].float(), m.anchors[pos]), gt[matched[pos]].float()).sum() / pos.sum()
check("C Eqs.20-23: DIoU term == mean over POSITIVE anchors of 3D-DIoU(decode(pred residuals), matched GT)",
      abs(float(man) - parts["diou"]) < 1e-5, f"manual {float(man):.6f} vs loss {parts['diou']:.6f}, {int(pos.sum())} positives")
tot = ca.w_cls * parts["cls"] + ca.w_loc * (parts["reg"] + ca.diou_alpha * parts["diou"]) + ca.w_dir * parts["dir"]
check("C Eqs.18-19,24: total = 1.0*cls + 2.0*(SmoothL1 + 1.0*DIoU) + 0.2*dir",
      abs(float(loss) - tot) < 1e-5 and (ca.w_cls, ca.w_loc, ca.w_dir, ca.diou_alpha) == (1.0, 2.0, 0.2, 1.0),
      f"{float(loss):.6f} vs {tot:.6f}")
del m, x, out
gc.collect()
# static: dl_te constructed after the training loop
src = open("train.py").read()
check("B test DataLoader is constructed after the training loop (source order)",
      src.index("dl_te = DataLoader") > src.index("for ep in range(1,"))

n_fail = sum(not ok for _, ok, _ in OK)
print(f"\n{len(OK)} checks, {n_fail} failed")
json.dump([{"check": n, "pass": ok, "info": i} for n, ok, i in OK], open(os.path.join(ROOT, "work", "protocol_checks.json"), "w"), indent=1)
sys.exit(1 if n_fail else 0)
