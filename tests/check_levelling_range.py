"""Does ground levelling + point-cloud-range filtering discard valid cones?

For every GT box in train/val/test (reviewed overlay labels where available):
  n_raw   points inside the box in the ORIGINAL frame (no levelling, no cropping)
  n_lev   points inside the levelled (upright) box in the levelled frame, before cropping
  n_crop  same, after the pc_range crop that the voxeliser applies
A cone is "discarded" if n_raw > 0 but n_crop == 0. Writes work/crosscheck/levelling_range.json.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from acd.box_ops import points_in_boxes  # noqa: E402
from acd.config import Config  # noqa: E402
from acd.data import load_frame, read_labels, read_pcd  # noqa: E402

cfg = Config()
split = json.load(open(os.path.join(ROOT, cfg.split_file)))
r = cfg.pc_range


def label_path(sid):
    p = os.path.join(cfg.label_override_dir, sid + ".json")
    return p if os.path.exists(p) else os.path.join(cfg.data_root, "labels", sid + ".json")


out, examples = {}, []
for name in ("train", "val", "test"):
    c = Counter()
    for sid in split[name]:
        raw_pts, _ = read_pcd(os.path.join(cfg.data_root, "pointclouds", sid + ".pcd"))
        raw_box = read_labels(label_path(sid))
        lev_pts, lev_box, _ = load_frame(cfg, sid)
        if len(raw_box) == 0:
            continue
        n_raw = points_in_boxes(torch.from_numpy(raw_pts), torch.from_numpy(raw_box)).sum(1).numpy()
        inb = points_in_boxes(torch.from_numpy(lev_pts), torch.from_numpy(lev_box)).numpy()
        n_lev = inb.sum(1)
        keep = (lev_pts[:, 0] >= r[0]) & (lev_pts[:, 0] < r[3]) & (lev_pts[:, 1] >= r[1]) & (lev_pts[:, 1] < r[4]) & \
               (lev_pts[:, 2] >= r[2]) & (lev_pts[:, 2] < r[5])
        n_crop = (inb & keep[None]).sum(1)
        xy_in = (lev_box[:, 0] >= r[0]) & (lev_box[:, 0] < r[3]) & (lev_box[:, 1] >= r[1]) & (lev_box[:, 1] < r[4])
        z_in = (lev_box[:, 2] >= r[2]) & (lev_box[:, 2] < r[5])
        c["boxes"] += len(raw_box)
        c["boxes_with_raw_points"] += int((n_raw > 0).sum())
        c["boxes_zero_raw_points"] += int((n_raw == 0).sum())
        c["centre_outside_xy_range"] += int((~xy_in).sum())
        c["centre_outside_z_range"] += int((xy_in & ~z_in).sum())
        lost = (n_raw > 0) & (n_crop == 0) & xy_in
        c["DISCARDED_in_xy_range_had_points_now_none"] += int(lost.sum())
        c["partially_cropped_in_xy_range"] += int(((n_crop < n_lev) & (n_crop > 0) & xy_in).sum())
        c["raw_points_total_in_xy_range"] += int(n_raw[xy_in].sum())
        c["kept_points_total_in_xy_range"] += int(n_crop[xy_in].sum())
        c["levelled_upright_box_points_total_in_xy_range"] += int(n_lev[xy_in].sum())
        for j in np.nonzero(lost)[0][:3]:
            if len(examples) < 15:
                examples.append({"split": name, "frame": sid, "box_levelled": lev_box[j].round(3).tolist(),
                                 "n_raw": int(n_raw[j]), "n_lev": int(n_lev[j])})
    out[name] = dict(c)
    print(name, dict(c), flush=True)
out["examples_discarded"] = examples
out["pc_range"] = list(r)
os.makedirs(os.path.join(ROOT, "work", "crosscheck"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "work", "crosscheck", "levelling_range.json"), "w"), indent=1)
for e in examples:
    print(e)
