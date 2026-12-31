"""Verify a cloud extraction BEFORE training: original dataset + reproduction package load correctly.

    python tests/verify_package.py --data_root ../pointcloud_annotation_3000/dataset [--recompute_bags 3]

Checks: dataset structure and point-cloud integrity (SHA256SUMS of the delivered baseline), reviewed-label
overlay (manifest hashes, all 655 reviewed frames incl. the owner's local reviews of frames 400-500 and the
frame 704 correction, actually differing from the delivered labels), split (sizes, no overlap, all val/test
frames reviewed and resolved through the overlay), and ground alignment (shipped file covers every frame and
is reproduced bit-for-bit by recomputing complete bags). Exit code 1 on any failure.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from acd.config import Config  # noqa: E402
import acd.data as D  # noqa: E402

RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond), info))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="../pointcloud_annotation_3000/dataset")
    ap.add_argument("--recompute_bags", type=int, default=3, help="complete bags to re-derive ground alignment for")
    ap.add_argument("--allow_missing_pointclouds", action="store_true", help="simulation with a partial extraction")
    a = ap.parse_args()
    cfg = Config(data_root=a.data_root)
    dr = a.data_root
    pkg = os.path.dirname(os.path.abspath(dr))

    # ---- 1. dataset structure + integrity
    sums_p = os.path.join(pkg, "SHA256SUMS.txt")
    check("dataset: SHA256SUMS.txt present (delivered baseline checksums)", os.path.exists(sums_p), sums_p)
    sums = {l.split()[1]: l.split()[0] for l in open(sums_p)} if os.path.exists(sums_p) else {}
    pcds = sorted(f for f in os.listdir(os.path.join(dr, "pointclouds")) if f.endswith(".pcd"))
    check("dataset: point clouds present", len(pcds) == 3000 or a.allow_missing_pointclouds, f"{len(pcds)} files")
    bad = [f for f in pcds if sums.get(f"dataset/pointclouds/{f}") != sha(os.path.join(dr, "pointclouds", f))]
    check("dataset: every present point cloud matches the delivered checksum", not bad, f"{len(pcds) - len(bad)}/{len(pcds)} ok")
    labs = sorted(f for f in os.listdir(os.path.join(dr, "labels")) if f.startswith("frame_"))
    lab_base = {f: sums.get(f"dataset/labels/{f}") == sha(os.path.join(dr, "labels", f)) for f in labs}
    print(f"       info: {sum(lab_base.values())}/{len(labs)} dataset label files equal the delivered baseline "
          f"(3000 on a clean extraction; the overlay supplies reviewed versions)")

    # ---- 2. overlay
    split = D.make_split(cfg)
    try:
        h = D.verify_overlay(cfg, split)
        check("overlay: MANIFEST.json hashes match every overlay file; all reviewed/val/test frames covered", True, h[:16])
    except SystemExit as e:
        check("overlay: MANIFEST.json verification", False, str(e))
    man = json.load(open(os.path.join(cfg.label_override_dir, "MANIFEST.json")))
    check("overlay: 655 reviewed frames", len(man) == 655, str(len(man)))
    local = [f"frame_{i:06d}" for i in range(400, 501)]
    check("overlay: owner's local reviews of frames 400-500 all present", all(s in man and "local review" in man[s]["source"] for s in local),
          f"{sum(s in man for s in local)}/101")
    differ = [s for s in local if man[s]["sha256"] != sums.get(f"dataset/labels/{s}.json")]
    check("overlay: frames 400-500 overlay versions differ from the delivered baseline labels (review is applied)",
          len(differ) == 101, f"{len(differ)}/101 differ")
    n_diff_all = sum(m["sha256"] != sums.get(f"dataset/labels/{s}.json") for s, m in man.items())
    print(f"       info: {n_diff_all}/655 overlay files differ from delivered labels")
    o704 = json.load(open(os.path.join(cfg.label_override_dir, "frame_000704.json")))["objects"][7]["dimensions"]
    check("overlay: frame_000704 object 7 corrected to length 0.35 (documented in splits/label_corrections.json)",
          abs(o704["length"] - 0.35) < 1e-9 and man["frame_000704"]["corrections"], str(o704))

    # ---- 3. split
    tr, va, te = split["train"], split["val"], split["test"]
    check("split: sizes train/val/test = 2173/152/308", (len(tr), len(va), len(te)) == (2173, 152, 308), f"{len(tr)}/{len(va)}/{len(te)}")
    check("split: no overlap", not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te)))
    check("split: excluded = 45 needs_review + frame_000501", len(split["excluded"]) == 46 and "frame_000501" in split["excluded"])
    rows = list(csv.DictReader(open(os.path.join(dr, "provenance", "manifest.csv"))))
    bag = {r["sample_id"]: r["source_bag"] for r in rows}
    check("split: every frame id exists in the dataset manifest", all(s in bag for s in tr + va + te))
    check("split: no rosbag shared between train and val/test", not ({bag[s] for s in tr} & {bag[s] for s in va + te}))
    check("split: every val/test frame is a reviewed overlay frame", all(s in man for s in va + te))
    # loader resolves overlay: compare boxes loaded vs overlay file for frames whose point cloud is present
    present = {f[:-4] for f in pcds}
    probe = [s for s in local if s in present and (s in va or s in te)][:10] + (["frame_000704"] if "frame_000704" in present else [])
    okl = True
    for s in probe:
        _, b, _ = D.load_frame(cfg, s)
        ov = D.read_labels(os.path.join(cfg.label_override_dir, s + ".json"))
        okl &= len(b) == len(ov) and np.allclose(b[:, 3:6], ov[:, 3:6])
    check("loader: load_frame() returns the overlay labels (frames 400-500 in val/test, frame 704)", okl and probe, f"{len(probe)} frames")

    # ---- 4. ground alignment
    gpath = os.path.join(cfg.work_dir, "ground_align.json")
    check("ground alignment: shipped work/ground_align.json present", os.path.exists(gpath))
    shipped = json.load(open(gpath))
    check("ground alignment: covers all 3000 frames", len(shipped) == 3000 and all(s in shipped for s in bag), str(len(shipped)))
    bags = defaultdict(list)
    for s, b in bag.items():
        bags[b].append(s)
    complete = sorted([b for b, ids in bags.items() if all(s in present for s in ids)], key=lambda b: len(bags[b]))
    pick = [b for b in complete if len(bags[b]) >= 5][:a.recompute_bags] or complete[:a.recompute_bags]
    if pick:
        tmp = os.path.join(ROOT, "work", "verify_align")
        os.makedirs(tmp, exist_ok=True)
        cman = os.path.join(tmp, "manifest.csv")
        os.makedirs(os.path.join(tmp, "provenance"), exist_ok=True)
        sub = [r for r in rows if r["source_bag"] in pick]
        with open(os.path.join(tmp, "provenance", "manifest.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(sub)
        os.symlink(os.path.abspath(os.path.join(dr, "pointclouds")), os.path.join(tmp, "pointclouds")) \
            if not os.path.exists(os.path.join(tmp, "pointclouds")) else None
        c2 = Config(data_root=tmp, work_dir=os.path.join(tmp, "w"))
        if os.path.exists(os.path.join(c2.work_dir, "ground_align.json")):
            os.remove(os.path.join(c2.work_dir, "ground_align.json"))
        shipped_path = os.path.join(ROOT, "work", "ground_align.json")
        os.rename(shipped_path, shipped_path + ".hold")      # force a genuine recomputation
        try:
            re_ = D.ground_alignment(c2)
        finally:
            os.rename(shipped_path + ".hold", shipped_path)
        err = max(abs(x - y) for s in re_ for x, y in zip(re_[s], shipped[s]))
        check("ground alignment: recomputed from scratch for complete bags == shipped (bit-for-bit up to 1e-9)", err < 1e-9,
              f"{len(pick)} bags, {len(re_)} frames, max |diff| {err:.2e}")
    else:
        check("ground alignment: recompute", False, "no complete bag present")
    n = sum(not ok for _, ok, _ in RES)
    print(f"\n{len(RES)} checks, {n} failed")
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
