"""Dataset: binary PCD reader, labelCloud JSON labels, sequence-grouped split,
GT-sampling database, augmentation, and pillar voxelization.

The source dataset directory is only ever READ. All derived files go to work_dir.
"""
import csv
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------- IO
def read_pcd(path):
    """Binary PCD with float32 fields. Returns (N,4) x,y,z,intensity (intensity=0 if absent)."""
    with open(path, "rb") as f:
        buf = f.read()
    end = buf.index(b"DATA binary\n") + len(b"DATA binary\n")
    header = buf[:end].decode("ascii", "replace").splitlines()
    meta = {l.split()[0]: l.split()[1:] for l in header if l and not l.startswith("#")}
    fields = meta["FIELDS"]
    sizes = [int(s) for s in meta["SIZE"]]
    types = meta["TYPE"]
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    npts = int(meta["POINTS"][0])
    dt = np.dtype([(f"{n}_{k}" if c > 1 else n, {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2",
                                                    ("U", 4): "<u4", ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}[(t, s)])
                   for n, s, t, c in zip(fields, sizes, types, counts) for k in range(c)])
    arr = np.frombuffer(buf, dtype=dt, count=npts, offset=end)
    out = np.zeros((npts, 4), np.float32)
    for i, n in enumerate(["x", "y", "z"]):
        out[:, i] = arr[n]
    has_i = "intensity" in fields
    if has_i:
        out[:, 3] = arr["intensity"]
    m = np.isfinite(out).all(1)
    return out[m], has_i


def read_labels(path, class_name="cone"):
    with open(path) as f:
        objs = json.load(f)["objects"]
    boxes = []
    for o in objs:
        if o["name"] != class_name:
            continue
        c, d, r = o["centroid"], o["dimensions"], o["rotations"]
        boxes.append([c["x"], c["y"], c["z"], d["length"], d["width"], d["height"], r["z"]])
    return np.asarray(boxes, np.float32).reshape(-1, 7)


# ---------------------------------------------------------------- split
def make_split(cfg):
    """Group by source rosbag (complete continuous sequence), assign groups to
    train/val/test greedily to approach the target ratio. Deterministic."""
    os.makedirs(cfg.work_dir, exist_ok=True)
    if cfg.split_file and os.path.exists(cfg.split_file):
        with open(cfg.split_file) as f:
            return json.load(f)
    out = os.path.join(cfg.work_dir, "split.json")
    if os.path.exists(out):
        with open(out) as f:
            return json.load(f)
    rows = list(csv.DictReader(open(os.path.join(cfg.data_root, "provenance", "manifest.csv"))))
    lo, hi = cfg.exclude_frames
    groups = defaultdict(list)
    excluded = []
    for r in rows:
        sid = r["sample_id"]
        num = int(sid.split("_")[1])
        if lo <= num <= hi:
            excluded.append(sid)
            continue
        groups[r["source_bag"]].append(sid)
    keys = sorted(groups)
    rng = random.Random(cfg.split_seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # largest first, ties keep shuffled order
    total = sum(len(v) for v in groups.values())
    target = [total * r for r in cfg.split_ratio]
    split = {"train": [], "val": [], "test": []}
    names = ["train", "val", "test"]
    bag_of = {}
    for k in keys:
        deficit = [target[i] - len(split[n]) for i, n in enumerate(names)]
        # never put a group bigger than the remaining deficit into val/test unless train is full
        i = int(np.argmax([d / target[j] for j, d in enumerate(deficit)]))
        if i > 0 and len(groups[k]) > deficit[i] * 1.5 and deficit[0] > 0:
            i = 0
        split[names[i]].extend(sorted(groups[k]))
        bag_of[k] = names[i]
    for n in names:
        split[n].sort()
    split["excluded"] = sorted(excluded)
    split["bags"] = bag_of
    with open(out, "w") as f:
        json.dump(split, f, indent=1)
    return split


# ---------------------------------------------------------------- ground levelling
MAX_TILT_DEG = 20.0      # real sensor pitch is <= ~12 deg; steeper "ground" planes are walls/ramps


def _ground_seeds(points, cell=2.0):
    """Lowest point of every 2 m BEV cell in the forward region (classic ground-seed selection:
    walls, vehicles and cones never provide the lowest point of a cell that also contains ground)."""
    m = (points[:, 0] > 1) & (points[:, 0] < 32) & (np.abs(points[:, 1]) < 20)
    p = points[m, :3].astype(np.float64)
    if len(p) < 50:
        return p, p
    key = np.floor(p[:, 0] / cell).astype(np.int64) * 1000 + np.floor((p[:, 1] + 20) / cell).astype(np.int64)
    order = np.lexsort((p[:, 2], key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    return p[order][first], p


def _fit_ground(points, rng, iters=500, seed_thr=0.15, refine_thr=0.08):
    """RANSAC on per-cell lowest points (tilt <= MAX_TILT_DEG), PCA refinement on all points near the
    plane. Returns (n, d, seed_inlier_frac) with n_z > 0, plane n.p + d = 0; or None."""
    seeds, p = _ground_seeds(points)
    if len(seeds) < 10:
        return None
    nz_min = np.cos(np.radians(MAX_TILT_DEG))
    best, bn = None, -1
    for _ in range(iters):
        s = seeds[rng.choice(len(seeds), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if n[2] < nz_min:
            continue
        inl = np.abs(seeds @ n - n @ s[0]) < seed_thr
        if inl.sum() > bn:
            bn, best, bnormal, bd = inl.sum(), inl, n, -n @ s[0]
    if best is None:
        return None
    q = p[np.abs(p @ bnormal + bd) < refine_thr]
    if len(q) < 30:
        q = seeds[best]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]
    if n[2] < 0:
        n = -n
    if n[2] < nz_min:
        return None
    return n, -n @ c, bn / len(seeds)


def _rot_to_z(n):
    """Minimal rotation R with R @ n = e_z (Rodrigues)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), n @ z
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def _valid_fit(f, min_inliers=0.5):
    # >= 50% of the per-cell lowest points on the plane, sensor 0.2-2.5 m above it
    return f is not None and f[2] >= min_inliers and 0.2 <= f[1] / f[0][2] <= 2.5


def _agree(f, g, max_deg, max_dh):
    return np.degrees(np.arccos(np.clip(f[0] @ g[0], -1, 1))) <= max_deg and abs(f[1] / f[0][2] - g[1] / g[0][2]) <= max_dh


def ground_alignment(cfg, max_dev_deg=3.0, max_dev_h=0.15):
    """Per-frame rigid transform p' = R p + [0,0,d] that levels the fitted ground plane to z = 0.

    Many recordings have the LiDAR pitched ~9-12 deg (dataset/preannotation_parameters.yaml:
    lidar_pitch_deg 9.0), others are level, and vehicle pitch varies within a bag. Label-free:
      1. per frame: RANSAC on per-cell lowest points + PCA refinement (_fit_ground), seeded by frame id;
      2. per bag: consensus plane = the valid frame fit agreeing (<=3 deg, <=0.15 m) with most others;
      3. a frame uses its own fit if valid and consistent with the consensus (or if the bag has no
         consensus), otherwise the consensus plane; bags without any valid fit stay unlevelled
         (identity rotation, nominal 0.9 m sensor height).
    Cached as work_dir/ground_align.json {sample_id: [R(9), d]}."""
    path = os.path.join(cfg.work_dir, "ground_align.json")
    shipped = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", "ground_align.json")
    for p in (path, shipped):       # a custom --work_dir falls back to the alignment shipped with the package
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    os.makedirs(cfg.work_dir, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(cfg.data_root, "provenance", "manifest.csv"))))
    bags = defaultdict(list)
    for r in rows:
        bags[r["source_bag"]].append(r["sample_id"])
    out, report = {}, {}
    for bag, ids in sorted(bags.items()):
        ids = sorted(ids)
        fits = {}
        for sid in ids:
            pts, _ = read_pcd(os.path.join(cfg.data_root, "pointclouds", sid + ".pcd"))
            fits[sid] = _fit_ground(pts, np.random.default_rng(int(sid.split("_")[1])))
        good = {k: f for k, f in fits.items() if _valid_fit(f)}
        ref, support = None, 0
        if good:
            gl = list(good.values())
            votes = [sum(_agree(f, g, max_dev_deg, max_dev_h) for g in gl) for f in gl]
            i = int(np.argmax(votes))
            group = [g for g in gl if _agree(gl[i], g, max_dev_deg, max_dev_h)]
            n_ref = np.mean([g[0] for g in group], 0)
            n_ref /= np.linalg.norm(n_ref)
            ref, support = (n_ref, float(np.median([g[1] for g in group]))), len(group) / len(gl)
        used = fallback = 0
        for sid in ids:
            f = good.get(sid)
            if f is not None and (ref is None or support < 0.3 or _agree(f, ref, max_dev_deg, 2 * max_dev_h)):
                n, d = f[0], float(f[1]); used += 1
            elif ref is not None:
                n, d = ref; fallback += 1
            else:
                n, d = np.array([0.0, 0.0, 1.0]), 0.9
            out[sid] = _rot_to_z(n).reshape(-1).tolist() + [d]
        report[bag] = {"frames": len(ids), "valid_fits": len(good), "own_fit_used": used, "consensus_used": fallback,
                       "consensus_support": support,
                       "bag_pitch_deg": None if ref is None else float(np.degrees(np.arctan2(ref[0][0], ref[0][2]))),
                       "bag_roll_deg": None if ref is None else float(np.degrees(np.arctan2(ref[0][1], ref[0][2]))),
                       "bag_sensor_height": None if ref is None else ref[1] / ref[0][2]}
    with open(path, "w") as f:
        json.dump(out, f)
    with open(os.path.join(cfg.work_dir, "ground_align_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return out


_ALIGN = {}


def label_path(cfg, sid):
    """Reviewed overlay (reviewed_labels/) takes precedence over dataset/labels."""
    lp = os.path.join(cfg.label_override_dir or "", sid + ".json")
    return lp if cfg.label_override_dir and os.path.exists(lp) else os.path.join(cfg.data_root, "labels", sid + ".json")


def _alignment(cfg, sid):
    key = os.path.abspath(cfg.work_dir)
    if key not in _ALIGN:
        _ALIGN[key] = ground_alignment(cfg)
    a = _ALIGN[key][sid]
    return np.asarray(a[:9], np.float32).reshape(3, 3), np.float32(a[9])


def load_boxes(cfg, sid):
    """Boxes (M,7) only (no point cloud read), ground-levelled if cfg.level_ground."""
    boxes = read_labels(label_path(cfg, sid), cfg.class_name)
    if cfg.level_ground and len(boxes):
        R, d = _alignment(cfg, sid)
        boxes[:, :3] = boxes[:, :3] @ R.T
        boxes[:, 2] += d      # boxes stay upright; yaw change of a minimal pitch/roll rotation is negligible
    return boxes


def load_frame(cfg, sid):
    """Points (N,4) and boxes (M,7), ground-levelled if cfg.level_ground."""
    pts, has_i = read_pcd(os.path.join(cfg.data_root, "pointclouds", sid + ".pcd"))
    if cfg.level_ground:
        R, d = _alignment(cfg, sid)
        pts[:, :3] = pts[:, :3] @ R.T
        pts[:, 2] += d
    return pts, load_boxes(cfg, sid), has_i


# ---------------------------------------------------------------- GT database
def build_gt_db(cfg, train_ids):
    """GT-sampling database from the given (training) frames only. The cache file name encodes the frame
    list, sampling settings, levelling flag and reviewed-label manifest, so a database built for a smoke test
    or with other labels is never reused by a full run."""
    import hashlib
    os.makedirs(cfg.work_dir, exist_ok=True)
    man = os.path.join(cfg.label_override_dir or "", "MANIFEST.json")
    key = hashlib.sha1(json.dumps([sorted(train_ids), cfg.gt_sample_min_points, cfg.level_ground, cfg.class_name,
                                   file_sha256(man) if cfg.label_override_dir and os.path.exists(man) else None]).encode()).hexdigest()[:12]
    path = os.path.join(cfg.work_dir, f"gt_db_{key}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    from .box_ops import points_in_boxes
    pts_all, offs, boxes = [], [0], []
    for sid in train_ids:
        pts, bx, _ = load_frame(cfg, sid)
        if len(bx) == 0:
            continue
        m = points_in_boxes(torch.from_numpy(pts), torch.from_numpy(bx)).numpy()
        for j in range(len(bx)):
            p = pts[m[j]]
            if len(p) < cfg.gt_sample_min_points:
                continue
            pts_all.append(p)
            offs.append(offs[-1] + len(p))
            boxes.append(bx[j])
    db = {"points": np.concatenate(pts_all).astype(np.float32), "offsets": np.asarray(offs, np.int64),
          "boxes": np.stack(boxes).astype(np.float32)}
    np.savez(path, **db)
    return db


def _bev_aabb(boxes):
    c, s = np.abs(np.cos(boxes[:, 6])), np.abs(np.sin(boxes[:, 6]))
    hx = (boxes[:, 3] * c + boxes[:, 4] * s) / 2
    hy = (boxes[:, 3] * s + boxes[:, 4] * c) / 2
    return np.stack([boxes[:, 0] - hx, boxes[:, 1] - hy, boxes[:, 0] + hx, boxes[:, 1] + hy], 1)


def _overlap_any(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), bool)
    return (a[:, None, 0] < b[None, :, 2]) & (a[:, None, 2] > b[None, :, 0]) & \
           (a[:, None, 1] < b[None, :, 3]) & (a[:, None, 3] > b[None, :, 1])


def gt_sample(points, boxes, db, n, rng):
    if n <= 0 or len(db["boxes"]) == 0:
        return points, boxes
    idx = rng.choice(len(db["boxes"]), size=min(n, len(db["boxes"])), replace=False)
    cand = db["boxes"][idx]
    exist = _bev_aabb(boxes)
    ca = _bev_aabb(cand)
    ok = ~_overlap_any(ca, exist).any(1) if len(exist) else np.ones(len(cand), bool)
    keep = []
    for i in np.nonzero(ok)[0]:  # collision among sampled boxes
        if keep and _overlap_any(ca[i:i + 1], ca[keep]).any():
            continue
        keep.append(i)
    if not keep:
        return points, boxes
    sel = cand[keep]
    from .box_ops import points_in_boxes
    inside = points_in_boxes(torch.from_numpy(points), torch.from_numpy(sel)).numpy().any(0)
    new_pts = [points[~inside]] + [db["points"][db["offsets"][idx[i]]:db["offsets"][idx[i] + 1]] for i in keep]
    return np.concatenate(new_pts), np.concatenate([boxes, sel])


def augment(points, boxes, cfg, rng):
    if cfg.flip_y and rng.random() < 0.5:
        points[:, 1] = -points[:, 1]
        boxes[:, 1] = -boxes[:, 1]
        boxes[:, 6] = -boxes[:, 6]
    a = rng.uniform(*cfg.rot_range)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s], [s, c]], np.float32)
    points[:, :2] = points[:, :2] @ R.T
    boxes[:, :2] = boxes[:, :2] @ R.T
    boxes[:, 6] += a
    sc = rng.uniform(*cfg.scale_range)
    points[:, :3] *= sc
    boxes[:, :6] *= sc
    return points, boxes


# ---------------------------------------------------------------- voxelization
def voxelize(points, cfg, train, rng):
    r = cfg.pc_range
    m = (points[:, 0] >= r[0]) & (points[:, 0] < r[3]) & (points[:, 1] >= r[1]) & (points[:, 1] < r[4]) & \
        (points[:, 2] >= r[2]) & (points[:, 2] < r[5])
    p = points[m]
    if train:
        p = p[rng.permutation(len(p))]
    nx, ny = cfg.grid_size
    ix = ((p[:, 0] - r[0]) / cfg.pillar_xy).astype(np.int64).clip(0, nx - 1)
    iy = ((p[:, 1] - r[1]) / cfg.pillar_xy).astype(np.int64).clip(0, ny - 1)
    lin = iy * nx + ix
    order = np.argsort(lin, kind="stable")
    lin_s = lin[order]
    uniq, start, cnt = np.unique(lin_s, return_index=True, return_counts=True)
    rank = np.arange(len(lin_s)) - np.repeat(start, cnt)
    maxp = cfg.max_pillars_train if train else cfg.max_pillars_test
    pid = np.repeat(np.arange(len(uniq)), cnt)
    if len(uniq) > maxp:
        chosen = rng.choice(len(uniq), maxp, replace=False) if train else np.arange(maxp)
        remap = -np.ones(len(uniq), np.int64)
        remap[np.sort(chosen)] = np.arange(maxp)
        pid = remap[pid]
        uniq = uniq[np.sort(chosen)]
    keep = (rank < cfg.max_points_per_pillar) & (pid >= 0)
    P = len(uniq)
    vox = np.zeros((P, cfg.max_points_per_pillar, 4), np.float32)
    vox[pid[keep], rank[keep]] = p[order][keep]
    vox[..., 3] *= cfg.intensity_scale
    num = np.minimum(cnt, cfg.max_points_per_pillar) if P == len(cnt) else \
        np.bincount(pid[keep], minlength=P)
    coords = np.stack([uniq // nx, uniq % nx], 1)  # (iy, ix)
    return vox, num.astype(np.int32), coords.astype(np.int32)


def file_sha256(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify_overlay(cfg, split):
    """Fail loudly unless the reviewed-label overlay is complete and unmodified: every reviewed frame and every
    val/test frame must have an overlay file whose sha256 matches reviewed_labels/MANIFEST.json."""
    if not cfg.label_override_dir:
        return None
    mpath = os.path.join(cfg.label_override_dir, "MANIFEST.json")
    if not os.path.exists(mpath):
        raise SystemExit(f"missing {mpath}: the reviewed-label overlay is not installed (run from the package root)")
    man = json.load(open(mpath))
    need = set(split.get("reviewed_frames", [])) | set(split["val"]) | set(split["test"])
    missing = sorted(need - set(man))
    if missing:
        raise SystemExit(f"{len(missing)} reviewed/val/test frames have no overlay entry, e.g. {missing[:5]}")
    bad = [sid for sid, m in man.items()
           if file_sha256(os.path.join(cfg.label_override_dir, sid + ".json")) != m["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} overlay files do not match MANIFEST.json, e.g. {bad[:5]}")
    return file_sha256(mpath)


class ConeDataset(Dataset):
    """Training randomness (GT-sampling, flip/rotation/scale, point shuffle, pillar subset) is drawn from
    np.random.default_rng([seed, epoch, index]), so every model configuration trained with the same seed
    sees exactly the same augmented sample stream (set .epoch before each epoch; no persistent workers)."""

    def __init__(self, cfg, ids, train, gt_db=None):
        self.cfg, self.ids, self.train, self.db = cfg, ids, train, gt_db
        self.epoch = 0

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cfg, sid = self.cfg, self.ids[i]
        pts, boxes, has_i = load_frame(cfg, sid)
        rng = np.random.default_rng([cfg.seed, self.epoch, i] if self.train else i)
        if self.train:
            if cfg.gt_sampling and self.db is not None:
                pts, boxes = gt_sample(pts, boxes, self.db, cfg.gt_sample_num, rng)
            pts, boxes = augment(pts, boxes, cfg, rng)
        r = cfg.pc_range
        if self.train:  # OpenPCDet mask_boxes_outside_range_numpy (use_center_to_filter): centre inside full 3D range
            bm = ((boxes[:, :3] >= np.asarray(r[:3], np.float32)) & (boxes[:, :3] <= np.asarray(r[3:], np.float32))).all(1)
            boxes = boxes[bm]
        vox, num, coords = voxelize(pts, cfg, self.train, rng)
        return {"id": sid, "voxels": vox, "num": num, "coords": coords, "boxes": boxes, "has_intensity": has_i}


def collate(batch):
    vox = torch.from_numpy(np.concatenate([b["voxels"] for b in batch]))
    num = torch.from_numpy(np.concatenate([b["num"] for b in batch]))
    coords = torch.from_numpy(np.concatenate(
        [np.pad(b["coords"], ((0, 0), (1, 0)), constant_values=k) for k, b in enumerate(batch)]))
    return {"ids": [b["id"] for b in batch], "voxels": vox, "num": num, "coords": coords,
            "boxes": [torch.from_numpy(b["boxes"]) for b in batch], "batch_size": len(batch)}
