"""AP|R40 at IoU 0.5 for BEV and 3D: exact port of the official KITTI evaluator used by OpenPCDet
(pcdet/datasets/kitti/kitti_object_eval_python/eval.py: get_thresholds, compute_statistics_jit,
eval_class, get_mAP_R40), with rotated IoU from acd.box_ops (verified against the evaluator's own
rotate_iou kernel in tests/crosscheck_openpcdet.py).

Ignore flags follow KITTI semantics (0 = evaluated, 1 = ignored "don't care", -1 = other class):
  GT : 1 if outside the point-cloud range (undetectable) or outside the distance bin.
  Det: 1 if its centre is outside the distance bin (never a FP; may still absorb an ignored GT).
There is no 2D-image difficulty, so every in-range GT counts as "moderate".
Distance d = sqrt(x^2 + y^2) of the box centre [paper Eq. 32].
"""
import numpy as np
import torch

from .box_ops import pairwise_iou

N_SAMPLE_PTS = 41
NO_DETECTION = -10000000


def get_thresholds(scores, num_gt, num_sample_pts=N_SAMPLE_PTS):
    scores = np.sort(scores)[::-1]
    current_recall, thresholds = 0.0, []
    for i, score in enumerate(scores):
        l_recall = (i + 1) / num_gt
        r_recall = (i + 2) / num_gt if i < len(scores) - 1 else l_recall
        if (r_recall - current_recall) < (current_recall - l_recall) and i < len(scores) - 1:
            continue
        thresholds.append(score)
        current_recall += 1 / (num_sample_pts - 1.0)
    return thresholds


def compute_statistics(overlaps, dt_scores, ignored_gt, ignored_det, min_overlap, thresh=0.0, compute_fp=False):
    """overlaps (D, G). Mirrors compute_statistics_jit (no DontCare regions, no AOS)."""
    det_size, gt_size = overlaps.shape
    assigned = np.zeros(det_size, bool)
    below = dt_scores < thresh if compute_fp else np.zeros(det_size, bool)
    tp = fp = fn = 0
    thresholds = []
    for i in range(gt_size):
        if ignored_gt[i] == -1:
            continue
        det_idx, valid, max_overlap, assigned_ignored_det = -1, NO_DETECTION, 0.0, False
        for j in np.nonzero(overlaps[:, i] > min_overlap)[0]:     # other j cannot satisfy any branch
            if ignored_det[j] == -1 or assigned[j] or below[j]:
                continue
            ov, sc = overlaps[j, i], dt_scores[j]
            if not compute_fp and sc > valid:
                det_idx, valid = j, sc
            elif compute_fp and (ov > max_overlap or assigned_ignored_det) and ignored_det[j] == 0:
                max_overlap, det_idx, valid, assigned_ignored_det = ov, j, 1, False
            elif compute_fp and valid == NO_DETECTION and ignored_det[j] == 1:
                det_idx, valid, assigned_ignored_det = j, 1, True
        if valid == NO_DETECTION and ignored_gt[i] == 0:
            fn += 1
        elif valid != NO_DETECTION and (ignored_gt[i] == 1 or ignored_det[det_idx] == 1):
            assigned[det_idx] = True
        elif valid != NO_DETECTION:
            tp += 1
            thresholds.append(dt_scores[det_idx])
            assigned[det_idx] = True
    if compute_fp:
        fp = int((~(assigned | (ignored_det == -1) | (ignored_det == 1) | below)).sum())
    return tp, fp, fn, thresholds


def eval_ap_r40(frames, min_overlap):
    """frames: list of (overlaps (D,G), dt_scores (D,), ignored_gt (G,), ignored_det (D,))."""
    n_valid_gt = int(sum((f[2] == 0).sum() for f in frames))
    if n_valid_gt == 0:
        return float("nan")
    tps = []
    for ov, sc, ig, idt in frames:
        tps += compute_statistics(ov, sc, ig, idt, min_overlap)[3]
    thresholds = get_thresholds(np.asarray(tps, np.float64), n_valid_gt)
    prec = np.zeros(N_SAMPLE_PTS)
    for k, t in enumerate(thresholds):
        tp = fp = 0
        for ov, sc, ig, idt in frames:
            a, b, _, _ = compute_statistics(ov, sc, ig, idt, min_overlap, thresh=t, compute_fp=True)
            tp += a; fp += b
        prec[k] = tp / (tp + fp) if tp + fp else 0.0
    for k in range(len(thresholds)):
        prec[k] = prec[k:].max()
    return float(prec[1:].sum() / 40 * 100)


def evaluate(preds, gts, cfg):
    """preds: list of (boxes (N,7), scores (N,)); gts: list of (M,7). Returns AP_bev / AP_3d / APAvg per bin."""
    r = cfg.pc_range
    data = []
    for (db, ds), g in zip(preds, gts):
        g, db, ds = g.double().cpu(), db.double().cpu(), ds.double().cpu()
        data.append({
            "bev": pairwise_iou(db, g, bev_only=True).numpy(), "3d": pairwise_iou(db, g).numpy(),
            "scores": ds.numpy(),
            "gin": ((g[:, 0] >= r[0]) & (g[:, 0] < r[3]) & (g[:, 1] >= r[1]) & (g[:, 1] < r[4])).numpy(),
            "gd": torch.hypot(g[:, 0], g[:, 1]).numpy(), "dd": torch.hypot(db[:, 0], db[:, 1]).numpy()})
    out = {}
    for name, rng in [("all", None)] + [(f"{a}-{b}m", (a, b)) for a, b in cfg.distance_bins]:
        res = {}
        for mode in ("bev", "3d"):
            frames, ngt = [], 0
            for d in data:
                gv = d["gin"] if rng is None else d["gin"] & (d["gd"] >= rng[0]) & (d["gd"] < rng[1])
                dv = np.ones(len(d["scores"]), bool) if rng is None else (d["dd"] >= rng[0]) & (d["dd"] < rng[1])
                frames.append((d[mode], d["scores"], np.where(gv, 0, 1), np.where(dv, 0, 1)))
                ngt += int(gv.sum())
            res[f"AP_{mode}"] = eval_ap_r40(frames, cfg.eval_iou)
            res["n_gt"] = ngt
        res["APAvg"] = (res["AP_bev"] + res["AP_3d"]) / 2
        out[name] = res
    return out
