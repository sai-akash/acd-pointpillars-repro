"""Collect test_results.json of all runs into paper-style tables (Tables 2, 3, 4),
next to the paper's reported numbers. Mean ± std over seeds when several exist."""
import argparse, glob, json, os, re
import numpy as np

ROWS = [("pp_baseline", "", "", ""), ("attnpfn", "√", "", ""), ("ca", "", "√", ""), ("diou", "", "", "√"),
        ("attnpfn_ca", "√", "√", ""), ("acd_full", "√", "√", "√")]
# paper Table 4 (two-class; BEV L, BEV S, 3D L, 3D S, APAvg, FPS)
PAPER = {"pp_baseline": (81.78, 84.85, 72.78, 72.65, 78.02, 28.6), "attnpfn": (83.52, 86.17, 75.36, 73.82, 79.72, 28.1),
         "ca": (84.29, 85.63, 76.15, 73.27, 79.84, 27.8), "diou": (82.64, 85.12, 74.23, 73.01, 78.75, 28.5),
         "attnpfn_ca": (85.41, 86.58, 78.97, 74.19, 81.29, 26.6), "acd_full": (86.06, 86.73, 80.14, 74.34, 81.82, 25.7)}
PAPER_DIST = {"pp_baseline": {"0-10m": (86.18, 75.88), "10-15m": (82.45, 71.27), "15-20m": (77.26, 64.67)},
              "acd_full": {"0-10m": (88.34, 78.57), "10-15m": (86.74, 76.18), "15-20m": (82.91, 72.46)}}


def fmt(v):
    v = np.asarray(v, float)
    return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work_dir", default="work"); a = ap.parse_args()
    runs = {}
    for p in glob.glob(os.path.join(a.work_dir, "runs", "*", "test_results.json")):
        name = os.path.basename(os.path.dirname(p))
        m = re.match(r"(.+)_s(\d+)$", name)
        if m:
            runs.setdefault(m.group(1), []).append(json.load(open(p)))
    L = ["# Results on pointcloud_annotation_3000 (test split, single class `cone`, IoU 0.5, AP|R40)\n"]
    L.append("Paper numbers are two-class (Large/Small) on the authors' private dataset and are shown only for reference.\n")
    L.append("## Table 4-style ablation\n")
    L.append("| Attention-PFN | CA | 3D DIoU | seeds | AP_BEV (%) | AP_3D (%) | APAvg (%) | FPS | paper mAP_BEV | paper mAP_3D | paper APAvg | paper FPS |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, a1, a2, a3 in ROWS:
        rs = runs.get(key, [])
        p = PAPER[key]
        pb, p3 = (p[0] + p[1]) / 2, (p[2] + p[3]) / 2
        if rs:
            cells = [fmt([r["all"]["AP_bev"] for r in rs]), fmt([r["all"]["AP_3d"] for r in rs]),
                     fmt([r["all"]["APAvg"] for r in rs]), fmt([r["timing"]["FPS"] for r in rs])]
        else:
            cells = ["—"] * 4
        L.append(f"| {a1} | {a2} | {a3} | {len(rs)} | " + " | ".join(cells) + f" | {pb:.2f} | {p3:.2f} | {p[4]:.2f} | {p[5]} |")
    L.append("\n## Table 3-style distance analysis (PointPillars vs ACD-PointPillars)\n")
    L.append("| Distance | Model | n_GT | AP_BEV (%) | AP_3D (%) | paper mAP_BEV | paper mAP_3D |")
    L.append("|---|---|---|---|---|---|---|")
    for b in ("0-10m", "10-15m", "15-20m"):
        for key, label in (("pp_baseline", "PointPillars"), ("acd_full", "ACD-PointPillars")):
            rs = runs.get(key, [])
            pd = PAPER_DIST[key][b]
            if rs:
                L.append(f"| {b} | {label} | {rs[0][b]['n_gt']} | {fmt([r[b]['AP_bev'] for r in rs])} | {fmt([r[b]['AP_3d'] for r in rs])} | {pd[0]} | {pd[1]} |")
            else:
                L.append(f"| {b} | {label} | — | — | — | {pd[0]} | {pd[1]} |")
    if "pp_baseline" in runs and "acd_full" in runs:
        d = np.mean([r["all"]["APAvg"] for r in runs["acd_full"]]) - np.mean([r["all"]["APAvg"] for r in runs["pp_baseline"]])
        L.append(f"\nAPAvg gain ACD vs baseline: **{d:+.2f}** points (paper: +3.80).")
    txt = "\n".join(L) + "\n"
    open(os.path.join(a.work_dir, "results.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
