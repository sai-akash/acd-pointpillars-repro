"""Build the reviewed-label overlay and the reviewed val/test split.

Inputs (read only):
  reviewed_zips/*.zip                    worker returns: labels/frame_XXXXXX.json + completed_frames.csv
  <data_root>/labels/frame_000400..500   locally reviewed by the dataset owner
  <data_root>/provenance/manifest.csv    frame -> rosbag
  splits/label_corrections.json          documented corrections applied to the overlay only
Outputs:
  reviewed_labels/frame_XXXXXX.json      ALL reviewed labels (zips + local 400-500), override dataset/labels at load time
  reviewed_labels/MANIFEST.json          sha256 + source of every overlay file (checked by train.py at startup)
  splits/split_reviewed.json             train / val / test / excluded + provenance

Run this LOCALLY (where the owner's reviewed frames 400-500 exist in dataset/labels) and ship the outputs in
the reproduction ZIP. On a clean cloud extraction dataset/labels holds the delivered baseline versions, so the
script refuses to copy a local-review file whose hash equals the delivered baseline (SHA256SUMS.txt).

Rules (decided by the dataset owner, 2026-12-29):
  - 'reviewed' frames from the zips + local frames 400-500 are human-reviewed.
  - 'needs_review' frames (45) and frame_000501 (conflicting local vs. zip review) are excluded.
  - val/test = reviewed frames of the selected eval bags; unreviewed frames of those bags are
    dropped (no sequence leakage); train = every usable frame of all other bags, using the
    reviewed label version where one exists.

Usage: python prepare_reviewed.py --data_root ../pointcloud_annotation_3000/dataset
"""
import argparse
import collections
import copy
import csv
import hashlib
import io
import json
import os
import re
import shutil
import zipfile

LOCAL_REVIEWED = [f"frame_{i:06d}" for i in range(400, 501)]
EXCLUDE_ALWAYS = {"frame_000501": "conflicting reviews (local 20 boxes vs reviewer_D zip 9 boxes)"}
LABEL_RE = re.compile(r"(?:^|/)labels/(frame_\d{6})\.json$")


def read_zips(zdir):
    labels, status, origin = {}, {}, {}
    for z in sorted(f for f in os.listdir(zdir) if f.endswith(".zip")):
        with zipfile.ZipFile(os.path.join(zdir, z)) as zf:
            zl, zs = {}, {}
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                m = LABEL_RE.search(name)
                if m and info.file_size < 5_000_000:
                    zl[m.group(1)] = zf.read(info)
                elif os.path.basename(name) == "completed_frames.csv":
                    for r in csv.DictReader(io.StringIO(zf.read(info).decode("utf-8-sig"))):
                        zs[r["sample_id"].strip()] = (r["status"].strip(), (r.get("notes") or "").strip())
        for sid, data in zl.items():
            if sid in labels and labels[sid] != data:
                raise SystemExit(f"{sid}: different content in {z} and {origin[sid]} - resolve before continuing")
            labels[sid], origin[sid] = data, z
            status[sid] = zs.get(sid, ("missing_status", ""))
    return labels, status, origin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="../pointcloud_annotation_3000/dataset")
    ap.add_argument("--zips", default="reviewed_zips")
    ap.add_argument("--eval_bags", default="splits/eval_bags.json")
    ap.add_argument("--out_labels", default="reviewed_labels")
    ap.add_argument("--out_split", default="splits/split_reviewed.json")
    ap.add_argument("--corrections", default="splits/label_corrections.json")
    a = ap.parse_args()

    labels, status, origin = read_zips(a.zips)
    reviewed = {s for s, (st, _) in status.items() if st == "reviewed"}
    needs = {s for s, (st, _) in status.items() if st != "reviewed"}
    reviewed |= set(LOCAL_REVIEWED)
    excluded = {s: "needs_review: " + status[s][1] for s in needs}
    excluded.update(EXCLUDE_ALWAYS)
    reviewed -= set(excluded)

    # local reviews (frames 400-500) must be the owner's edited versions, not the delivered baseline
    sums_path = os.path.join(os.path.dirname(os.path.abspath(a.data_root)), "SHA256SUMS.txt")
    baseline = {l.split()[1]: l.split()[0] for l in open(sums_path)} if os.path.exists(sums_path) else {}
    for sid in LOCAL_REVIEWED:
        if sid in reviewed and sid not in labels:
            data = open(os.path.join(a.data_root, "labels", sid + ".json"), "rb").read()
            if baseline.get(f"dataset/labels/{sid}.json") == hashlib.sha256(data).hexdigest():
                raise SystemExit(f"{sid}: dataset/labels holds the DELIVERED BASELINE version, not the local review. "
                                 "Run prepare_reviewed.py on the machine with the reviewed labels, or use the shipped reviewed_labels/.")
            labels[sid], origin[sid] = data, "dataset/labels (owner's local review, copied into overlay)"

    corr = json.load(open(a.corrections))["corrections"] if os.path.exists(a.corrections) else []
    if os.path.exists(a.out_labels):
        shutil.rmtree(a.out_labels)
    os.makedirs(a.out_labels)
    manifest = {}
    for sid in sorted(reviewed):
        assert sid in labels, f"{sid}: reviewed but no label file found"
        obj = json.loads(labels[sid])
        assert obj.get("filename") == sid + ".pcd", sid
        assert all(o["name"] == "cone" for o in obj["objects"]), sid
        applied = []
        for c in (c for c in corr if c["frame"] == sid):
            o = obj["objects"][c["object_index"]]
            for grp, kv in c["match"].items():          # guard: correction must hit the intended object
                for k, v in kv.items():
                    assert abs(o[grp][k] - v) < 2e-3, f"{sid}: correction does not match object {c['object_index']}"
            before = copy.deepcopy(o)
            for grp, kv in c["set"].items():
                o[grp].update(kv)
            applied.append({"object_index": c["object_index"], "before": before, "after": copy.deepcopy(o)})
        data = labels[sid] if not applied else (json.dumps(obj, indent="\t") + "\n").encode()
        with open(os.path.join(a.out_labels, sid + ".json"), "wb") as f:
            f.write(data)
        manifest[sid] = {"sha256": hashlib.sha256(data).hexdigest(), "source": origin[sid], "corrections": applied}
    with open(os.path.join(a.out_labels, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    rows = list(csv.DictReader(open(os.path.join(a.data_root, "provenance", "manifest.csv"))))
    bag = {r["sample_id"]: r["source_bag"] for r in rows}
    eb = json.load(open(a.eval_bags))
    split = {"train": [], "val": [], "test": [], "excluded": {}, "dropped_unreviewed_in_eval_bags": []}
    for sid in sorted(bag):
        if sid in excluded:
            split["excluded"][sid] = excluded[sid]
            continue
        b = bag[sid]
        target = "test" if b in eb["test_bags"] else "val" if b in eb["val_bags"] else "train"
        if target != "train" and sid not in reviewed:
            split["dropped_unreviewed_in_eval_bags"].append(sid)
            continue
        split[target].append(sid)
    split["reviewed_frames"] = sorted(reviewed)
    split["label_sources"] = {s: origin[s] for s in sorted(reviewed)}
    split["corrections"] = {s: m["corrections"] for s, m in manifest.items() if m["corrections"]}
    split["eval_bags"] = eb
    os.makedirs(os.path.dirname(a.out_split), exist_ok=True)
    with open(a.out_split, "w") as f:
        json.dump(split, f, indent=1)

    for k in ("train", "val", "test"):
        n_rev = sum(s in reviewed for s in split[k])
        print(f"{k:5s} {len(split[k]):5d} frames ({n_rev} reviewed)")
    print(f"excluded {len(split['excluded'])}, dropped unreviewed in eval bags {len(split['dropped_unreviewed_in_eval_bags'])}")
    print(f"reviewed label overlay files: {len(manifest)} -> {a.out_labels}/ (+MANIFEST.json); "
          f"local 400-500 copied: {sum('local review' in m['source'] for m in manifest.values())}; "
          f"corrections applied: {sum(len(m['corrections']) for m in manifest.values())}")
    for k in ("val", "test"):
        with open(f"splits/{k}_frames.txt", "w") as f:
            f.write("\n".join(split[k]) + "\n")


if __name__ == "__main__":
    main()
