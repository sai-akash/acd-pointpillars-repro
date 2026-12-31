# ACD-PointPillars reproduction

My reproduction of *Li, Li & Na, "Deep Learning-Based LiDAR Perception for Traffic Cone Detection in
Autonomous Formula Student Electric Vehicles", Vehicles 2026, 8(10):238*
(https://www.mdpi.com/2624-8921/8/10/238) on our `pointcloud_annotation_3000` dataset.

It compares plain PointPillars with ACD-PointPillars, which adds Attention-PFN, Coordinate Attention
and a 3D-DIoU loss. Everything is written in plain PyTorch, so there's nothing to compile. The dataset
isn't in this repo: put `pointcloud_annotation_3000/` next to it.

## Results

Seed 0, one run per model, RTX 4090. The test set is 308 reviewed frames (4,285 cones), scored as AP
with 40 recall points (AP|R40) at IoU 0.5. The checkpoint was picked on validation, and the test set
was scored once.

| Model | AP_BEV | AP_3D | APAvg | FPS |
|---|---|---|---|---|
| PointPillars | 82.57 | 80.51 | 81.54 | 27.3 |
| ACD-PointPillars | 82.63 | 80.64 | 81.64 | 26.6 |
| *paper, PointPillars → ACD* | *83.31 → 86.40* | *72.72 → 77.24* | *78.02 → 81.82* | *28.6 → 25.7* |

| Distance | cones | PointPillars BEV / 3D | ACD BEV / 3D |
|---|---|---|---|
| 0–10 m | 1688 | 90.14 / 89.07 | 89.84 / 89.11 |
| 10–15 m | 1349 | 85.18 / 83.90 | 84.82 / 83.14 |
| 15–20 m | 868 | 71.78 / 67.47 | 73.42 / 69.91 |

- **Overall:** ACD gains only +0.09 APAvg, where the paper reports +3.80. That is within noise:
  validation APAvg moves 2–4 points from one epoch to the next.
- **Long range:** the only visible gain is at 15–20 m.
- **Limits:** one seed, one fixed split (19 test rosbags), so it doesn't show ACD helping or hurting.
  Several seeds and several bag splits would be needed.

The raw outputs are in `results/`:
- `results.md`: both tables;
- `runs/<name>/test_results.json`: all APs;
- `log.jsonl`: per-epoch losses and validation APs;
- `best.pth`: the evaluated checkpoint;
- `*.log`: console output of every step.

## How I set it up

- **Split:** grouped by rosbag, so no sequence appears in two splits. Train has 2,173 frames, val 152,
  test 308. Val and test use only human-reviewed frames. The frame lists are in `splits/`.
- **Labels:** `reviewed_labels/` holds the 655 reviewed label files, which override the dataset labels.
  This includes my reviews of frames 400–500 and one fix: frame 704, cone 7, length 0.02 → 0.35 m.
  I left out the 45 `needs_review` frames and frame 501, which had conflicting reviews.
- **Training labels:** 91% of the training frames still use the unreviewed pre-labels.
- **Ground levelling:** most bags have the LiDAR pitched about 9–12°. I fit the ground plane in each
  frame and level the frame so the ground is at z = 0.
- **Range:** x 0–32 m, y ±19.2 m, z −0.6–1.2 m above the ground.
- **Paper settings:** 0.05 m pillars, backbone blocks [3, 5, 5], Coordinate Attention after each block
  with r = 16, loss = cls + 2·(SmoothL1 + DIoU) + 0.2·dir, 80 epochs, batch 4.
- **Same for both models:** batches, augmentation and initial weights are identical. Only the three
  ACD changes differ (`tests/check_protocol.py`).
- **Differences from the paper:** one class (`cone`) instead of large/small, fixed 0.35×0.35×0.45 m
  boxes, a different sensor and data. So compare the gain between the two models, not absolute numbers.

## Running it

```bash
git clone --recurse-submodules https://github.com/sai-akash/acd-pointpillars-repro.git
cd acd-pointpillars-repro            # with ../pointcloud_annotation_3000 next to it
pip install -r requirements.txt
export DATA_ROOT=../pointcloud_annotation_3000/dataset

python tests/verify_package.py --data_root $DATA_ROOT     # data + labels + split check, should say "0 failed"

# re-score my checkpoints without training (CPU works, ~15 min each)
mkdir -p work/runs && cp -r results/runs/* work/runs/
python train.py --name pp_baseline_s0 --data_root $DATA_ROOT --eval_only
python train.py --name acd_full_s0 --pfn attn --ca --diou --data_root $DATA_ROOT --eval_only

# train from scratch (GPU: ~1.2 h baseline, ~1.8 h ACD on a 4090)
python train.py --name my_baseline --data_root $DATA_ROOT --seed 0 --num_workers 8
python train.py --name my_acd --pfn attn --ca --diou --data_root $DATA_ROOT --seed 0 --num_workers 8
python make_tables.py --work_dir work                     # -> work/results.md
```

Re-scoring the baseline checkpoint on CPU gave 81.56 APAvg, against 81.54 on the GPU. The small
difference comes from GPU half precision.

## Files

```
acd/            model, data loading, IoU/NMS, evaluation (KITTI-style AP|R40)
train.py        train, pick the best epoch on val, test once
make_tables.py  results tables
splits/         train/val/test split, label fix for frame 704
reviewed_labels/  reviewed label files + MANIFEST.json (sha256 per file)
work/ground_align.json  per-frame ground levelling
results/        my two runs
tests/          sanity checks and comparisons with official OpenPCDet (third_party/OpenPCDet)
```
