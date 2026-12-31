# Results on pointcloud_annotation_3000 (test split, single class `cone`, IoU 0.5, AP|R40)

Paper numbers are two-class (Large/Small) on the authors' private dataset and are shown only for reference.

## Table 4-style ablation

| Attention-PFN | CA | 3D DIoU | seeds | AP_BEV (%) | AP_3D (%) | APAvg (%) | FPS | paper mAP_BEV | paper mAP_3D | paper APAvg | paper FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  |  |  | 1 | 82.57 | 80.51 | 81.54 | 27.32 | 83.31 | 72.72 | 78.02 | 28.6 |
| √ |  |  | 0 | — | — | — | — | 84.84 | 74.59 | 79.72 | 28.1 |
|  | √ |  | 0 | — | — | — | — | 84.96 | 74.71 | 79.84 | 27.8 |
|  |  | √ | 0 | — | — | — | — | 83.88 | 73.62 | 78.75 | 28.5 |
| √ | √ |  | 0 | — | — | — | — | 86.00 | 76.58 | 81.29 | 26.6 |
| √ | √ | √ | 1 | 82.63 | 80.64 | 81.64 | 26.63 | 86.40 | 77.24 | 81.82 | 25.7 |

## Table 3-style distance analysis (PointPillars vs ACD-PointPillars)

| Distance | Model | n_GT | AP_BEV (%) | AP_3D (%) | paper mAP_BEV | paper mAP_3D |
|---|---|---|---|---|---|---|
| 0-10m | PointPillars | 1688 | 90.14 | 89.07 | 86.18 | 75.88 |
| 0-10m | ACD-PointPillars | 1688 | 89.84 | 89.11 | 88.34 | 78.57 |
| 10-15m | PointPillars | 1349 | 85.18 | 83.90 | 82.45 | 71.27 |
| 10-15m | ACD-PointPillars | 1349 | 84.82 | 83.14 | 86.74 | 76.18 |
| 15-20m | PointPillars | 868 | 71.78 | 67.47 | 77.26 | 64.67 |
| 15-20m | ACD-PointPillars | 868 | 73.42 | 69.91 | 82.91 | 72.46 |

APAvg gain ACD vs baseline: **+0.09** points (paper: +3.80).
