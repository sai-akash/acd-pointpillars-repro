"""Configuration for the ACD-PointPillars reproduction.

Values marked [paper] come from Li et al., Vehicles 2026, 8(10):238.
Values marked [OpenPCDet] are OpenPCDet PointPillars defaults used where the
paper is silent. Values marked [dataset] are adaptations to this dataset.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Tuple


@dataclass
class Config:
    # ---------------- data ----------------
    data_root: str = "../pointcloud_annotation_3000/dataset"
    work_dir: str = "work"
    # Reviewed-label protocol (see prepare_reviewed.py): explicit split + reviewed label overlay.
    split_file: str = "splits/split_reviewed.json"     # if present, used instead of the automatic split
    label_override_dir: str = "reviewed_labels"        # reviewed labels take precedence over dataset/labels
    exclude_frames: Tuple[int, int] = (400, 500)      # only used by the automatic split (no split_file)
    split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)   # [paper] ~8:1:1 by sequence
    split_seed: int = 0
    class_name: str = "cone"                           # [dataset] single class (paper: big/small)

    # ground levelling [dataset]: most bags have the LiDAR pitched ~9-12 deg (preannotation
    # lidar_pitch_deg 9.0), others are level. Each bag is rigidly rotated so its fitted ground
    # plane becomes z=0 (points and boxes together); this restores the paper's 1.1 m pillar height.
    level_ground: bool = True

    # ROI / pillars
    # [dataset] all labels have x>0 (front-facing), 99% |y|<18 m.
    # z: paper uses a 1.1 m pillar. After levelling, terrain is still non-planar (local ground up to
    # ~1 m above the fitted plane at 15-30 m), so 1.1 m would drop ~12% of 15-20 m cones.
    # [-0.6, 1.2] (1.8 m) keeps ~98% of box centres (97.5% at 15-20 m).
    pc_range: Tuple[float, ...] = (0.0, -19.2, -0.6, 32.0, 19.2, 1.2)
    pillar_xy: float = 0.05                            # [paper] 0.05 x 0.05
    max_points_per_pillar: int = 32                    # [paper]
    max_pillars_train: int = 16000                     # [paper]
    max_pillars_test: int = 40000                      # [paper]
    intensity_scale: float = 1.0 / 255.0

    # augmentation
    gt_sampling: bool = True                           # [paper]
    gt_sample_num: int = 20                            # [paper] 20 large + 5 small -> single class: 20
    gt_sample_min_points: int = 3                      # [assumed]
    flip_y: bool = True                                # [paper] random flip (about x axis)
    rot_range: Tuple[float, float] = (-1.2, 1.2)       # [paper] (radians)
    scale_range: Tuple[float, float] = (0.9, 1.1)      # [paper]

    # ---------------- model ----------------
    pfn: str = "max"                                   # "max" (baseline) | "attn" (Attention-PFN)
    coord_attention: bool = False                      # CA after each downsampling block
    ca_reduction: int = 16                             # [paper]
    diou_loss: bool = False                            # 3D DIoU term
    diou_alpha: float = 1.0                            # [paper]
    pfn_channels: int = 64                             # [paper]
    layer_nums: List[int] = field(default_factory=lambda: [3, 5, 5])          # [OpenPCDet]
    layer_strides: List[int] = field(default_factory=lambda: [2, 2, 2])       # [OpenPCDet] -> H/2,H/4,H/8
    num_filters: List[int] = field(default_factory=lambda: [64, 128, 256])    # [paper] C,2C,4C
    upsample_strides: List[int] = field(default_factory=lambda: [1, 2, 4])    # [paper] -> H/2
    upsample_filters: List[int] = field(default_factory=lambda: [128, 128, 128])  # [paper] 2C each -> 6C

    # anchors  [dataset] template boxes are 0.35 x 0.35 x 0.45
    anchor_size: Tuple[float, float, float] = (0.35, 0.35, 0.45)
    anchor_rotations: Tuple[float, ...] = (0.0, 1.57)  # [paper]
    anchor_align_center: bool = False                  # [OpenPCDet] PointPillars default
    anchor_z: float = None                             # None -> median train label z
    pos_iou: float = 0.5                               # [OpenPCDet, small objects]
    neg_iou: float = 0.35                              # [OpenPCDet, small objects]

    # loss  total = 1.0*cls + 2.0*loc + 0.2*dir  [paper]
    w_cls: float = 1.0
    w_loc: float = 2.0
    w_dir: float = 0.2
    focal_alpha: float = 0.25                          # [OpenPCDet]
    focal_gamma: float = 2.0                           # [OpenPCDet]
    smooth_l1_beta: float = 1.0 / 9.0                  # [OpenPCDet]
    dir_offset: float = 0.78539                        # [OpenPCDet]

    # post-processing
    score_thresh: float = 0.10                         # [paper]
    nms_iou: float = 0.01                              # [paper]
    nms_pre_max: int = 4096                            # [OpenPCDet]
    nms_post_max: int = 500                            # [OpenPCDet]

    # ---------------- training ----------------
    epochs: int = 80                                   # [paper]
    batch_size: int = 4                                # [paper]
    lr: float = 5e-4                                   # [paper] OneCycle max lr
    weight_decay: float = 0.0014                       # [paper]
    pct_start: float = 0.4                             # [OpenPCDet]
    div_factor: float = 10.0                           # [OpenPCDet]
    grad_clip: float = 10.0                            # [OpenPCDet]
    amp: bool = True                                   # [paper]
    num_workers: int = 8
    seed: int = 0
    eval_every: int = 5
    eval_from_epoch: int = 40                          # validate every epoch after this (model selection)
    eval_iou: float = 0.5                              # [paper]
    distance_bins: Tuple[Tuple[float, float], ...] = ((0, 10), (10, 15), (15, 20))  # [paper]
    max_train_frames: int = 0                          # >0 limits frames (smoke tests)

    @property
    def grid_size(self):
        r = self.pc_range
        nx = int(round((r[3] - r[0]) / self.pillar_xy))
        ny = int(round((r[4] - r[1]) / self.pillar_xy))
        return nx, ny

    def to_dict(self):
        return asdict(self)
