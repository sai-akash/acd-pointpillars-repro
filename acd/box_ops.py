"""Rotated 3D box geometry in pure PyTorch (no CUDA extensions needed).

Boxes are (x, y, z, l, w, h, yaw) with z the box center, yaw about +z.
All intersection code is differentiable w.r.t. box parameters (used for DIoU).
"""
import math
import torch


def limit_period(val, offset=0.5, period=math.pi):
    return val - torch.floor(val / period + offset) * period


def bev_corners(boxes):
    """boxes (N,7) -> corners (N,4,2), counter-clockwise."""
    x, y, l, w, a = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    sx = boxes.new_tensor([0.5, -0.5, -0.5, 0.5])
    sy = boxes.new_tensor([0.5, 0.5, -0.5, -0.5])
    px = l[:, None] * sx[None]
    py = w[:, None] * sy[None]
    c, s = torch.cos(a)[:, None], torch.sin(a)[:, None]
    cx = x[:, None] + c * px - s * py
    cy = y[:, None] + s * px + c * py
    return torch.stack([cx, cy], -1)


def _inside(pts, rect, eps=1e-6):
    """pts (N,P,2), rect corners (N,4,2) -> (N,P) bool."""
    a, b, d = rect[:, 0:1], rect[:, 1:2], rect[:, 3:4]
    ab, ad, ap = b - a, d - a, pts - a
    pab = (ap * ab).sum(-1)
    pad = (ap * ad).sum(-1)
    return (pab >= -eps) & (pab <= (ab * ab).sum(-1) + eps) & (pad >= -eps) & (pad <= (ad * ad).sum(-1) + eps)


def bev_intersection_area(ca, cb):
    """Paired rotated rectangle intersection. ca, cb (N,4,2) -> (N,)."""
    n = ca.shape[0]
    if n == 0:
        return ca.new_zeros(0)
    # edge intersections 4x4
    p1 = ca[:, :, None, :]                       # (N,4,1,2)
    p2 = ca.roll(-1, 1)[:, :, None, :]
    q1 = cb[:, None, :, :]                       # (N,1,4,2)
    q2 = cb.roll(-1, 1)[:, None, :, :]
    r = p2 - p1
    s = q2 - q1
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]             # (N,4,4)
    qp = q1 - p1
    den_safe = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
    t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / den_safe
    u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den_safe
    valid_e = (den.abs() >= 1e-9) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    pe = (p1 + t[..., None] * r).reshape(n, 16, 2)
    valid_e = valid_e.reshape(n, 16)

    va = _inside(ca, cb)
    vb = _inside(cb, ca)
    pts = torch.cat([ca, cb, pe], 1)             # (N,24,2)
    valid = torch.cat([va, vb, valid_e], 1)      # (N,24)

    cnt = valid.sum(1, keepdim=True).clamp(min=1)
    center = (pts * valid[..., None]).sum(1) / cnt               # (N,2)
    rel = pts - center[:, None]
    ang = torch.atan2(rel[..., 1], rel[..., 0]).detach()
    ang = torch.where(valid, ang, torch.full_like(ang, 1e4))
    order = ang.argsort(1)
    sp = torch.gather(pts, 1, order[..., None].expand(-1, -1, 2))
    sv = torch.gather(valid, 1, order)
    first = sp[:, :1].expand_as(sp)
    sp = torch.where(sv[..., None], sp, first)   # invalid -> first valid point (zero area contribution)
    nxt = sp.roll(-1, 1)
    area = 0.5 * (sp[..., 0] * nxt[..., 1] - nxt[..., 0] * sp[..., 1]).sum(1).abs()
    return torch.where(valid.sum(1) >= 3, area, torch.zeros_like(area))


def paired_iou3d(a, b, bev_only=False):
    """IoU between paired boxes a[i], b[i]. Returns (iou, inter3d, vol_a, vol_b)."""
    inter = bev_intersection_area(bev_corners(a), bev_corners(b))
    if bev_only:
        aa = a[:, 3] * a[:, 4]
        ab = b[:, 3] * b[:, 4]
        return inter / (aa + ab - inter).clamp(min=1e-8)
    za0, za1 = a[:, 2] - a[:, 5] / 2, a[:, 2] + a[:, 5] / 2
    zb0, zb1 = b[:, 2] - b[:, 5] / 2, b[:, 2] + b[:, 5] / 2
    hz = (torch.min(za1, zb1) - torch.max(za0, zb0)).clamp(min=0)
    inter3 = inter * hz
    va = a[:, 3] * a[:, 4] * a[:, 5]
    vb = b[:, 3] * b[:, 4] * b[:, 5]
    return inter3 / (va + vb - inter3).clamp(min=1e-8)


def diou3d_loss(pred, gt):
    """L = 1 - IoU3D + ||c_p - c_g||^2 / D^2, D = diagonal of smallest enclosing cuboid
    (axis-aligned enclosure of both boxes' corners). [paper Eqs. 18-24]"""
    iou = paired_iou3d(pred, gt)
    cp, cg = bev_corners(pred), bev_corners(gt)
    allc = torch.cat([cp, cg], 1)
    mn, mx = allc.min(1).values, allc.max(1).values
    z0 = torch.min(pred[:, 2] - pred[:, 5] / 2, gt[:, 2] - gt[:, 5] / 2)
    z1 = torch.max(pred[:, 2] + pred[:, 5] / 2, gt[:, 2] + gt[:, 5] / 2)
    d2 = ((mx - mn) ** 2).sum(1) + (z1 - z0) ** 2
    rho2 = ((pred[:, :3] - gt[:, :3]) ** 2).sum(1)
    return 1 - iou + rho2 / d2.clamp(min=1e-8)


def pairwise_iou(a, b, bev_only=False, chunk=200000):
    """Dense (Na,Nb) rotated IoU, only computing pairs whose circumcircles overlap."""
    out = a.new_zeros((a.shape[0], b.shape[0]))
    if a.shape[0] == 0 or b.shape[0] == 0:
        return out
    ra = 0.5 * torch.hypot(a[:, 3], a[:, 4])
    rb = 0.5 * torch.hypot(b[:, 3], b[:, 4])
    d = torch.cdist(a[:, :2], b[:, :2])
    ii, jj = torch.nonzero(d < ra[:, None] + rb[None, :], as_tuple=True)
    for s in range(0, ii.numel(), chunk):
        i, j = ii[s:s + chunk], jj[s:s + chunk]
        out[i, j] = paired_iou3d(a[i], b[j], bev_only=bev_only)
    return out


def nearest_bev_aabb(boxes):
    """OpenPCDet 'nearest BEV' box: rotate to nearest axis -> (x1,y1,x2,y2)."""
    rot = limit_period(boxes[:, 6], 0.5, math.pi).abs()
    swap = rot >= math.pi / 4          # OpenPCDet: keep (l, w) only if rot < pi/4
    l = torch.where(swap, boxes[:, 4], boxes[:, 3])
    w = torch.where(swap, boxes[:, 3], boxes[:, 4])
    return torch.stack([boxes[:, 0] - l / 2, boxes[:, 1] - w / 2, boxes[:, 0] + l / 2, boxes[:, 1] + w / 2], 1)


def aabb_iou(a, b):
    """a (N,4), b (M,4) -> (N,M)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter).clamp(min=1e-8)


def rotated_nms(boxes, scores, iou_thr, pre_max=4096, post_max=500):
    """Greedy rotated BEV NMS with OpenPCDet nms_gpu semantics (suppress if IoU > thr). Uses exact
    polygon IoU; OpenPCDet's kernel adds a 1 cm corner-inclusion margin. tests/gpu_crosscheck.py measures the effect."""
    order = scores.argsort(descending=True)[:pre_max]
    boxes = boxes[order]
    iou = pairwise_iou(boxes, boxes, bev_only=True).cpu()
    n = boxes.shape[0]
    suppressed = torch.zeros(n, dtype=torch.bool)
    keep = []
    over = (iou > iou_thr)
    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= post_max:
            break
        suppressed |= over[i]
    return order[torch.as_tensor(keep, dtype=torch.long, device=order.device)]


def points_in_boxes(points, boxes):
    """points (N,>=3) numpy-like torch, boxes (M,7) -> (M,N) bool."""
    rel = points[None, :, :3] - boxes[:, None, :3]
    c, s = torch.cos(-boxes[:, 6])[:, None], torch.sin(-boxes[:, 6])[:, None]
    lx = rel[..., 0] * c - rel[..., 1] * s
    ly = rel[..., 0] * s + rel[..., 1] * c
    return (lx.abs() <= boxes[:, None, 3] / 2) & (ly.abs() <= boxes[:, None, 4] / 2) & \
           (rel[..., 2].abs() <= boxes[:, None, 5] / 2)
