"""PointPillars / ACD-PointPillars in pure PyTorch.

- PFN: max-pool (baseline) or Attention-PFN (paper Eqs. 2-8)
- Backbone: OpenPCDet BaseBEVBackbone with optional Coordinate Attention after
  each downsampling block (paper Eqs. 9-17, r=16)
- Head: anchor-based single-class head (cls / 7-dof residual box / direction)
- Loss: focal + SmoothL1 (+ alpha * 3D-DIoU) + direction CE (paper Eqs. 18-26)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_ops import aabb_iou, diou3d_loss, limit_period, nearest_bev_aabb, rotated_nms


# ---------------------------------------------------------------- PFN
class PillarFeatureNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        C = cfg.pfn_channels
        self.linear = nn.Linear(10, C, bias=False)
        self.norm = nn.BatchNorm1d(C, eps=1e-3, momentum=0.01)
        self.attn = cfg.pfn == "attn"
        if self.attn:   # forked RNG: shared layers get identical init in baseline and ACD for the same seed
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg.seed + 1001)
                self.score = nn.Linear(C, 1)
        r = cfg.pc_range
        self.vx = self.vy = cfg.pillar_xy
        self.vz = r[5] - r[2]
        self.x0 = self.vx / 2 + r[0]
        self.y0 = self.vy / 2 + r[1]
        self.z0 = self.vz / 2 + r[2]

    def forward(self, voxels, num, coords):
        # voxels (M,N,4), num (M,), coords (M,3)=(b,iy,ix)
        M, N, _ = voxels.shape
        mask = torch.arange(N, device=voxels.device)[None, :] < num[:, None]          # (M,N)
        xyz = voxels[..., :3]
        mean = (xyz * mask[..., None]).sum(1, keepdim=True) / num.clamp(min=1).view(-1, 1, 1).float()
        f_cluster = xyz - mean
        f_center = torch.stack([
            xyz[..., 0] - (coords[:, 2:3].float() * self.vx + self.x0),
            xyz[..., 1] - (coords[:, 1:2].float() * self.vy + self.y0),
            xyz[..., 2] - self.z0], -1)
        feat = torch.cat([voxels, f_cluster, f_center], -1) * mask[..., None]
        h = self.linear(feat)
        # BatchNorm1d over (M, C, N) exactly like OpenPCDet PFNLayer (better fp32 accuracy than (M*N, C))
        h = F.relu(self.norm(h.float().permute(0, 2, 1)).permute(0, 2, 1).to(h.dtype))
        if not self.attn:
            return h.max(1).values
        s = self.score(h).squeeze(-1).float()                                       # (M,N)
        s = s.masked_fill(~mask, torch.finfo(s.dtype).min)
        a = torch.softmax(s, 1).to(h.dtype)
        return (a[..., None] * h).sum(1)


def scatter(feat, coords, batch_size, nx, ny):
    C = feat.shape[1]
    canvas = feat.new_zeros(batch_size, C, ny * nx)
    idx = coords[:, 1].long() * nx + coords[:, 2].long()
    for b in range(batch_size):
        m = coords[:, 0] == b
        canvas[b][:, idx[m]] = feat[m].t()
    return canvas.view(batch_size, C, ny, nx)


# ---------------------------------------------------------------- Coordinate attention
class HSwish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3) / 6


class CoordAttention(nn.Module):
    """Hou et al., CVPR 2021."""

    def __init__(self, c, r=16):
        super().__init__()
        mid = max(8, c // r)
        self.conv1 = nn.Conv2d(c, mid, 1, bias=False)
        self.bn = nn.BatchNorm2d(mid)
        self.act = HSwish()
        self.conv_h = nn.Conv2d(mid, c, 1)
        self.conv_w = nn.Conv2d(mid, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        xh = x.mean(3, keepdim=True)                    # (n,c,h,1)  pool along W
        xw = x.mean(2, keepdim=True).transpose(2, 3)    # (n,c,w,1)  pool along H
        y = self.act(self.bn(self.conv1(torch.cat([xh, xw], 2))))
        yh, yw = torch.split(y, [h, w], 2)
        ah = torch.sigmoid(self.conv_h(yh))
        aw = torch.sigmoid(self.conv_w(yw.transpose(2, 3)))
        return x * ah * aw


class BEVBackbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cin = cfg.pfn_channels
        self.blocks, self.deblocks, self.cas = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, (n, s, c) in enumerate(zip(cfg.layer_nums, cfg.layer_strides, cfg.num_filters)):
            layers = [nn.ZeroPad2d(1), nn.Conv2d(cin, c, 3, s, 0, bias=False),
                      nn.BatchNorm2d(c, eps=1e-3, momentum=0.01), nn.ReLU()]
            for _ in range(n):
                layers += [nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, eps=1e-3, momentum=0.01), nn.ReLU()]
            self.blocks.append(nn.Sequential(*layers))
            if cfg.coord_attention:   # forked RNG (see PillarFeatureNet)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(cfg.seed + 2001 + i)
                    self.cas.append(CoordAttention(c, cfg.ca_reduction))
            else:
                self.cas.append(nn.Identity())
            u = cfg.upsample_strides[i]
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(c, cfg.upsample_filters[i], u, u, bias=False),
                nn.BatchNorm2d(cfg.upsample_filters[i], eps=1e-3, momentum=0.01), nn.ReLU()))
            cin = c
        self.out_channels = sum(cfg.upsample_filters)

    def forward(self, x):
        ups = []
        for blk, ca, de in zip(self.blocks, self.cas, self.deblocks):
            x = ca(blk(x))
            ups.append(de(x))
        return torch.cat(ups, 1)


# ---------------------------------------------------------------- box coder
def encode(gt, an):
    da = torch.sqrt(an[:, 3] ** 2 + an[:, 4] ** 2)
    return torch.stack([(gt[:, 0] - an[:, 0]) / da, (gt[:, 1] - an[:, 1]) / da, (gt[:, 2] - an[:, 2]) / an[:, 5],
                        torch.log(gt[:, 3] / an[:, 3]), torch.log(gt[:, 4] / an[:, 4]), torch.log(gt[:, 5] / an[:, 5]),
                        gt[:, 6] - an[:, 6]], 1)


def decode(d, an):
    da = torch.sqrt(an[:, 3] ** 2 + an[:, 4] ** 2)
    return torch.stack([d[:, 0] * da + an[:, 0], d[:, 1] * da + an[:, 1], d[:, 2] * an[:, 5] + an[:, 2],
                        torch.exp(d[:, 3]) * an[:, 3], torch.exp(d[:, 4]) * an[:, 4],
                        torch.exp(d[:, 5]) * an[:, 5], d[:, 6] + an[:, 6]], 1)


def focal_loss(logits, target, alpha, gamma):
    p = torch.sigmoid(logits)
    pt = target * (1 - p) + (1 - target) * p
    w = (target * alpha + (1 - target) * (1 - alpha)) * pt.pow(gamma)
    return w * F.binary_cross_entropy_with_logits(logits, target, reduction="none")


# ---------------------------------------------------------------- full detector
class Detector(nn.Module):
    def __init__(self, cfg, anchor_z):
        super().__init__()
        self.cfg = cfg
        self.nx, self.ny = cfg.grid_size
        self.pfn = PillarFeatureNet(cfg)
        self.backbone = BEVBackbone(cfg)
        self.A = len(cfg.anchor_rotations)
        C = self.backbone.out_channels
        self.cls = nn.Conv2d(C, self.A, 1)
        self.box = nn.Conv2d(C, self.A * 7, 1)
        self.dir = nn.Conv2d(C, self.A * 2, 1)
        nn.init.constant_(self.cls.bias, -math.log((1 - 0.01) / 0.01))
        nn.init.normal_(self.box.weight, std=0.001)
        nn.init.zeros_(self.box.bias)
        stride = cfg.layer_strides[0] // cfg.upsample_strides[0]
        self.fx, self.fy = self.nx // stride, self.ny // stride
        r = cfg.pc_range
        if cfg.anchor_align_center:     # OpenPCDet AnchorGenerator, align_center=True
            sx, sy = (r[3] - r[0]) / self.fx, (r[4] - r[1]) / self.fy
            xs = r[0] + sx / 2 + torch.arange(self.fx) * sx
            ys = r[1] + sy / 2 + torch.arange(self.fy) * sy
        else:                           # align_center=False (OpenPCDet PointPillars default): grid spans the range edges
            sx, sy = (r[3] - r[0]) / (self.fx - 1), (r[4] - r[1]) / (self.fy - 1)
            xs = r[0] + torch.arange(self.fx) * sx
            ys = r[1] + torch.arange(self.fy) * sy
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")               # (fy,fx)
        rots = torch.tensor(cfg.anchor_rotations)
        l, w, h = cfg.anchor_size
        an = torch.zeros(self.fy, self.fx, self.A, 7)
        an[..., 0] = xx[..., None]
        an[..., 1] = yy[..., None]
        an[..., 2] = anchor_z
        an[..., 3], an[..., 4], an[..., 5] = l, w, h
        an[..., 6] = rots
        self.register_buffer("anchors", an.view(-1, 7), persistent=False)
        self.register_buffer("anchor_aabb", nearest_bev_aabb(an.view(-1, 7)), persistent=False)

    def forward(self, batch):
        f = self.pfn(batch["voxels"], batch["num"], batch["coords"])
        x = scatter(f, batch["coords"], batch["batch_size"], self.nx, self.ny)
        x = self.backbone(x)
        B = x.shape[0]
        cls = self.cls(x).permute(0, 2, 3, 1).reshape(B, -1)
        box = self.box(x).permute(0, 2, 3, 1).reshape(B, -1, 7)
        dr = self.dir(x).permute(0, 2, 3, 1).reshape(B, -1, 2)
        return cls, box, dr

    # ---------------- targets
    @torch.no_grad()
    def assign(self, gt):
        """Exact port of OpenPCDet AxisAlignedTargetAssigner.assign_targets_single (MATCH_HEIGHT=False,
        POS_FRACTION=-1): nearest-BEV IoU, all tied best anchors of each GT forced positive, regression
        target = each positive anchor's own argmax GT. Returns labels (1/0), ignore mask, matched GT idx."""
        cfg = self.cfg
        n, dev = self.anchors.shape[0], gt.device
        if gt.shape[0] == 0:
            return torch.zeros(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev), \
                torch.full((n,), -1, dtype=torch.long, device=dev)
        iou = aabb_iou(self.anchor_aabb, nearest_bev_aabb(gt))                 # (n, G)
        a2g_arg = iou.argmax(1)
        a2g_max = iou[torch.arange(n, device=dev), a2g_arg]
        g2a_arg = iou.argmax(0)
        g2a_max = iou[g2a_arg, torch.arange(gt.shape[0], device=dev)]
        g2a_max = torch.where(g2a_max == 0, torch.full_like(g2a_max, -1), g2a_max)
        forced = (iou == g2a_max[None]).nonzero()[:, 0]
        lab = torch.full((n,), -1, dtype=torch.long, device=dev)
        lab[forced] = 1
        lab[a2g_max >= cfg.pos_iou] = 1
        lab[a2g_max < cfg.neg_iou] = 0
        lab[forced] = 1
        pos = lab > 0
        matched = torch.where(pos, a2g_arg, torch.full_like(a2g_arg, -1))
        return pos.float(), lab < 0, matched

    def loss(self, out, gts):
        cfg = self.cfg
        cls, box, dr = out
        B = cls.shape[0]
        tot = {"cls": 0.0, "reg": 0.0, "dir": 0.0, "diou": 0.0}
        for b in range(B):
            gt = gts[b].to(cls.device).float()
            labels, ign, matched = self.assign(gt)
            pos = labels > 0
            npos = pos.sum().clamp(min=1).float()
            w = (~ign).float()
            lc = (focal_loss(cls[b].float(), labels, cfg.focal_alpha, cfg.focal_gamma) * w).sum() / npos
            tot["cls"] = tot["cls"] + lc
            if pos.any():
                an = self.anchors[pos]
                g = gt[matched[pos]]
                tgt = encode(g, an)
                pr = box[b][pos].float()
                # sin-difference trick for heading (OpenPCDet)
                p7 = torch.sin(pr[:, 6:7]) * torch.cos(tgt[:, 6:7])
                t7 = torch.cos(pr[:, 6:7]) * torch.sin(tgt[:, 6:7])
                pe = torch.cat([pr[:, :6], p7], 1)
                te = torch.cat([tgt[:, :6], t7], 1)
                diff = (pe - te).abs()
                beta = cfg.smooth_l1_beta
                sl1 = torch.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta).sum() / npos
                tot["reg"] = tot["reg"] + sl1
                if cfg.diou_loss:
                    dec = decode(pr, an)
                    tot["diou"] = tot["diou"] + diou3d_loss(dec, g).sum() / npos
                rot = limit_period(g[:, 6] - cfg.dir_offset, 0, 2 * math.pi)
                dir_t = torch.floor(rot / math.pi).long().clamp(0, 1)
                tot["dir"] = tot["dir"] + F.cross_entropy(dr[b][pos].float(), dir_t, reduction="sum") / npos
        tot = {k: v / B for k, v in tot.items()}
        loc = tot["reg"] + cfg.diou_alpha * tot["diou"]
        total = cfg.w_cls * tot["cls"] + cfg.w_loc * loc + cfg.w_dir * tot["dir"]
        return total, {k: float(v) for k, v in tot.items()}

    # ---------------- inference
    @torch.no_grad()
    def decode_all(self, out):
        """Scores (B,N) and decoded boxes (B,N,7) for every anchor, direction-corrected."""
        cfg = self.cfg
        cls, box, dr = out
        s = torch.sigmoid(cls.float())
        anchors = self.anchors[None].expand(box.shape[0], -1, -1)
        bx = decode(box.float().reshape(-1, 7), anchors.reshape(-1, 7)).view(box.shape[0], -1, 7)
        dl = dr.float().argmax(-1).float()
        rot = limit_period(bx[..., 6] - cfg.dir_offset, 0, math.pi)
        bx[..., 6] = rot + cfg.dir_offset + math.pi * dl
        return s, bx

    @torch.no_grad()
    def postprocess(self, scores, boxes):
        cfg = self.cfg
        m = scores >= cfg.score_thresh                 # OpenPCDet class_agnostic_nms uses >=
        if m.sum() == 0:
            return torch.zeros(0, 7, device=boxes.device), torch.zeros(0, device=boxes.device)
        sc, bx = scores[m], boxes[m]
        keep = rotated_nms(bx, sc, cfg.nms_iou, cfg.nms_pre_max, cfg.nms_post_max)
        return bx[keep], sc[keep]

    @torch.no_grad()
    def predict(self, out):
        s, bx = self.decode_all(out)
        return [self.postprocess(s[b], bx[b]) for b in range(s.shape[0])]
