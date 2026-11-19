"""Losses, metrics and helpers shared by the Megapose training scripts."""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets.megapose_dataset import FULL_SIZE


# ---------------------------------------------------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------------------------------------------------
def silog_loss(pred, gt, valid, lam=0.85, eps=1e-6):
    """Scale-invariant log loss (Eigen et al.), per image over `valid` pixels, averaged over images with pixels."""
    v = valid.float()
    d = (torch.log(pred.clamp(min=eps)) - torch.log(gt.clamp(min=eps))) * v
    n = v.flatten(1).sum(1)
    has = n > 0
    n = n.clamp(min=1)
    mean = d.flatten(1).sum(1) / n
    mean_sq = (d ** 2).flatten(1).sum(1) / n
    loss = torch.sqrt((mean_sq - lam * mean ** 2).clamp(min=eps))
    return (loss * has).sum() / has.sum().clamp(min=1)


def seg_loss(logits, target, eps=1.0):
    """BCE + soft Dice; Dice keeps tiny targets (2% of a full frame) from being ignored."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return bce + dice.mean()


def up(x, size):
    return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def segdepth_losses(model, out, batch, w_depth=1.0, w_seg=1.0, w_dist=0.5):
    """Multi-scale (monodepth2-style: each scale upsampled to the input resolution) depth + mask losses."""
    size = batch["rel_depth"].shape[-2:]
    scales = sorted(k[1] for k in out if isinstance(k, tuple) and k[0] == "disp")
    logs, total = {}, 0.0
    if w_depth > 0:
        l = sum(silog_loss(model.rel_depth(up(out[("disp", s)].float(), size)), batch["rel_depth"], batch["valid"])
                for s in scales) / len(scales)
        logs["depth"], total = l.item(), total + w_depth * l
    if w_seg > 0 and ("seg", 0) in out:
        l = sum(seg_loss(up(out[("seg", s)].float(), size), batch["mask"]) for s in scales) / len(scales)
        logs["seg"], total = l.item(), total + w_seg * l
    if w_dist > 0 and "log_dist" in out:
        l = F.smooth_l1_loss(out["log_dist"].float(), batch["log_ref"], beta=0.1)
        logs["dist"], total = l.item(), total + w_dist * l
    logs["total"] = float(total)
    return total, logs


def cropnet_losses(out, batch, w_seg=1.0, w_box=1.0):
    size = batch["mask"].shape[-2:]
    scales = sorted(k[1] for k in out if isinstance(k, tuple) and k[0] == "seg")
    l_seg = sum(seg_loss(up(out[("seg", s)].float(), size), batch["mask"]) for s in scales) / len(scales)
    l_box = F.smooth_l1_loss(out["box"].float(), batch["box"], beta=0.05)
    total = w_seg * l_seg + w_box * l_box
    return total, {"seg": l_seg.item(), "box": l_box.item(), "total": total.item()}


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2 metrics (target pixels only)
# ---------------------------------------------------------------------------------------------------------------------
def _depth_errors(pred, gt):
    ratio = torch.maximum(pred / gt, gt / pred)
    return dict(abs_rel=(torch.abs(pred - gt) / gt).mean().item(),
                rmse=torch.sqrt(((pred - gt) ** 2).mean()).item(),
                d1=(ratio < 1.25).float().mean().item(),
                d1_05=(ratio < 1.05).float().mean().item())


@torch.no_grad()
def segdepth_metrics(model, out, batch, use_pred_mask=True, min_px=10):
    """Per-image metrics on GT target pixels with depth.

    shape_*  relative depth after per-image median scaling (shape quality, scale-free).  rmse in metres.
    abs_*    absolute depth = pred_rel / median(pred_rel over predicted mask) * exp(pred log_dist).  rmse in metres.
    dist_rel |pred_dist - ref| / ref;  iou: predicted vs GT mask.
    """
    pred_rel = model.rel_depth(out[("disp", 0)].float())
    seg_prob = torch.sigmoid(out[("seg", 0)].float()) if ("seg", 0) in out else None
    rows = []
    for b in range(pred_rel.shape[0]):
        v = batch["valid"][b, 0]
        if v.sum() < min_px:
            continue
        ref = math.exp(batch["log_ref"][b].item())
        pr, gt = pred_rel[b, 0][v], batch["rel_depth"][b, 0][v]
        r = {}
        s = gt.median() / pr.median()
        e = _depth_errors(pr * s, gt)
        r.update({f"shape_{k}": val for k, val in e.items()})
        r["shape_rmse"] *= ref
        if seg_prob is not None:
            pm, gm = seg_prob[b, 0] > 0.5, batch["mask"][b, 0] > 0.5
            r["iou"] = ((pm & gm).sum() / (pm | gm).sum().clamp(min=1)).item()
        if "log_dist" in out:
            dist = math.exp(out["log_dist"][b].float().item())
            r["dist_rel"] = abs(dist - ref) / ref
            norm_region = (seg_prob[b, 0] > 0.5) if (use_pred_mask and seg_prob is not None) else v
            if norm_region.sum() < min_px:
                norm_region = v
            pred_abs = pr / pred_rel[b, 0][norm_region].median() * dist
            e = _depth_errors(pred_abs, gt * ref)
            r.update({f"abs_{k}": val for k, val in e.items()})
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1 helpers / metrics
# ---------------------------------------------------------------------------------------------------------------------
def decode_box_param(box):
    """(cx, cy, log w, log h) normalised -> (x0, y0, x1, y1) full-frame pixels. box: (..., 4) tensor."""
    cx, cy = box[..., 0] * FULL_SIZE, box[..., 1] * FULL_SIZE
    w, h = torch.exp(box[..., 2]) * FULL_SIZE, torch.exp(box[..., 3]) * FULL_SIZE
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def box_from_mask(prob, thr=0.5, min_rel_area=0.05):
    """Box (x0,y0,x1,y1) in full-frame pixels from a coarse mask probability map (H,W numpy), or None.
    Union of all connected components with area >= min_rel_area * largest, so separated parts (solar panels
    seen through gaps) stay inside the box."""
    m = (prob > thr).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = stats[1:][areas >= min_rel_area * areas.max()]
    x0, y0 = keep[:, cv2.CC_STAT_LEFT].min(), keep[:, cv2.CC_STAT_TOP].min()
    x1 = (keep[:, cv2.CC_STAT_LEFT] + keep[:, cv2.CC_STAT_WIDTH]).max()
    y1 = (keep[:, cv2.CC_STAT_TOP] + keep[:, cv2.CC_STAT_HEIGHT]).max()
    k = FULL_SIZE / prob.shape[-1]
    return np.array([x0, y0, x1, y1], np.float32) * k


@torch.no_grad()
def predict_boxes(out):
    """Boxes from CropNet outputs: from the mask when it has pixels, otherwise from the regression head.
    Returns (B,4) numpy boxes and a (B,) bool array telling whether the mask was used."""
    prob = torch.sigmoid(out[("seg", 0)].float())[:, 0].cpu().numpy()
    reg = decode_box_param(out["box"].float()).cpu().numpy()
    boxes, from_mask = [], []
    for b in range(prob.shape[0]):
        bm = box_from_mask(prob[b])
        boxes.append(bm if bm is not None else reg[b])
        from_mask.append(bm is not None)
    return np.stack(boxes), np.array(from_mask)


def box_iou(a, b):
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-6)


def crop_coverage(pred, gt, margin=1.2, min_side=48):
    """Fraction of the GT box inside the square crop the pipeline would take around the predicted box."""
    cx, cy = (pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2
    side = np.maximum(np.maximum(pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1]) * margin, min_side)
    sq = np.stack([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1)
    ix = np.clip(np.minimum(sq[:, 2], gt[:, 2]) - np.maximum(sq[:, 0], gt[:, 0]), 0, None)
    iy = np.clip(np.minimum(sq[:, 3], gt[:, 3]) - np.maximum(sq[:, 1], gt[:, 1]), 0, None)
    return ix * iy / np.maximum((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]), 1e-6)


def mean_rows(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}
