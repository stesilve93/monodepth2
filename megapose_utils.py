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


def grad_match_loss(pred, gt, valid, n_scales=4):
    """Multi-scale gradient matching (Ranftl et al., MiDaS): L1 between neighbouring-pixel differences of
    (pred - gt), on pairs of valid pixels, at strides 1, 2, 4, 8. Rewards the right slopes and edges of the target
    surface; a flat prediction gets the largest error."""
    v = valid.float()
    r = (pred - gt) * v
    per_scale = []
    for k in range(n_scales):
        st = 2 ** k
        rk, vk = r[..., ::st, ::st], v[..., ::st, ::st]
        mx, my = vk[..., :, 1:] * vk[..., :, :-1], vk[..., 1:, :] * vk[..., :-1, :]
        g = ((rk[..., :, 1:] - rk[..., :, :-1]).abs() * mx).flatten(1).sum(1) + \
            ((rk[..., 1:, :] - rk[..., :-1, :]).abs() * my).flatten(1).sum(1)
        n = mx.flatten(1).sum(1) + my.flatten(1).sum(1)
        has = n > 0
        per_scale.append((g / n.clamp(min=1) * has).sum() / has.sum().clamp(min=1))
    return sum(per_scale) / n_scales


def l1_valid(pred, gt, valid):
    """Mean |pred - gt| over valid pixels, per image, averaged over images that have valid pixels."""
    v = valid.float()
    n = v.flatten(1).sum(1)
    has = n > 0
    per_img = ((pred - gt).abs() * v).flatten(1).sum(1) / n.clamp(min=1)
    return (per_img * has).sum() / has.sum().clamp(min=1)


def seg_loss(logits, target, eps=1.0):
    """BCE + soft Dice; Dice keeps tiny targets (2% of a full frame) from being ignored."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return bce + dice.mean()


def up(x, size):
    return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def segdepth_losses(model, out, batch, w_depth=1.0, w_grad=1.0, w_seg=1.0):
    """Normalised depth (0 = nearest, 1 = farthest point of the target) + mask losses.
    depth: L1 on each decoder scale (monodepth2-style, upsampled to the input resolution).
    grad:  multi-scale gradient matching on the full-resolution output.
    seg:   BCE + Dice on each scale.
    Depth terms are skipped when the network has no depth head (segmentation-only model)."""
    gt, valid = batch["depth_norm"], batch["valid"]
    size = batch["mask"].shape[-2:]
    scales = sorted({k[1] for k in out if isinstance(k, tuple) and k[0] in ("disp", "seg")})
    logs, total = {}, 0.0
    has_depth = ("disp", 0) in out
    if w_depth > 0 and has_depth:
        l = sum(l1_valid(up(out[("disp", s)].float(), size), gt, valid) for s in scales) / len(scales)
        logs["depth"], total = l.item(), total + w_depth * l
    if w_grad > 0 and has_depth:
        l = grad_match_loss(out[("disp", 0)].float(), gt, valid)
        logs["grad"], total = l.item(), total + w_grad * l
    if w_seg > 0 and ("seg", 0) in out:
        l = sum(seg_loss(up(out[("seg", s)].float(), size), batch["mask"]) for s in scales) / len(scales)
        logs["seg"], total = l.item(), total + w_seg * l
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
def _norm_errors(pred, gt):
    err = (pred - gt).abs()
    return dict(mae=err.mean().item(), rmse=torch.sqrt((err ** 2).mean()).item(),
                within_005=(err < 0.05).float().mean().item(), within_01=(err < 0.1).float().mean().item())


@torch.no_grad()
def segdepth_metrics(model, out, batch, min_px=10):
    """Per-image metrics on GT target pixels with depth; depth is normalised to [0, 1] over the target.

    mae, rmse          error of the normalised depth (0-1 units)
    mae_m              mae converted to metres with the target's GT depth range (far - near)
    within_005/_01     share of target pixels with |error| < 0.05 / 0.1
    flat_*             same errors for a FLAT prediction (constant = GT median): the baseline to beat
    std_ratio          std(pred) / std(GT) over the target: ~0 = flat, 1 = right amount of relief
    corr               correlation of pred and GT over the target: does the shape go the right way?
    iou                predicted vs GT mask
    """
    seg_prob = torch.sigmoid(out[("seg", 0)].float()) if ("seg", 0) in out else None
    if ("disp", 0) not in out:  # segmentation-only model: mask metrics on every image with a visible target
        rows = []
        for b in range(seg_prob.shape[0]):
            gm = batch["mask"][b, 0] > 0.5
            if gm.sum() >= min_px:
                rows.append(_mask_metrics(seg_prob[b, 0] > 0.5, gm))
        return rows
    pred = out[("disp", 0)].float()
    rows = []
    for b in range(pred.shape[0]):
        v = batch["valid"][b, 0]
        if v.sum() < min_px:
            continue
        p, g = pred[b, 0][v], batch["depth_norm"][b, 0][v]
        r = _norm_errors(p, g)
        r["mae_m"] = r["mae"] * batch["depth_range"][b].item()
        r.update({f"flat_{k}": val for k, val in _norm_errors(torch.full_like(g, g.median().item()), g).items()})
        if g.std() > 1e-6:
            r["std_ratio"] = (p.std() / g.std()).item()
            if p.std() > 1e-9:
                r["corr"] = torch.corrcoef(torch.stack([p, g]))[0, 1].item()
        if seg_prob is not None:
            r.update(_mask_metrics(seg_prob[b, 0] > 0.5, batch["mask"][b, 0] > 0.5))
        rows.append(r)
    return rows


def _mask_metrics(pm, gm):
    """iou, dice, precision (share of predicted target pixels that are target), recall (share of target found)."""
    tp, fp, fn = (pm & gm).sum().item(), (pm & ~gm).sum().item(), (~pm & gm).sum().item()
    return dict(iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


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


# ---------------------------------------------------------------------------------------------------------------------
# TensorBoard images
# ---------------------------------------------------------------------------------------------------------------------
def fixed_samples(dataset, n=8):
    """A fixed batch of `n` frames spread evenly over the dataset (i.e. over its targets), so the same examples
    can be compared across epochs. Use on the (non-augmented) validation dataset."""
    from torch.utils.data import default_collate
    idx = np.linspace(0, len(dataset) - 1, min(n, len(dataset))).round().astype(int)
    return default_collate([dataset[int(i)] for i in idx])


def _gray3(x):
    """(B,1,H,W) in [0,1] -> (B,3,H,W)"""
    return x.expand(-1, 3, -1, -1)


def _draw_boxes(images, boxes_list, colors, width=2):
    """images (B,3,H,W) float [0,1]; boxes_list: list of (B,4) arrays in image pixels -> uint8-drawn float images."""
    from torchvision.utils import draw_bounding_boxes
    out = []
    for b in range(images.shape[0]):
        img = (images[b].clamp(0, 1) * 255).to(torch.uint8).cpu()
        bx = torch.as_tensor(np.stack([bl[b] for bl in boxes_list]), dtype=torch.float32)
        h, w = img.shape[-2:]
        bx[:, 0::2], bx[:, 1::2] = bx[:, 0::2].clamp(0, w - 1), bx[:, 1::2].clamp(0, h - 1)
        out.append(draw_bounding_boxes(img, bx, colors=colors, width=width).float() / 255)
    return torch.stack(out)


def square_boxes(boxes, margin=1.2, min_side=48):
    """Square crop (as x0,y0,x1,y1) that stage 2 takes around each box."""
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    side = np.maximum(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) * margin, min_side)
    return np.stack([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1)


@torch.no_grad()
def cropnet_panels(out, batch, margin=1.2, n=8):
    """Per sample: [image + boxes | GT mask | predicted mask]. Boxes: green = GT, red = predicted,
    yellow = square crop stage 2 would take around the predicted box."""
    n = min(n, batch["image"].shape[0])
    img = batch["image"][:n].float().cpu()
    S = img.shape[-1]
    k = S / FULL_SIZE
    pred, _ = predict_boxes({key: v[:n] for key, v in out.items()})
    gt = batch["box_px"][:n].cpu().numpy()
    boxed = _draw_boxes(img, [gt * k, pred * k, square_boxes(pred, margin) * k], ["lime", "red", "yellow"])
    gt_mask = _gray3(batch["mask"][:n].float().cpu())
    pr_mask = _gray3(torch.sigmoid(out[("seg", 0)][:n].float()).cpu())
    return torch.cat([boxed, gt_mask, pr_mask], 3)


# magma colormap as an RGB lookup table (256, 3) in [0, 1] (from OpenCV, which returns BGR)
_MAGMA = torch.from_numpy(cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_MAGMA)[:, 0, ::-1]
                          .copy()).float() / 255.0


def _magma(d, valid, lo=0.15):
    """(B,1,H,W) normalised depth in [0,1] -> (B,3,H,W) magma colours. The colormap is used from `lo` up (magma
    starts at black), so the nearest parts stay distinguishable from the black background where valid = 0."""
    idx = ((lo + (1 - lo) * d.clamp(0, 1)) * 255).round().long()[:, 0]      # (B,H,W)
    return _MAGMA[idx].permute(0, 3, 1, 2) * valid


@torch.no_grad()
def segdepth_panels(model, out, batch, n=8):
    """Per sample: [image | GT depth | predicted depth | |error| | predicted mask (if any)].
    Depth is normalised and shown with the magma colormap: dark purple = nearest ... light yellow = farthest point
    of the target; black = background (no GT). The prediction is shown inside the GT target region only.
    Error (grayscale): |pred - gt|, white = 0.2 or more."""
    n = min(n, batch["image"].shape[0])
    img = batch["image"][:n].float().cpu()
    if ("disp", 0) not in out:
        # segmentation-only model: [image | GT mask | predicted mask probability | errors]
        # errors: green = correct target, red = false positive, blue = missed target (false negative)
        gm = batch["mask"][:n].float().cpu()
        prob = torch.sigmoid(out[("seg", 0)][:n].float()).cpu()
        pm = (prob > 0.5).float()
        err = torch.cat([pm * (1 - gm), pm * gm * 0.6, (1 - pm) * gm], 1)
        return torch.cat([img, _gray3(gm), _gray3(prob), err], 3)
    gt, valid = batch["depth_norm"][:n].float().cpu(), batch["valid"][:n].float().cpu()
    pred = out[("disp", 0)][:n].float().cpu()
    err = ((pred - gt).abs() / 0.2).clamp(0, 1) * valid
    panels = [img, _magma(gt, valid), _magma(pred, valid), _gray3(err)]
    if ("seg", 0) in out:
        panels.append(_gray3(torch.sigmoid(out[("seg", 0)][:n].float()).cpu()))
    return torch.cat(panels, 3)


def stack_rows(panels):
    """(B,3,H,W) per-sample panel rows -> one (3, B*H, W) image (one row per sample, readable in TensorBoard)."""
    return torch.cat(list(panels), 1)
