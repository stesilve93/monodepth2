"""Stage 1: train the monodepth2-based crop network (coarse target mask + box) on full Megapose frames.

    python train_megapose_crop.py --name crop --input_size 320

Export predicted boxes for a split (input of train_megapose_segdepth.py --crop_mode pred):
    python train_megapose_crop.py --export_boxes test --checkpoint models/megapose/crop/best.pth

Smoke test: add --frames_per_target 20 --val_frames_per_target 10 --epochs 1 --num_workers 2
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from datasets.megapose_dataset import (MegaposeFullDataset, load_index, load_splits, save_splits,
                                       splits_from_checkpoint)
from megapose_utils import (box_iou, crop_coverage, cropnet_losses, cropnet_panels, decode_box_param, fixed_samples,
                            mean_rows, predict_boxes, stack_rows)
from networks.megapose_nets import CropNet

DEFAULT_ROOT = "/home/mbussolino/Documents/Datasets/MegaposeDataset"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="crop")
    p.add_argument("--data_root", default=DEFAULT_ROOT)
    p.add_argument("--splits_dir", default="splits/megapose")
    p.add_argument("--log_dir", default="runs/megapose")
    p.add_argument("--save_dir", default="models/megapose")
    p.add_argument("--init", default="models/mono_1024x320", help="monodepth2 weights ('' = ImageNet only)")
    p.add_argument("--input_size", type=int, default=320)
    p.add_argument("--margin", type=float, default=1.2, help="crop margin used by stage 2 (for the coverage metric)")
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--frames_per_target", type=int, default=0)
    p.add_argument("--val_frames_per_target", type=int, default=100)
    p.add_argument("--num_layers", type=int, default=18)
    p.add_argument("--w_seg", type=float, default=1.0)
    p.add_argument("--w_box", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4, help="keep low on a shared workstation")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--export_boxes", default="", choices=["", "train", "val", "test"],
                   help="write predicted boxes for this split (all its frames) next to the checkpoint")
    return p.parse_args()


def index_for(a, split, frames):
    return load_index(os.path.join(a.splits_dir, "index.csv"), a.splits[split],
                      frames_per_target=frames or None, seed=a.seed)


def make_loader(a, df, train):
    ds = MegaposeFullDataset(a.data_root, df, out_size=a.input_size, augment=train, grayscale=a.grayscale)
    return DataLoader(ds, batch_size=a.batch_size, shuffle=train, num_workers=a.num_workers, pin_memory=True,
                      drop_last=train, persistent_workers=a.num_workers > 0)


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def run_eval(model, loader, a, device):
    """Returns (metrics dict, predicted boxes (N,4) in full-frame px, dataset indices)."""
    model.eval()
    losses, preds, gts, from_mask, reg_preds, idxs = [], [], [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=not a.no_amp and device.type == "cuda"):
            out = model(batch["image"])
        losses.append(cropnet_losses(out, batch, a.w_seg, a.w_box)[1])
        b, fm = predict_boxes(out)
        preds.append(b), from_mask.append(fm), gts.append(batch["box_px"].cpu().numpy())
        reg_preds.append(decode_box_param(out["box"].float()).cpu().numpy())
        idxs.append(batch["idx"].cpu().numpy() if torch.is_tensor(batch["idx"]) else np.asarray(batch["idx"]))
    preds, gts, reg_preds = np.concatenate(preds), np.concatenate(gts), np.concatenate(reg_preds)
    iou, iou_reg = box_iou(preds, gts), box_iou(reg_preds, gts)
    cov = crop_coverage(preds, gts, a.margin)
    res = {f"loss_{k}": v for k, v in mean_rows(losses).items()}
    res.update(iou=float(iou.mean()), iou_median=float(np.median(iou)), recall_iou50=float((iou > 0.5).mean()),
               recall_iou75=float((iou > 0.75).mean()), iou_regression_head=float(iou_reg.mean()),
               coverage=float(cov.mean()), coverage_ge_95=float((cov >= 0.95).mean()),
               from_mask=float(np.concatenate(from_mask).mean()), n_images=int(len(iou)))
    return res, preds, np.concatenate(idxs)


def save(model, a, path, epoch, metrics):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    args = {k: v for k, v in vars(a).items() if k != "splits"}
    torch.save({"model": model.state_dict(), "args": args, "splits": a.splits, "epoch": epoch,
                "metrics": metrics}, path)


def export_boxes(a, device):
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    for k in ("num_layers", "input_size", "grayscale"):
        setattr(a, k, ckpt["args"][k])
    model = CropNet(a.num_layers, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    a.splits = splits_from_checkpoint(ckpt, a.splits_dir)
    print(f"exporting boxes for the '{a.export_boxes}' targets of the checkpoint: {a.splits[a.export_boxes]}")
    df = index_for(a, a.export_boxes, a.frames_per_target)  # 0 = all frames of the split
    res, boxes, idxs = run_eval(model, make_loader(a, df, train=False), a, device)
    out = df.loc[idxs, ["target", "frame_id"]].reset_index(drop=True)
    out[["x0", "y0", "x1", "y1"]] = boxes
    path = os.path.join(os.path.dirname(a.checkpoint), f"boxes_{a.export_boxes}.csv")
    out.to_csv(path, index=False)
    with open(path.replace(".csv", "_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print("saved", path)


def main():
    a = parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.export_boxes:
        return export_boxes(a, device)

    a.splits = load_splits(a.splits_dir)
    model = CropNet(a.num_layers, pretrained=True)
    if a.init:
        model.init_from_monodepth2(a.init)
    model.to(device)

    train_loader = make_loader(a, index_for(a, "train", a.frames_per_target), train=True)
    val_loader = make_loader(a, index_for(a, "val", a.val_frames_per_target), train=False)
    tr_t, va_t = set(train_loader.dataset.df.target), set(val_loader.dataset.df.target)
    assert not tr_t & va_t, f"validation targets seen in training: {sorted(tr_t & va_t)}"
    print(f"train {len(train_loader.dataset)} frames of {len(tr_t)} targets, "
          f"val {len(val_loader.dataset)} frames of {len(va_t)} held-out targets: {sorted(va_t)}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = min(len(train_loader), a.max_steps_per_epoch or len(train_loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=not a.no_amp and device.type == "cuda")

    run_dir, save_dir = os.path.join(a.log_dir, a.name), os.path.join(a.save_dir, a.name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump({k: v for k, v in vars(a).items() if k != "splits"}, f, indent=2)
    save_splits(a.splits, save_dir)
    writer = SummaryWriter(run_dir)
    val_vis = fixed_samples(val_loader.dataset, 8)  # same validation frames every epoch, spread over the targets
    best, step = -1.0, 0

    for epoch in range(a.epochs):
        model.train()
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                out = model(batch["image"])
            loss, logs = cropnet_losses(out, batch, a.w_seg, a.w_box)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 20 == 0:
                for k, v in logs.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
            if step % 500 == 0:
                writer.add_image("train/boxes_gtmask_predmask", stack_rows(cropnet_panels(out, batch, a.margin, 4)), step)
            if i % 200 == 0:
                print(f"ep {epoch} it {i}/{steps_per_epoch} " + " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                      + f" ({(time.time() - t0) / (i + 1):.2f}s/it)", flush=True)

        res, _, _ = run_eval(model, val_loader, a, device)
        for k, v in res.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        # boxes: green = GT, red = predicted, yellow = square crop stage 2 takes; then GT mask | predicted mask
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            vb = to_device(val_vis, device)
            writer.add_image("val/boxes_gtmask_predmask",
                             stack_rows(cropnet_panels(model(vb["image"]), vb, a.margin)), epoch)
        print(f"== epoch {epoch} ({time.time() - t0:.0f}s) val: " +
              " ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)
        save(model, a, os.path.join(save_dir, "last.pth"), epoch, res)
        score = res["coverage_ge_95"] + res["iou"]  # what matters downstream: the crop must contain the target
        if score > best:
            best = score
            save(model, a, os.path.join(save_dir, "best.pth"), epoch, res)
            print(f"   new best (coverage>=95% {res['coverage_ge_95']:.3f}, IoU {res['iou']:.3f})")
    writer.close()


if __name__ == "__main__":
    main()
