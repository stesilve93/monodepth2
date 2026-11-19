"""Stage 2: train the monodepth2-based segmentation + depth (+ distance) network on Megapose.

The three variants to compare (same network, same split, same metrics on target pixels):

    # A) depth only, full frame
    python train_megapose_segdepth.py --name A_depth_full    --crop_mode full --input_size 640 --w_seg 0
    # B) segmentation + depth, full frame
    python train_megapose_segdepth.py --name B_segdepth_full --crop_mode full --input_size 640
    # C) crop -> segmentation + depth (trained on jittered GT crops)
    python train_megapose_segdepth.py --name C_segdepth_crop --crop_mode gt   --input_size 320

Evaluate a checkpoint (e.g. C on the test split, with the boxes predicted by the crop network):
    python train_megapose_segdepth.py --eval_only --checkpoint models/megapose/C_segdepth_crop/best.pth \
        --split test --crop_mode pred --pred_boxes models/megapose/crop/boxes_test.csv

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

from datasets.megapose_dataset import (MegaposeCropDataset, load_index, load_splits, save_splits,
                                       splits_from_checkpoint)
from megapose_utils import mean_rows, segdepth_losses, segdepth_metrics
from networks.megapose_nets import SegDepthNet

DEFAULT_ROOT = "/home/mbussolino/Documents/Datasets/MegaposeDataset"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="segdepth")
    p.add_argument("--data_root", default=DEFAULT_ROOT)
    p.add_argument("--splits_dir", default="splits/megapose")
    p.add_argument("--log_dir", default="runs/megapose")
    p.add_argument("--save_dir", default="models/megapose")
    p.add_argument("--init", default="models/mono_1024x320", help="monodepth2 weights ('' = ImageNet only)")
    # data
    p.add_argument("--crop_mode", choices=["gt", "full", "pred"], default="gt")
    p.add_argument("--pred_boxes", default="", help="CSV of boxes from train_megapose_crop.py (crop_mode pred)")
    p.add_argument("--input_size", type=int, default=320)
    p.add_argument("--margin", type=float, default=1.2)
    p.add_argument("--jitter_t", type=float, default=0.1)
    p.add_argument("--jitter_s", type=float, default=0.15)
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--frames_per_target", type=int, default=0, help="subsample train frames per target (0 = all)")
    p.add_argument("--val_frames_per_target", type=int, default=100)
    # model / loss
    p.add_argument("--num_layers", type=int, default=18)
    p.add_argument("--min_rel", type=float, default=0.1)
    p.add_argument("--max_rel", type=float, default=10.0)
    p.add_argument("--w_depth", type=float, default=1.0)
    p.add_argument("--w_seg", type=float, default=1.0, help="0 = no segmentation head (depth only)")
    p.add_argument("--w_dist", type=float, default=0.5, help="0 = no distance head")
    # optimisation
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4, help="keep low on a shared workstation")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    # evaluation only
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    return p.parse_args()


def build_model(a):
    return SegDepthNet(a.num_layers, pretrained=True, use_seg=a.w_seg > 0, use_dist=a.w_dist > 0,
                       min_rel=a.min_rel, max_rel=a.max_rel)


def make_loader(a, split, frames, train):
    df = load_index(os.path.join(a.splits_dir, "index.csv"), a.splits[split],
                    frames_per_target=frames or None, seed=a.seed)
    boxes = pd.read_csv(a.pred_boxes) if a.crop_mode == "pred" else None
    ds = MegaposeCropDataset(a.data_root, df, crop_mode=a.crop_mode, out_size=a.input_size, margin=a.margin,
                             jitter_t=a.jitter_t, jitter_s=a.jitter_s, augment=train, boxes=boxes,
                             grayscale=a.grayscale, rel_bounds=(a.min_rel, a.max_rel))
    return DataLoader(ds, batch_size=a.batch_size, shuffle=train, num_workers=a.num_workers, pin_memory=True,
                      drop_last=train, persistent_workers=a.num_workers > 0)


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, a, device, max_batches=0):
    model.eval()
    rows, losses, n_seen = [], [], 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=not a.no_amp and device.type == "cuda"):
            out = model(batch["image"], batch["meta"])
        _, logs = segdepth_losses(model, out, batch, a.w_depth, a.w_seg, a.w_dist)
        losses.append(logs)
        rows += segdepth_metrics(model, out, batch, use_pred_mask=a.w_seg > 0)
        n_seen += batch["image"].shape[0]
    res = {f"loss_{k}": v for k, v in mean_rows(losses).items()}
    res.update(mean_rows(rows))
    res["n_images"] = len(rows)
    # frames whose crop contains (almost) no target pixel are not in the averages: with predicted crops this is
    # the fraction of detector misses, so always read the metrics together with it
    res["eval_fraction"] = len(rows) / max(n_seen, 1)
    return res


def log_images(writer, model, out, batch, tag, step, n=4):
    n = min(n, batch["image"].shape[0])
    writer.add_images(f"{tag}/image", batch["image"][:n], step)
    v = batch["valid"][:n].float()
    pred = model.rel_depth(out[("disp", 0)][:n].float())
    lo, hi = 0.5, 1.5  # relative depth display range
    writer.add_images(f"{tag}/gt_rel_depth", ((batch["rel_depth"][:n] - lo) / (hi - lo)).clamp(0, 1) * v, step)
    writer.add_images(f"{tag}/pred_rel_depth", ((pred - lo) / (hi - lo)).clamp(0, 1), step)
    if ("seg", 0) in out:
        writer.add_images(f"{tag}/pred_mask", torch.sigmoid(out[("seg", 0)][:n].float()), step)


def save(model, a, path, epoch, metrics):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    args = {k: v for k, v in vars(a).items() if k != "splits"}
    torch.save({"model": model.state_dict(), "args": args, "splits": a.splits, "epoch": epoch,
                "metrics": metrics}, path)


def export_monodepth2(model, a, out_dir):
    """encoder.pth / depth.pth in the original monodepth2 format (usable by test_simple.py & co)."""
    enc = model.encoder.state_dict()
    enc.update(height=a.input_size, width=a.input_size, use_stereo=False)
    torch.save(enc, os.path.join(out_dir, "encoder.pth"))
    torch.save(model.depth_decoder.state_dict(), os.path.join(out_dir, "depth.pth"))


def main():
    a = parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")

    if a.eval_only:
        ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        for k in ("num_layers", "min_rel", "max_rel", "w_seg", "w_dist", "w_depth", "input_size", "margin",
                  "grayscale"):
            setattr(a, k, ckpt["args"][k])
        model = build_model(a).to(device)
        model.load_state_dict(ckpt["model"])
        a.splits = splits_from_checkpoint(ckpt, a.splits_dir)
        print(f"evaluating on the '{a.split}' targets of the checkpoint: {a.splits[a.split]}")
        res = evaluate(model, make_loader(a, a.split, a.frames_per_target, train=False), a, device)  # 0 = all
        print(json.dumps(res, indent=2))
        out = os.path.join(os.path.dirname(a.checkpoint), f"eval_{a.split}_{a.crop_mode}.json")
        with open(out, "w") as f:
            json.dump(res, f, indent=2)
        print("saved", out)
        return

    assert a.crop_mode != "pred", "train on gt (jittered) or full crops; use pred only with --eval_only"
    a.splits = load_splits(a.splits_dir)
    model = build_model(a)
    if a.init:
        model.init_from_monodepth2(a.init)
    model.to(device)

    train_loader = make_loader(a, "train", a.frames_per_target, train=True)
    val_loader = make_loader(a, "val", a.val_frames_per_target, train=False)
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
    best, step = float("inf"), 0

    for epoch in range(a.epochs):
        model.train()
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                out = model(batch["image"], batch["meta"])
            loss, logs = segdepth_losses(model, out, batch, a.w_depth, a.w_seg, a.w_dist)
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
                log_images(writer, model, out, batch, "train", step)
            if i % 200 == 0:
                print(f"ep {epoch} it {i}/{steps_per_epoch} " + " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                      + f" ({(time.time() - t0) / (i + 1):.2f}s/it)", flush=True)

        res = evaluate(model, val_loader, a, device)
        for k, v in res.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            vb = to_device(next(iter(val_loader)), device)
            log_images(writer, model, model(vb["image"], vb["meta"]), vb, "val", epoch)
        print(f"== epoch {epoch} ({time.time() - t0:.0f}s) val: " +
              " ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)

        save(model, a, os.path.join(save_dir, "last.pth"), epoch, res)
        if res["loss_total"] < best:  # model selection on the validation targets only; test is never touched
            best = res["loss_total"]
            save(model, a, os.path.join(save_dir, "best.pth"), epoch, res)
            export_monodepth2(model, a, save_dir)
            print(f"   new best (val loss {best:.4f}) -> {save_dir}/best.pth")
    writer.close()


if __name__ == "__main__":
    main()
