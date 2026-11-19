"""Megapose (PANOPTES multi-spacecraft) dataset for the crop -> segmentation + depth pipeline.

Dataset layout: see <root>/README.md. In short, per target folder:
    rgb/<frame:06d>.png                960x960 8-bit RGB
    depth/<frame:06d>.exr              float32 depth along z, metres, 1e10 = no depth (sky)
    mask/<frame:06d>_000000.png        visible target silhouette
Earth pixels have valid depth (~1000 km); they are never used as depth supervision here.

Two datasets are provided:
    MegaposeFullDataset   stage 1 (crop network): full frame resized to `out_size`, target mask, target box.
    MegaposeCropDataset   stage 2 (segmentation + depth): square crop around the target (GT box with jitter,
                          an externally predicted box, or the whole frame for the full-frame baselines).

Depth supervision for stage 2 is *relative*: rel = depth / ref_depth, where ref_depth is the median GT depth over
the target pixels of the full frame (stored in the index). The absolute scale is learnt by a separate distance head
that predicts log(ref_depth) from image features and the crop geometry (`meta`).

Build the index and the per-target splits once with `python megapose_build_index.py`.
"""
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # must be set before cv2 is imported

import json
import math
import random
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # parallelism comes from DataLoader workers; avoid oversubscribing a shared machine

NO_DEPTH = 1e9      # depth >= NO_DEPTH means "no surface" (raw value is 1e10)
FULL_SIZE = 960     # native image size (square)


# ---------------------------------------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------------------------------------
def read_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_depth(path):
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise IOError(f"cannot read depth {path} (is OPENCV_IO_ENABLE_OPENEXR=1 set before importing cv2?)")
    if d.ndim == 3:
        d = d[..., 0]
    return d.astype(np.float32)


def read_mask(path, shape=(FULL_SIZE, FULL_SIZE)):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.exists(path) else None
    return np.zeros(shape, bool) if m is None else m > 0


def load_camera(root):
    with open(os.path.join(root, "camera.json")) as f:
        cam = json.load(f)
    return dict(fx=cam["fx"], fy=cam["fy"], cx=cam["ppx"], cy=cam["ppy"])


# ---------------------------------------------------------------------------------------------------------------------
# Index and splits
# ---------------------------------------------------------------------------------------------------------------------
def _index_row(args):
    root, row = args
    mask = read_mask(os.path.join(root, row["mask_target"]))
    depth = read_depth(os.path.join(root, row["depth"]))
    valid = mask & (depth < NO_DEPTH)
    out = dict(target=row["target"], frame_id=int(row["frame_id"]), rgb=row["rgb"], depth=row["depth"],
               mask_path=row["mask_target"], distance_m=float(row["distance_m"]),
               mask_area=int(mask.sum()), n_valid=int(valid.sum()),
               x0=-1, y0=-1, x1=-1, y1=-1, ref_depth=float("nan"))
    if mask.any():
        ys, xs = np.nonzero(mask)
        out.update(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()) + 1, y1=int(ys.max()) + 1)  # x1/y1 exclusive
    if valid.any():
        out["ref_depth"] = float(np.median(depth[valid]))
    return out


def build_index(root, out_csv, workers=6):
    """One row per frame: paths, target bbox (from the mask), mask area, #valid depth pixels, median target depth."""
    manifest = pd.read_csv(os.path.join(root, "manifest.csv"))
    rows = manifest.to_dict("records")
    with Pool(workers) as pool:
        out = []
        for i, r in enumerate(pool.imap(_index_row, [(root, r) for r in rows], chunksize=64)):
            out.append(r)
            if (i + 1) % 5000 == 0:
                print(f"  indexed {i + 1}/{len(rows)}", flush=True)
    df = pd.DataFrame(out)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def make_target_splits(root, splits_dir, n_val=12, n_test=12, seed=0):
    """Split by *target* (spacecraft), so val/test measure generalisation to unseen spacecraft.
    Existing split files are reused, never overwritten."""
    names = {s: os.path.join(splits_dir, f"{s}_targets.txt") for s in ("train", "val", "test")}
    if all(os.path.exists(p) for p in names.values()):
        return {s: read_targets(p) for s, p in names.items()}
    with open(os.path.join(root, "targets.json")) as f:
        targets = sorted(t["target"] for t in json.load(f))
    rng = random.Random(seed)
    shuffled = targets[:]
    rng.shuffle(shuffled)
    split = dict(test=sorted(shuffled[:n_test]), val=sorted(shuffled[n_test:n_test + n_val]),
                 train=sorted(shuffled[n_test + n_val:]))
    os.makedirs(splits_dir, exist_ok=True)
    for s, p in names.items():
        with open(p, "w") as f:
            f.write("\n".join(split[s]) + "\n")
    return split


def read_targets(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


SPLITS = ("train", "val", "test")


def check_splits(splits):
    """Every split non-empty, no duplicates, and no target in more than one split."""
    for k in SPLITS:
        assert splits.get(k), f"split '{k}' is empty or missing"
        assert len(set(splits[k])) == len(splits[k]), f"duplicate targets in split '{k}'"
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlap = set(splits[a]) & set(splits[b])
            assert not overlap, f"targets in both '{a}' and '{b}': {sorted(overlap)}"


def load_splits(splits_dir):
    """Per-target splits from <splits_dir>/{train,val,test}_targets.txt, checked to be disjoint."""
    splits = {k: read_targets(os.path.join(splits_dir, f"{k}_targets.txt")) for k in SPLITS}
    check_splits(splits)
    return splits


def save_splits(splits, out_dir):
    """Keep the split with the trained model: <out_dir>/splits.json (also stored inside every checkpoint)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "splits.json"), "w") as f:
        json.dump({k: sorted(splits[k]) for k in SPLITS}, f, indent=2)


def splits_from_checkpoint(ckpt, splits_dir):
    """The split a checkpoint was trained with (so evaluation always uses its held-out targets). Warns if the
    split files in `splits_dir` have changed since."""
    splits = ckpt["splits"]
    check_splits(splits)
    try:
        current = load_splits(splits_dir)
        if any(set(current[k]) != set(splits[k]) for k in SPLITS):
            print(f"WARNING: the split files in {splits_dir} differ from the checkpoint's split; "
                  f"using the checkpoint's split")
    except (OSError, AssertionError):
        pass
    return splits


def load_index(index_csv, targets, frames_per_target=None, min_valid=20, seed=0):
    """Rows of the index for `targets`, dropping frames whose target has < `min_valid` pixels with depth
    (empty / almost invisible targets). Optionally subsample `frames_per_target` frames per target."""
    df = pd.read_csv(index_csv)
    df = df[df.target.isin(set(targets)) & (df.n_valid >= min_valid) & (df.x0 >= 0)]
    if frames_per_target:
        df = df.groupby("target", group_keys=False).apply(
            lambda g: g.sample(n=min(len(g), frames_per_target), random_state=seed))
    return df.sort_values(["target", "frame_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Geometry / augmentation helpers
# ---------------------------------------------------------------------------------------------------------------------
def square_from_box(x0, y0, x1, y1, margin=1.2, min_side=48):
    """Square crop (cx, cy, side) around a box, in full-frame pixels."""
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(max(x1 - x0, y1 - y0) * margin, min_side)
    return cx, cy, side


def jitter_square(cx, cy, side, t=0.1, s=0.15):
    """Random shift (+-t * side) and scale (x [1/(1+s), 1+s]) to mimic an imperfect detector."""
    cx += random.uniform(-t, t) * side
    cy += random.uniform(-t, t) * side
    side *= math.exp(random.uniform(-math.log1p(s), math.log1p(s)))
    return cx, cy, side


def crop_square(arr, cx, cy, side, out_size, interp, pad_value):
    """Crop the square (cx, cy, side) from `arr` (padding outside the frame with `pad_value`) and resize it.
    Returns the resized crop and the integer crop actually used (x0, y0, side)."""
    side_i = max(int(round(side)), 1)
    x0, y0 = int(round(cx - side_i / 2)), int(round(cy - side_i / 2))
    h, w = arr.shape[:2]
    canvas = np.full((side_i, side_i) + arr.shape[2:], pad_value, dtype=arr.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side_i, w), min(y0 + side_i, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    if side_i != out_size:
        canvas = cv2.resize(canvas, (out_size, out_size), interpolation=interp)
    return canvas, (x0, y0, side_i)


def photometric_augment(img):
    """img float32 [0,1] HxWx3. Exposure gain, gamma and sensor noise (keeps the black sky black-ish)."""
    gain = random.uniform(0.7, 1.3)
    gamma = random.uniform(0.8, 1.25)
    img = gain * np.power(img, gamma)
    if random.random() < 0.5:
        img = img + np.random.normal(0.0, random.uniform(0.0, 0.02), img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def to_gray3(img):
    g = img @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.repeat(g[..., None], 3, axis=2)


def _image_tensor(img_u8, augment, grayscale):
    img = img_u8.astype(np.float32) / 255.0
    if augment:
        img = photometric_augment(img)
    if grayscale:
        img = to_gray3(img)
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1: full frame -> target mask + box
# ---------------------------------------------------------------------------------------------------------------------
class MegaposeFullDataset(Dataset):
    """Full frame resized to `out_size` for the crop network.

    Returns: image (3,S,S) [0,1]; mask (1,S,S) {0,1} (a pixel is positive if any target pixel falls in it, so tiny
    targets survive downscaling); box (4,) = (cx/W, cy/H, log(w/W), log(h/H)); box_px (4,) = (x0,y0,x1,y1) in
    full-frame pixels; idx.
    """

    def __init__(self, root, index_df, out_size=320, augment=False, grayscale=False):
        self.root, self.df = root, index_df.reset_index(drop=True)
        self.out_size, self.augment, self.grayscale = out_size, augment, grayscale

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_rgb(os.path.join(self.root, r.rgb))
        mask = read_mask(os.path.join(self.root, r.mask_path))
        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)

        S = self.out_size
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA) > 0

        if self.augment and random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
            x0, x1 = FULL_SIZE - x1, FULL_SIZE - x0

        box = np.array([0.5 * (x0 + x1) / FULL_SIZE, 0.5 * (y0 + y1) / FULL_SIZE,
                        math.log(max(x1 - x0, 1) / FULL_SIZE), math.log(max(y1 - y0, 1) / FULL_SIZE)], np.float32)
        return {
            "image": _image_tensor(img, self.augment, self.grayscale),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)[None].astype(np.float32)),
            "box": torch.from_numpy(box),
            "box_px": torch.tensor([x0, y0, x1, y1], dtype=torch.float32),
            "idx": i,
        }


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2: crop -> segmentation + relative depth + distance
# ---------------------------------------------------------------------------------------------------------------------
class MegaposeCropDataset(Dataset):
    """Square crop around the target, resized to `out_size`.

    crop_mode:
        "gt"    GT box (from the mask) with `margin`; random shift/scale jitter when `augment` is True.
        "pred"  boxes predicted by the crop network: `boxes` = DataFrame with target, frame_id, x0, y0, x1, y1.
        "full"  the whole frame (full-frame baselines: depth only / segmentation + depth).

    Returns: image (3,S,S); mask (1,S,S); rel_depth (1,S,S) = depth/ref_depth on valid pixels, 0 elsewhere;
    valid (1,S,S) bool = target mask & depth available & rel within rel_bounds; log_ref () = log(ref_depth); meta (3,) =
    (log(crop_side/fx), (crop_cx-cx)/fx, (crop_cy-cy)/fy); crop (3,) = (x0, y0, side) in full-frame pixels; idx.
    """

    def __init__(self, root, index_df, crop_mode="gt", out_size=320, margin=1.2, min_side=48,
                 jitter_t=0.1, jitter_s=0.15, augment=False, boxes=None, grayscale=False, rel_bounds=(0.1, 10.0)):
        assert crop_mode in ("gt", "pred", "full")
        self.rel_bounds = rel_bounds
        self.root, self.df = root, index_df.reset_index(drop=True)
        self.crop_mode, self.out_size, self.margin, self.min_side = crop_mode, out_size, margin, min_side
        self.jitter_t, self.jitter_s, self.augment, self.grayscale = jitter_t, jitter_s, augment, grayscale
        self.cam = load_camera(root)
        self.boxes = None
        if crop_mode == "pred":
            assert boxes is not None, "crop_mode='pred' needs predicted boxes"
            self.boxes = {(t, int(f)): (x0, y0, x1, y1) for t, f, x0, y0, x1, y1 in
                          boxes[["target", "frame_id", "x0", "y0", "x1", "y1"]].itertuples(index=False)}
            missing = sum((t, int(f)) not in self.boxes for t, f in zip(self.df.target, self.df.frame_id))
            assert missing == 0, f"{missing} frames have no predicted box"

    def __len__(self):
        return len(self.df)

    def _square(self, r):
        if self.crop_mode == "full":
            return FULL_SIZE / 2, FULL_SIZE / 2, FULL_SIZE
        box = (r.x0, r.y0, r.x1, r.y1) if self.crop_mode == "gt" else self.boxes[(r.target, int(r.frame_id))]
        cx, cy, side = square_from_box(*box, margin=self.margin, min_side=self.min_side)
        if self.crop_mode == "gt" and self.augment:
            cx, cy, side = jitter_square(cx, cy, side, self.jitter_t, self.jitter_s)
        return cx, cy, side

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_rgb(os.path.join(self.root, r.rgb))
        depth = read_depth(os.path.join(self.root, r.depth))
        mask = read_mask(os.path.join(self.root, r.mask_path)).astype(np.uint8) * 255

        cx, cy, side = self._square(r)
        S = self.out_size
        img_interp = cv2.INTER_AREA if side > S else cv2.INTER_LINEAR
        img_c, (x0, y0, side_i) = crop_square(img, cx, cy, side, S, img_interp, 0)
        mask_c, _ = crop_square(mask, cx, cy, side, S, cv2.INTER_AREA if side > S else cv2.INTER_LINEAR, 0)
        depth_c, _ = crop_square(depth, cx, cy, side, S, cv2.INTER_NEAREST, np.float32(1e10))  # never blend 1e10
        mask_c = mask_c >= 128

        ccx, ccy = x0 + side_i / 2.0, y0 + side_i / 2.0
        meta = np.array([math.log(side_i / self.cam["fx"]), (ccx - self.cam["cx"]) / self.cam["fx"],
                         (ccy - self.cam["cy"]) / self.cam["fy"]], np.float32)

        if self.augment and random.random() < 0.5:
            img_c, mask_c, depth_c = img_c[:, ::-1], mask_c[:, ::-1], depth_c[:, ::-1]
            meta[1] = -meta[1]

        ref = float(r.ref_depth)
        rel = depth_c / ref
        # target pixels with depth; pixels far outside the target's depth range are background (Earth, ~1000 km)
        # seen through gaps of the silhouette and are not used as supervision
        valid = mask_c & (depth_c < NO_DEPTH) & (rel > self.rel_bounds[0]) & (rel < self.rel_bounds[1])
        rel = np.where(valid, rel, 0.0).astype(np.float32)

        return {
            "image": _image_tensor(img_c, self.augment, self.grayscale),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_c)[None].astype(np.float32)),
            "rel_depth": torch.from_numpy(np.ascontiguousarray(rel)[None]),
            "valid": torch.from_numpy(np.ascontiguousarray(valid)[None]),
            "log_ref": torch.tensor(math.log(ref), dtype=torch.float32),
            "meta": torch.from_numpy(meta),
            "crop": torch.tensor([x0, y0, side_i], dtype=torch.float32),
            "idx": i,
        }
