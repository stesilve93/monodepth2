"""SPEED+ (single target: Tango) for the seg + normalised-depth network.

Uses the same crop / jitter / augmentation / normalised-depth code as Megapose (MegaposeCropDataset), on indexes
written by speed_render_depth.py (rendered depth + silhouette per image, absolute paths).

Splits (by the official SPEED+ label files; one target, so splits are by image, not by target):
    train         synthetic/train.json        47,966 synthetic images
    val           synthetic/validation.json   11,994 synthetic images (model selection)
    test          lightbox/test.json or sunlamp/test.json: real photographs of a mock-up (domain gap)
Images are 1920x1200 grayscale (loaded as 3 identical channels).
"""
import json
import os

import pandas as pd

from .megapose_dataset import MegaposeCropDataset

SPEED_ROOT = "/home/mbussolino/Documents/Datasets/speedplusv2"
SPEED_DEPTH_ROOT = "/home/mbussolino/Documents/Datasets/speedplusv2_depth"
SPEED_SPLITS = {"train": ("synthetic", "train"), "val": ("synthetic", "validation"),
                "test_lightbox": ("lightbox", "test"), "test_sunlamp": ("sunlamp", "test")}


def speed_camera(speed_root=SPEED_ROOT):
    """Pinhole intrinsics in pixels (camera.json stores the focal length in metres under 'fx')."""
    K = json.load(open(os.path.join(speed_root, "camera.json")))["cameraMatrix"]
    return dict(fx=K[0][0], fy=K[1][1], cx=K[0][2], cy=K[1][2])


def speed_splits():
    """Same structure as the Megapose target splits (saved with every checkpoint)."""
    return {"train": ["synthetic/train.json"], "val": ["synthetic/validation.json"],
            "test": ["lightbox/test.json", "sunlamp/test.json"]}


def load_speed_index(split, depth_root=SPEED_DEPTH_ROOT, frames=None, min_valid=20, seed=0):
    """Index rows of a split (see SPEED_SPLITS); drops images whose target has < min_valid depth pixels."""
    domain, sub = SPEED_SPLITS[split]
    path = os.path.join(depth_root, f"index_{domain}_{sub}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run speed_render_depth.py --domain {domain} --split {sub}")
    df = pd.read_csv(path)
    df = df[(df.n_valid >= min_valid) & (df.x0 >= 0)]
    if frames:
        df = df.sample(n=min(len(df), frames), random_state=seed)
    return df.sort_values("frame_id").reset_index(drop=True)


def make_speed_dataset(split, speed_root=SPEED_ROOT, depth_root=SPEED_DEPTH_ROOT, frames=None, seed=0, **kw):
    """MegaposeCropDataset over SPEED+ (paths in the index are absolute, so the root is unused)."""
    df = load_speed_index(split, depth_root, frames, seed=seed)
    return MegaposeCropDataset("/", df, camera=speed_camera(speed_root), **kw)
