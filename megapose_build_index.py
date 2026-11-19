"""Build the Megapose index (target box, median target depth, ... per frame) and the per-target splits.

    python megapose_build_index.py --data_root /home/mbussolino/Documents/Datasets/MegaposeDataset --workers 6

Reads every mask and depth file once (128k frames). The dataset folder is only read; outputs go to --out_dir.
"""
import argparse
import os

from datasets.megapose_dataset import build_index, make_target_splits

DEFAULT_ROOT = "/home/mbussolino/Documents/Datasets/MegaposeDataset"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=DEFAULT_ROOT)
    p.add_argument("--out_dir", default="splits/megapose")
    p.add_argument("--workers", type=int, default=6, help="keep low on a shared workstation")
    p.add_argument("--n_val", type=int, default=12)
    p.add_argument("--n_test", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    split = make_target_splits(a.data_root, a.out_dir, a.n_val, a.n_test, a.seed)
    print({k: len(v) for k, v in split.items()}, "targets; test:", split["test"])
    out_csv = os.path.join(a.out_dir, "index.csv")
    if os.path.exists(out_csv):
        print(f"{out_csv} exists, not rebuilding")
    else:
        df = build_index(a.data_root, out_csv, a.workers)
        print(f"wrote {out_csv}: {len(df)} frames, {(df.mask_area == 0).sum()} with empty mask, "
              f"{(df.n_valid < 20).sum()} with < 20 target depth pixels")
