"""Render ground-truth depth for SPEED+ (single target: Tango) from the aligned 3D model and the pose labels.

SPEED+ ships images, poses and (synthetic only) masks, but no depth. Depth is rendered here with a z-buffer from
TANGO.stl, the mesh that EnergyUQ/old/make_masks_speed.py aligned by hand to the official body frame and verified on
real images. Same pose convention as that script (confirmed against SLAB's speedplusbaseline):
    v_cam = R(q_vbs2tango_true) @ v_body + r_Vo2To_vbs_true      (q scalar-first, OpenCV camera frame, metres)

Per image:
  1. pinhole z-buffer render (pyrender, headless EGL on the GPU) -> depth along the camera z axis, metres
  2. lens distortion: the images are distorted (camera.json distCoeffs), so the render is remapped onto the distorted
     pixel grid (nearest neighbour: depth is never blended across edges)
  3. silhouette = render coverage + binary_fill_holes (as make_masks_speed.py: the mesh models the solar panel as an
     open lattice of rails, so the cells are holes); depth inside the filled holes = nearest rendered depth (the
     panel is flat, so this is accurate to the cell size)
Outputs (the dataset folder is only read):
    <out_root>/<domain>/depth/<stem>.png   uint16, depth in millimetres, 0 = no target
    <out_root>/<domain>/mask/<stem>.png    uint8 0/255 rendered silhouette (for lightbox/sunlamp, which have none)
    <out_root>/index_<domain>_<split>.csv  one row per image: paths, box, depth statistics, hole share, and (synthetic)
                                           IoU with the official mask = alignment check

Usage:
    PYOPENGL_PLATFORM=egl EGL_DEVICE_ID=1 python speed_render_depth.py --domain synthetic --split validation --check 8
    PYOPENGL_PLATFORM=egl EGL_DEVICE_ID=1 python speed_render_depth.py --domain synthetic --split train
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pandas as pd
import pyrender
import trimesh
from scipy.ndimage import binary_fill_holes, distance_transform_edt

SPEED_ROOT = "/home/mbussolino/Documents/Datasets/speedplusv2"
OUT_ROOT = "/home/mbussolino/Documents/Datasets/speedplusv2_depth"
LABEL_FILES = {("synthetic", "train"): "synthetic/train.json", ("synthetic", "validation"): "synthetic/validation.json",
               ("lightbox", "test"): "lightbox/test.json", ("sunlamp", "test"): "sunlamp/test.json"}


def quat_to_rotmat(q):
    """Scalar-first unit quaternion -> R with v_cam = R @ v_body (as make_masks_speed.py / SLAB quat2dcm)."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class DepthRenderer:
    def __init__(self, mesh_path, camera_json):
        cam = json.load(open(camera_json))
        self.K = np.array(cam["cameraMatrix"], np.float64)
        self.dist = np.array(cam["distCoeffs"], np.float64)
        self.W, self.H = int(cam["Nu"]), int(cam["Nv"])
        mesh = trimesh.load(mesh_path, process=False, force="mesh")
        self.scene = pyrender.Scene()
        self.node = self.scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
        # pyrender cameras look along -z with y up (OpenGL): an OpenCV camera at the origin = rotation of pi about x
        gl_cam = pyrender.IntrinsicsCamera(fx=self.K[0, 0], fy=self.K[1, 1], cx=self.K[0, 2], cy=self.K[1, 2],
                                           znear=0.05, zfar=500.0)
        self.scene.add(gl_cam, pose=np.diag([1.0, -1.0, -1.0, 1.0]))
        self.renderer = pyrender.OffscreenRenderer(self.W, self.H)
        # distorted image pixel -> where to sample the pinhole render
        uv = np.stack(np.meshgrid(np.arange(self.W, dtype=np.float64), np.arange(self.H, dtype=np.float64)), -1)
        und = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(self.H, self.W, 2)
        self.map_x, self.map_y = und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)

    def render(self, q, t):
        """Returns depth (H,W) float32 metres on the distorted image grid (0 = no target), the filled silhouette
        (H,W) bool, and the share of silhouette pixels whose depth was filled (panel lattice cells)."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_rotmat(q), np.asarray(t, np.float64)
        self.scene.set_pose(self.node, T)
        pin = self.renderer.render(self.scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
        depth = cv2.remap(pin, self.map_x, self.map_y, cv2.INTER_NEAREST, borderValue=0)
        covered = depth > 0
        sil = np.zeros_like(covered)
        if not covered.any():
            return depth.astype(np.float32), sil, 0.0
        # hole filling only inside the target's bounding box (+1 px of background around it): identical result,
        # ~20x fewer pixels than the full 1920x1200 frame
        ys, xs = np.nonzero(covered)
        y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, self.H)
        x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, self.W)
        cov, d = covered[y0:y1, x0:x1], depth[y0:y1, x0:x1]
        s = binary_fill_holes(cov)
        holes = s & ~cov
        if holes.any():
            _, (iy, ix) = distance_transform_edt(~cov, return_indices=True)
            depth[y0:y1, x0:x1] = np.where(holes, d[iy, ix], d)
        sil[y0:y1, x0:x1] = s
        return depth.astype(np.float32), sil, float(holes.sum() / max(s.sum(), 1))

    def close(self):
        self.renderer.delete()


def check_sheet(rows, path):
    """Image | rendered depth (normalised over the target) | official/rendered silhouette overlay."""
    tiles = []
    for img, depth, sil, official in rows:
        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        d = np.zeros(depth.shape, np.uint8)
        if sil.any():
            lo, hi = np.percentile(depth[sil], [1, 99])
            d[sil] = (40 + 215 * np.clip((depth[sil] - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)
        over = img3.copy()
        for m, col in [(official, (0, 255, 0)), (sil, (0, 0, 255))]:  # green = official mask, red = rendered
            if m is not None:
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(over, cs, -1, col, 2)
        ys, xs = np.nonzero(sil) if sil.any() else (np.array([0, img.shape[0] - 1]), np.array([0, img.shape[1] - 1]))
        y0, y1, x0, x1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
        row = [cv2.resize(a[y0:y1, x0:x1], (400, 400)) for a in (img3, cv2.applyColorMap(d, cv2.COLORMAP_VIRIDIS) *
                                                                   (d[..., None] > 0), over)]
        tiles.append(np.concatenate(row, 1))
    cv2.imwrite(path, np.concatenate(tiles, 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speed_root", default=SPEED_ROOT)
    p.add_argument("--out_root", default=OUT_ROOT)
    p.add_argument("--mesh", default=None, help="default <speed_root>/TANGO.stl (the aligned mesh)")
    p.add_argument("--domain", choices=["synthetic", "lightbox", "sunlamp"], default="synthetic")
    p.add_argument("--split", choices=["train", "validation", "test"], default="train")
    p.add_argument("--check", type=int, default=0, help="only render N random images and write a check sheet")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    recs = json.load(open(os.path.join(a.speed_root, LABEL_FILES[(a.domain, a.split)])))
    if a.check:
        recs = [recs[i] for i in np.random.default_rng(0).choice(len(recs), a.check, replace=False)]
    elif a.limit:
        recs = recs[:a.limit]
    r = DepthRenderer(a.mesh or os.path.join(a.speed_root, "TANGO.stl"), os.path.join(a.speed_root, "camera.json"))
    out_dir = os.path.join(a.out_root, a.domain)
    os.makedirs(os.path.join(out_dir, "depth"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "mask"), exist_ok=True)

    rows, sheet, t0 = [], [], time.time()
    for k, rec in enumerate(recs):
        stem = os.path.splitext(rec["filename"])[0]
        dpath, mpath = os.path.join(out_dir, "depth", stem + ".png"), os.path.join(out_dir, "mask", stem + ".png")
        depth, sil, hole_share = r.render(rec["q_vbs2tango_true"], rec["r_Vo2To_vbs_true"])
        if not a.check and (a.overwrite or not os.path.exists(dpath)):
            cv2.imwrite(dpath, np.clip(np.round(depth * 1000), 0, 65535).astype(np.uint16))
            cv2.imwrite(mpath, sil.astype(np.uint8) * 255)
        official = None
        off_path = os.path.join(a.speed_root, a.domain, "masks", stem + ".png")
        if os.path.exists(off_path):
            official = cv2.imread(off_path, cv2.IMREAD_GRAYSCALE) > 0
        row = dict(target="tango", domain=a.domain, split=a.split, frame_id=k, filename=rec["filename"],
                   rgb=os.path.join(a.speed_root, a.domain, "images", rec["filename"]), depth=dpath, mask_path=mpath,
                   distance_m=float(np.linalg.norm(rec["r_Vo2To_vbs_true"])), mask_area=int(sil.sum()),
                   n_valid=int((sil & (depth > 0)).sum()), hole_share=hole_share,
                   x0=-1, y0=-1, x1=-1, y1=-1, ref_depth=float("nan"), iou_official=float("nan"))
        if sil.any():
            ys, xs = np.nonzero(sil)
            row.update(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()) + 1, y1=int(ys.max()) + 1,
                       ref_depth=float(np.median(depth[sil])))
        if official is not None:
            row["iou_official"] = float((sil & official).sum() / max((sil | official).sum(), 1))
        rows.append(row)
        if a.check:
            img = cv2.imread(row["rgb"], cv2.IMREAD_UNCHANGED)
            sheet.append((img, depth, sil, official))
        if (k + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(recs)}  {el / (k + 1) * 1000:.0f} ms/img  eta {el / (k + 1) * (len(recs) - k - 1) / 60:.0f} min",
                  flush=True)
    r.close()
    df = pd.DataFrame(rows)
    if a.check:
        path = os.path.join(a.out_root, f"check_{a.domain}_{a.split}.png")
        check_sheet(sheet, path)
        print("check sheet:", path)
    else:
        path = os.path.join(a.out_root, f"index_{a.domain}_{a.split}.csv")
        df.to_csv(path, index=False)
        print("index:", path)
    print(f"{len(df)} images | empty silhouette: {(df.mask_area == 0).sum()} | hole share median "
          f"{df.hole_share.median():.3f} | IoU with official mask: median {df.iou_official.median():.3f}, "
          f"p5 {df.iou_official.quantile(0.05):.3f}")


if __name__ == "__main__":
    main()
