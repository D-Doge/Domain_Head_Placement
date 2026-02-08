# ycb_ev_dataset.py
from __future__ import annotations
from pathlib import Path
import json, math
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

# ------------------------- utilities -------------------------

def _to_tensor_image(img: Image.Image, size_hw: Optional[Tuple[int,int]]) -> torch.Tensor:
    """RGB PIL.Image -> FloatTensor [3,H,W] in [0,1]"""
    if size_hw is not None:
        h, w = int(size_hw[0]), int(size_hw[1])
        img = img.resize((w, h), Image.BILINEAR)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()  # H,W,3
    t = torch.from_numpy(arr).permute(2,0,1).float() / 255.0
    return t

def _depth_to_points(depth: np.ndarray, K: np.ndarray, scale: float) -> np.ndarray:
    """
    Back-project a depth image to points in the *depth-camera* frame.
    depth: HxW (uint16 or float32)
    K: 3x3 intrinsics
    scale: depth units -> meters (e.g., 0.001 for millimeters)
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    Z = depth.astype(np.float32) * scale
    valid = Z > 0
    if not np.any(valid):
        return np.zeros((0,3), dtype=np.float32)
    v, u = np.nonzero(valid)
    z = Z[valid]
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    return np.stack([x, y, z], axis=1).astype(np.float32)  # (N,3)

def _mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> quaternion [x,y,z,w] (right-handed, xyzw)."""
    m00,m01,m02 = R[0]; m10,m11,m12 = R[1]; m20,m21,m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S
    return np.array([qx,qy,qz,qw], dtype=np.float32)

def _apply_T(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform to Nx3 points."""
    if pts.shape[0] == 0: return pts
    ones = np.ones((pts.shape[0], 1), dtype=pts.dtype)
    ph = np.hstack([pts, ones])  # Nx4
    return (T @ ph.T).T[:, :3]

def _random_subsample(pts: np.ndarray, n: Optional[int]) -> np.ndarray:
    if n is None or pts.shape[0] <= n: return pts
    idx = np.random.choice(pts.shape[0], n, replace=False)
    return pts[idx]

# ------------------------- dataset -------------------------

class YCBEvDataset(Dataset):
    """
    YCB-Ev adapter that matches UnitySoloPoseDataset outputs.

    Root layout:
      root/
        01/
          rgb/000000.jpg, ...
          depth/000000.png, ...
          gt/000000.json, ...
        02/
        ...
      calib_realsense.json  (with camera_matrix, depth_camera_matrix, Rt_d2col, ...)

    Args:
      root: dataset root directory
      image_size: (H, W) output size for RGB (None = keep original)
      depth_scale: scale to convert depth units to meters (0.001 if stored in mm)
      align_to_color: if True, transform the point cloud from depth cam -> color cam using Rt_d2col
      max_points: if set, random subsample the point cloud to this many points
    """
    def __init__(self,
                 root: str | Path,
                 image_size: Optional[Tuple[int,int]] = None,
                 depth_scale: float = 0.001,
                 align_to_color: bool = True,
                 max_points: Optional[int] = None):
        self.root = Path(root)
        self.image_size = image_size
        self.depth_scale = float(depth_scale)
        self.align_to_color = bool(align_to_color)
        self.max_points = max_points

        # --- load global calibration (one file at root)
        calib_path = self.root / "calib_realsense.json"
        with open(calib_path, "r", encoding="utf-8") as f:
            C = json.load(f)

        self.K_color = np.array(C.get("camera_matrix"), dtype=np.float32)          # 3x3
        self.K_depth = np.array(C.get("depth_camera_matrix"), dtype=np.float32)    # 3x3
        self.Rt_d2col = np.array(C.get("Rt_d2col"), dtype=np.float32)              # 4x4 (depth->color)
        if self.Rt_d2col.shape == (3,4):  # normalize if missing last row
            self.Rt_d2col = np.vstack([self.Rt_d2col, [0,0,0,1]]).astype(np.float32)

        # --- index all frames in all sequence folders (01/, 02/, ...)
        self.items: List[Dict[str, Any]] = []
        for seq_dir in sorted(self.root.iterdir()):
            if not seq_dir.is_dir(): continue
            if seq_dir.name.startswith((".", "_")): continue
            rgb_dir   = seq_dir / "rgb"
            depth_dir = seq_dir / "depth"
            gt_dir    = seq_dir / "gt"
            if not (rgb_dir.exists() and depth_dir.exists() and gt_dir.exists()):
                continue
            for gt_file in sorted(gt_dir.glob("*.json")):
                fid = gt_file.stem  # "000000"
                rgb_path   = (rgb_dir / f"{fid}.jpg")
                if not rgb_path.exists():
                    alt = rgb_dir / f"{fid}.png"
                    if alt.exists(): rgb_path = alt
                depth_path = (depth_dir / f"{fid}.png")
                if not (rgb_path.exists() and depth_path.exists()):
                    # silently skip incomplete pairs
                    continue
                self.items.append({
                    "seq": seq_dir.name,
                    "frame": fid,
                    "rgb": rgb_path,
                    "depth": depth_path,
                    "gt": gt_file
                })

        # --- filter out frames with no instances in GT ---
        filtered_items: List[Dict[str, Any]] = []
        dropped = 0
        for it in self.items:
            try:
                with open(it["gt"], "r", encoding="utf-8") as f:
                    gt = json.load(f)
                instances = gt.get("instances", [])
                if len(instances) == 0:
                    dropped += 1
                    continue
            except Exception as e:
                print(f"[YCBEvDataset] Warning: could not read {it['gt']}: {e}; dropping sample.")
                dropped += 1
                continue
            filtered_items.append(it)

        self.items = filtered_items

        if dropped > 0:
            print(f"[YCBEvDataset] Filtered out {dropped} frames with no instances; {len(self.items)} remain.")

        if len(self.items) == 0:
            raise FileNotFoundError(f"No YCB-Ev samples with instances found under {self.root}")


    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        it = self.items[i]

        # --- RGB image
        img = Image.open(it["rgb"])
        image_t = _to_tensor_image(img, self.image_size)

        # --- depth -> points (in depth cam frame)
        depth_np = np.array(Image.open(it["depth"]))
        if depth_np.dtype != np.float32:
            depth_np = depth_np.astype(np.float32)
        pts = _depth_to_points(depth_np, self.K_depth, self.depth_scale)  # (N,3)
        # align to color cam if requested
        if self.align_to_color:
            pts = _apply_T(pts, self.Rt_d2col)

        # --- subsample if desired
        pts = _random_subsample(pts, self.max_points)
        points_t = torch.from_numpy(pts.copy()).float()  # (N,3)

        # --- per-frame GT (from your per-frame JSONs)
        with open(it["gt"], "r", encoding="utf-8") as f:
            gt = json.load(f)
        annos: List[Dict[str, Any]] = []
        for inst in gt.get("instances", []):
            t = np.array(inst["cam_t_m2c"], dtype=np.float32)  # assume meters; set scale below if mm
            R = np.array(inst["cam_R_m2c"], dtype=np.float32)
            # If your cam_t_m2c is in *millimetres*, uncomment the next line:
            t *= 0.001
            q = _mat3_to_quat_xyzw(R)
            annos.append({
                "translation": t.tolist(),   # [tx,ty,tz] (meters)
                "rotation": q.tolist(),      # [qx,qy,qz,qw]
                "obj_id": int(inst.get("obj_id", -1))
            })

        meta = {
            "seq": it["seq"],
            "frame": it["frame"],
            "rgb_path": str(it["rgb"]),
            "depth_path": str(it["depth"]),
            "gt_path": str(it["gt"]),
            "K_color": self.K_color.tolist(),
            "K_depth": self.K_depth.tolist(),
            "Rt_d2col": self.Rt_d2col.tolist(),
        }

        return {
            "image": image_t,        # FloatTensor [3,H,W]
            "points": points_t,      # FloatTensor [N,3]
            "annos": annos,          # list of dicts (per object)
            "meta": meta,            # dict
        }
