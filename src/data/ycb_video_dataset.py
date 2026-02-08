# ycb_video_dataset.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import math
import json  # not used, but handy if you later cache per-frame JSON

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from scipy.io import loadmat


# ------------------------- helpers -------------------------

def _to_tensor_image(img: Image.Image, size_hw: Optional[Tuple[int,int]]) -> torch.Tensor:
    """RGB PIL.Image -> FloatTensor [3,H,W] in [0,1]."""
    if size_hw is not None:
        h, w = int(size_hw[0]), int(size_hw[1])
        img = img.resize((w, h), Image.BILINEAR)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()  # .copy() avoids read-only warning
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return t

def _depth_to_points(depth: np.ndarray, K: np.ndarray, scale: float) -> np.ndarray:
    """
    Back-project a depth image to points in camera frame.
    depth: HxW, typically uint16. scale = 1/factor_depth (e.g., 1/10000) -> meters
    K: 3x3 intrinsics
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    Z = depth.astype(np.float32) * scale
    mask = Z > 0
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32)
    v, u = np.nonzero(mask)
    z = Z[mask]
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    return np.stack([x, y, z], axis=1).astype(np.float32)

def _mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> quaternion [x,y,z,w] (right-handed)."""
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
    return np.array([qx, qy, qz, qw], dtype=np.float32)

def _standardize_Rt_from_mat(mat: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract per-instance (R,t) arrays from YCB-V meta .mat.
    Returns:
      R_all: (N,3,3), t_all: (N,3)  (t in the same units as stored, will scale later)
    """
    if "poses" in mat:
        poses = mat["poses"]  # often shape (3,4,N) or (4,4,N)
        if poses.ndim == 3 and poses.shape[0] in (3,4) and poses.shape[1] in (4,4):
            N = poses.shape[2]
            R_all = []
            t_all = []
            for i in range(N):
                P = poses[:, :, i]
                R = P[:3, :3]
                t = P[:3, 3]
                R_all.append(R)
                t_all.append(t)
            return np.stack(R_all, 0).astype(np.float32), np.stack(t_all, 0).astype(np.float32)
        else:
            raise ValueError(f"Unsupported 'poses' shape: {poses.shape}")
    elif "rotation_translation_matrix" in mat:
        Rt = mat["rotation_translation_matrix"]  # often (3,4,N)
        if Rt.ndim == 3 and Rt.shape[0] == 3 and Rt.shape[1] == 4:
            N = Rt.shape[2]
            R_all = Rt[:, :3, :].transpose(2,0,1).astype(np.float32)  # (N,3,3)
            t_all = Rt[:, 3, :].T.astype(np.float32)                  # (N,3)
            return R_all, t_all
        else:
            raise ValueError(f"Unsupported 'rotation_translation_matrix' shape: {Rt.shape}")
    else:
        raise KeyError("Neither 'poses' nor 'rotation_translation_matrix' found in .mat")

def _random_subsample(pts: np.ndarray, n: Optional[int]) -> np.ndarray:
    if n is None or pts.shape[0] <= n:
        return pts
    idx = np.random.choice(pts.shape[0], n, replace=False)
    return pts[idx]

# ------------------------- dataset -------------------------

class YCBVideoDataset(Dataset):
    """
    YCB-Video adapter that matches UnitySoloPoseDataset outputs.

    Root layout (your example):
      root/
        data/
          0001/
            000001-color.jpg
            000001-depth.png
            000001-label.png
            000001-meta.mat
            000001-box.txt
            000002-...
          0005/
            ...
        # models/ (optional, not needed for this loader)

    Args:
      root: path to directory that contains 'data'
      image_size: (H,W) to resize RGB to (None keeps original)
      max_points: cap the number of projected points (random subsample)
      domain_id: optional constant domain id (e.g., 0) to emit for domain-head pipelines
    """
    def __init__(self,
                 root: str | Path,
                 image_size: Optional[Tuple[int,int]] = None,
                 max_points: Optional[int] = None,
                 domain_id: Optional[int] = None):
        self.root = Path(root)
        self.image_size = image_size
        self.max_points = max_points
        self.domain_id = domain_id

        data_dir = self.root / "data"
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Expected {data_dir} to exist")

        self.items: List[Dict[str, Any]] = []
        # Scan sequences like data/0001, data/0005, ...
        for seq_dir in sorted(data_dir.iterdir()):
            if not seq_dir.is_dir(): 
                continue
            # collect frames by finding *-meta.mat
            for meta_path in sorted(seq_dir.glob("*-meta.mat")):
                stem = meta_path.name.replace("-meta.mat", "")  # e.g., "000001"
                rgb_path   = seq_dir / f"{stem}-color.jpg"
                if not rgb_path.exists():
                    rgb_alt = seq_dir / f"{stem}-color.png"
                    rgb_path = rgb_alt if rgb_alt.exists() else rgb_path
                depth_path = seq_dir / f"{stem}-depth.png"
                if not (rgb_path.exists() and depth_path.exists()):
                    # skip if either is missing
                    continue
                self.items.append({
                    "seq": seq_dir.name,
                    "frame": stem,
                    "rgb": rgb_path,
                    "depth": depth_path,
                    "meta_mat": meta_path
                })

        # --- filter out frames with no annotated objects ---
        filtered_items: List[Dict[str, Any]] = []
        dropped = 0
        for it in self.items:
            try:
                mat = loadmat(str(it["meta_mat"]))
                # cls_indexes is (N,) with object IDs; if N == 0, no objects
                cls = np.array(mat.get("cls_indexes", [])).flatten()
                if cls.size == 0:
                    dropped += 1
                    continue
            except Exception as e:
                print(f"[YCBVideoDataset] Warning: could not read {it['meta_mat']}: {e}; dropping sample.")
                dropped += 1
                continue
            filtered_items.append(it)

        self.items = filtered_items

        if dropped > 0:
            print(f"[YCBVideoDataset] Filtered out {dropped} frames with no objects; {len(self.items)} remain.")

        if len(self.items) == 0:
            raise FileNotFoundError(f"No YCB-Video samples with objects found under {data_dir}")


    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        it = self.items[i]

        # --- load meta .mat
        mat = loadmat(str(it["meta_mat"]))
        # intrinsics per-frame
        K = np.array(mat["intrinsic_matrix"], dtype=np.float32)
        # factor_depth: depth_value_in_image / factor_depth = meters
        factor_depth = float(mat.get("factor_depth", 10000.0))
        depth_scale = 1.0 / factor_depth

        # object ids, poses
        cls = mat["cls_indexes"].flatten().astype(int)  # (N,)
        R_all, t_all = _standardize_Rt_from_mat(mat)    # (N,3,3), (N,3)

        # --- RGB
        img = Image.open(it["rgb"])
        image_t = _to_tensor_image(img, self.image_size)

        # --- depth -> points
        depth_np = np.array(Image.open(it["depth"]))    # uint16 or uint32
        pts = _depth_to_points(depth_np, K, depth_scale)  # meters
        pts = _random_subsample(pts, self.max_points)
        points_t = torch.from_numpy(pts.copy()).float()

        # --- annos (translation in meters; rotation as [x,y,z,w] quaternion)
        annos: List[Dict[str, Any]] = []
        for obj_id, R, t in zip(cls.tolist(), R_all, t_all):
            t_m = t.astype(np.float32)
            qxyzw = _mat3_to_quat_xyzw(R.astype(np.float32))
            annos.append({
                "translation": t_m.tolist(),
                "rotation": qxyzw.tolist(),
                "obj_id": int(obj_id),
            })

        meta = {
            "seq": it["seq"],
            "frame": it["frame"],
            "rgb_path": str(it["rgb"]),
            "depth_path": str(it["depth"]),
            "meta_mat_path": str(it["meta_mat"]),
            "K": K.tolist(),
            "factor_depth": factor_depth,
        }

        sample = {
            "image": image_t,
            "points": points_t,
            "annos": annos,
            "meta": meta,
        }
        if self.domain_id is not None:
            sample["domain_id"] = int(self.domain_id)
        return sample
