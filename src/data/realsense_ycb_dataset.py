# realsense_ycb_dataset.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

# Reuse helpers from YCB-Ev (no extra deps)
from .ycb_ev_dataset import (
    _to_tensor_image,
    _depth_to_points,
    _mat3_to_quat_xyzw,
    _apply_T,
    _random_subsample,
)


class RealSenseCalib:
    """
    Minimal parser for your realsense.txt file.

    Expected format (your example):

    ================= REALSENSE PARAMETER PRINT SCRIPT =================

    ------ COLOR CAMERA INTRINSICS ------
    fx = ...
    fy = ...
    cx = ...
    cy = ...
    Resolution = 640 x 480

    ------ DEPTH CAMERA INTRINSICS ------
    fx = ...
    fy = ...
    cx = ...
    cy = ...
    Resolution = 640 x 480

    ------ EXTRINSICS (DEPTH → COLOR) ------
    Rotation matrix R:
    [[1. 0. 0.]
     [0. 1. 0.]
     [0. 0. 1.]]

    Translation vector t (meters):
    [[0.]
     [0.]
     [0.]]

    4×4 homogeneous transform:
    [[1. 0. 0. 0.]
     [0. 1. 0. 0.]
     [0. 0. 1. 0.]
     [0. 0. 0. 1.]]
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)
        lines = self.path.read_text(encoding="utf-8").splitlines()

        self.K_color = self._parse_intrinsics(lines, "COLOR CAMERA INTRINSICS")
        self.K_depth = self._parse_intrinsics(lines, "DEPTH CAMERA INTRINSICS")
        self.T_d2c   = self._parse_extrinsic(lines)  # DEPTH -> COLOR

    @staticmethod
    def _parse_intrinsics(lines: List[str], marker: str) -> np.ndarray:
        idx = None
        for i, ln in enumerate(lines):
            if marker in ln:
                idx = i
                break
        if idx is None:
            raise ValueError(f"Marker '{marker}' not found in {len(lines)} lines")

        fx = fy = cx = cy = None
        # scan a few lines after the marker
        for j in range(idx + 1, min(idx + 10, len(lines))):
            l = lines[j]
            if "fx" in l:
                fx = float(l.split("=")[1].strip().split()[0])
            elif "fy" in l:
                fy = float(l.split("=")[1].strip().split()[0])
            elif "cx" in l:
                cx = float(l.split("=")[1].strip().split()[0])
            elif "cy" in l:
                cy = float(l.split("=")[1].strip().split()[0])

        if None in (fx, fy, cx, cy):
            raise ValueError(f"Could not parse intrinsics after marker '{marker}'")

        return np.array([[fx, 0.0, cx],
                         [0.0, fy, cy],
                         [0.0, 0.0, 1.0]], dtype=np.float32)

    @staticmethod
    def _parse_extrinsic(lines: List[str]) -> np.ndarray:
        """
        Parse the 4x4 homogeneous transform after the line containing 'homogeneous transform'.
        If parsing fails, fall back to identity.
        """
        idx = None
        for i, ln in enumerate(lines):
            if "homogeneous transform" in ln:
                idx = i
                break

        if idx is None or idx + 4 >= len(lines):
            # fall back to identity if missing or unexpected format
            return np.eye(4, dtype=np.float32)

        vals: List[float] = []
        for r in range(4):
            l = lines[idx + 1 + r].strip()
            l = l.replace("[", " ").replace("]", " ")
            parts = [p for p in l.split() if p]
            vals.extend(float(p) for p in parts)

        try:
            T = np.array(vals, dtype=np.float32).reshape(4, 4)
        except Exception:
            T = np.eye(4, dtype=np.float32)
        return T


class RealSenseYCBDataset(Dataset):
    """
    RealSense RGB-D adapter that matches UnitySoloPoseDataset / YCB datasets.

    Root layout (your example):

      root/   (e.g. /data_private/data/real_sense_data)
        realsense.txt
        banana/
          rgbddata/
            banana0.txt          (4x4 pose matrix: cam_T_obj)
            banana0_color.npy    (RGB/BGR image as numpy array)
            banana0_depth.npy    (depth image as numpy array)
            ...
        mediumclamp/
          rgbddata/...
        clenser/
          rgbddata/...
        woodblock/
          rgbddata/...

    Assumptions:
      - Each frame has exactly one object.
      - *.txt is a 4x4 matrix (cam_T_obj) in the COLOR camera frame.
      - Depth npy is HxW in meters (default depth_scale=1.0); set to 0.001 if stored in mm.
      - Color npy is HxW x 3 (typically BGR from cv2; we convert to RGB).

    Args:
      root: dataset root (folder that contains realsense.txt and object folders)
      image_size: (H, W) output size for RGB (None = keep original)
      depth_scale: scale to convert depth units to meters (1.0 if already in meters,
                   0.001 if depth is in millimetres)
      align_points_to_color: if True, transform points from depth cam -> color cam using extrinsics
      max_points: if set, random subsample the point cloud to this many points
    """
    def __init__(
        self,
        root: str | Path,
        image_size: Optional[Tuple[int, int]] = None,
        depth_scale: float = 0.001,
        align_points_to_color: bool = True,
        max_points: Optional[int] = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.image_size = image_size
        self.depth_scale = float(depth_scale)
        self.align_points_to_color = bool(align_points_to_color)
        self.max_points = max_points

        # ---- calibration ----
        calib_path = self.root / "realsense.txt"
        if not calib_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")
        self.calib = RealSenseCalib(calib_path)
        self.K_color = self.calib.K_color
        self.K_depth = self.calib.K_depth
        self.T_d2c   = self.calib.T_d2c  # DEPTH -> COLOR

        # ---- map object folder names to YCB-Video IDs ----
        # YCB IDs: 10=banana, 12=bleach_cleanser, 16=wood_block,
        #          19=large_clamp, 20=extra_large_clamp
        self.name_to_ycb_id: Dict[str, int] = {
            "banana": 10,
            "mediumclamp": 19,   # choose 19 (large_clamp); change to 20 if you want xlarge
            "largeclamp": 19,
            "large_clamp": 19,
            "woodblock": 16,
            "wood_block": 16,
            # typo + correct spelling
            "clenser": 12,
            "cleanser": 12,
            "bleach_cleanser": 12,
        }

        # ---- build index of frames ----
        self.items: List[Dict[str, Any]] = self._build_index()
        if len(self.items) == 0:
            raise RuntimeError(f"No RealSense RGB-D samples found under {self.root}")

    # -------------------------------------------------
    # Index building
    # -------------------------------------------------
    def _build_index(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []

        for obj_dir in sorted(self.root.iterdir()):
            if not obj_dir.is_dir():
                continue
            cls_raw = obj_dir.name
            # skip things like .git, etc.
            if cls_raw.lower() in {"rgbddata"}:
                continue

            cls_name = cls_raw.lower()
            if cls_name not in self.name_to_ycb_id:
                # silently skip unknown objects; or print warning if useful
                print(f"[RealSenseYCBDataset] Warning: skipping unknown class folder '{cls_raw}'")
                continue
            obj_id = self.name_to_ycb_id[cls_name]

            rgbd_dir = obj_dir / "rgbddata"
            if not rgbd_dir.is_dir():
                print(f"[RealSenseYCBDataset] Warning: no rgbddata/ under {obj_dir}, skipping.")
                continue

            # For each pose .txt, find corresponding *_color.npy and *_depth.npy
            for pose_path in sorted(rgbd_dir.glob("*.txt")):
                stem = pose_path.stem  # e.g. "banana0"
                color_npy = rgbd_dir / f"{stem}_color.npy"
                depth_npy = rgbd_dir / f"{stem}_depth.npy"
                if not (color_npy.is_file() and depth_npy.is_file()):
                    print(f"[RealSenseYCBDataset] Incomplete triplet for {stem} under {rgbd_dir}, skipping.")
                    continue

                items.append({
                    "cls_name": cls_name,
                    "obj_id": int(obj_id),
                    "pose_txt": pose_path,
                    "color_npy": color_npy,
                    "depth_npy": depth_npy,
                })

        print(f"[RealSenseYCBDataset] Collected {len(items)} RGB-D frames.")
        return items

    # -------------------------------------------------
    # Standard Dataset API
    # -------------------------------------------------
    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        it = self.items[i]

        # ---------- RGB ----------
        color_np = np.load(it["color_npy"])
        # Expect H x W x 3 or H x W x 4 (from cv2 / RealSense SDK)
        if color_np.ndim == 3:
            if color_np.shape[-1] == 4:
                color_np = color_np[..., :3]
            elif color_np.shape[-1] != 3 and color_np.shape[0] == 3:
                # CHW -> HWC
                color_np = np.transpose(color_np, (1, 2, 0))
        else:
            raise ValueError(f"Unexpected color array shape {color_np.shape} at {it['color_npy']}")

        # Assume BGR from cv2; convert to RGB
        if color_np.shape[-1] == 3:
            color_np = color_np[..., ::-1]

        color_np = color_np.astype(np.uint8)
        img = Image.fromarray(color_np, mode="RGB")
        image_t = _to_tensor_image(img, self.image_size)  # 3 x H x W in [0,1]

        # ---------- depth -> points in depth cam frame ----------
        depth_np = np.load(it["depth_npy"])
        if depth_np.ndim != 2:
            depth_np = np.squeeze(depth_np)
        if depth_np.dtype != np.float32:
            depth_np = depth_np.astype(np.float32)

        pts = _depth_to_points(depth_np, self.K_depth, self.depth_scale)  # (N,3) in depth-camera frame

        # Align to color cam if requested (DEPTH -> COLOR)
        if self.align_points_to_color:
            pts = _apply_T(pts, self.T_d2c)

        # Subsample if needed
        pts = _random_subsample(pts, self.max_points)
        points_t = torch.from_numpy(pts.copy()).float()  # (N,3)

        # ---------- pose (cam_T_obj) ----------
        pose_mat = np.loadtxt(it["pose_txt"]).astype(np.float32)  # 4x4
        if pose_mat.shape != (4, 4):
            raise ValueError(f"Pose matrix at {it['pose_txt']} is not 4x4, got {pose_mat.shape}")
        R = pose_mat[:3, :3]
        t = pose_mat[:3, 3]

        # If your poses are in millimetres, uncomment:
        # t *= 0.001

        q = _mat3_to_quat_xyzw(R)

        annos: List[Dict[str, Any]] = [{
            "translation": t.tolist(),   # [tx,ty,tz] (meters)
            "rotation": q.tolist(),      # [qx,qy,qz,qw]
            "obj_id": int(it["obj_id"]),
        }]

        meta = {
            "cls_name": it["cls_name"],
            "obj_id": int(it["obj_id"]),
            "pose_txt": str(it["pose_txt"]),
            "color_npy": str(it["color_npy"]),
            "depth_npy": str(it["depth_npy"]),
            "K_color": self.K_color.tolist(),
            "K_depth": self.K_depth.tolist(),
            "T_d2c": self.T_d2c.tolist(),
            "depth_scale": self.depth_scale,
        }

        return {
            "image": image_t,      # FloatTensor [3,H,W]
            "points": points_t,    # FloatTensor [N,3]
            "annos": annos,        # list of dicts (single object)
            "meta": meta,
        }
