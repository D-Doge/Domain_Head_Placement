# azure_kinect_dataset.py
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


class AzureKinectCalib:
    """
    Minimal parser for your azurekinect.txt file.

    Expects sections like:

        ====== COLOR CAMERA INTRINSICS ======
        [[... ... ...]
         [... ... ...]
         [... ... ...]]

        ====== DEPTH CAMERA INTRINSICS ======
        [[... ... ...]
         [... ... ...]
         [... ... ...]]

        ====== EXTRINSICS (COLOR → DEPTH) ======
        [[... ... ... ...]
         [... ... ... ...]
         [... ... ... ...]
         [... ... ... ...]]
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)
        txt = self.path.read_text(encoding="utf-8").splitlines()

        self.K_color = self._parse_matrix(txt, "COLOR CAMERA INTRINSICS", rows=3)
        self.K_depth = self._parse_matrix(txt, "DEPTH CAMERA INTRINSICS", rows=3)
        # Interpret this as T_color_to_depth (4x4), like in your log
        self.T_c2d  = self._parse_matrix(txt, "EXTRINSICS (COLOR", rows=4)
        # Depth -> color is the inverse
        self.T_d2c  = np.linalg.inv(self.T_c2d).astype(np.float32)

    @staticmethod
    def _parse_matrix(lines: List[str], marker: str, rows: int) -> np.ndarray:
        idx = None
        for i, ln in enumerate(lines):
            if marker in ln:
                idx = i
                break
        if idx is None:
            raise ValueError(f"Marker '{marker}' not found in {len(lines)} lines")

        vals: List[float] = []
        for r in range(rows):
            l = lines[idx + 1 + r].strip()
            # remove brackets, then split
            l = l.replace("[", " ").replace("]", " ")
            parts = [p for p in l.split() if p]
            vals.extend(float(p) for p in parts)

        mat = np.array(vals, dtype=np.float32).reshape(rows, -1)
        return mat


class AzureKinectYCBDataset(Dataset):
    """
    Azure Kinect RGB-D adapter that matches UnitySoloPoseDataset / YCB datasets.

    Root layout (example):

      root/
        azurekinect.txt
        Azure_Kinect_data/
          banana/
            rgbddata/
              banana0.txt          (4x4 pose matrix: cam_T_obj)
              banana0_color.npy    (RGB/BGR image as numpy array)
              banana0_depth.npy    (depth image as numpy array)
              banana1.txt / *_color.npy / *_depth.npy
          cleanser/
            rgbddata/...
          mediumclamp/
            rgbddata/...
          woodblock/
            rgbddata/...

    Assumptions:
      - Each frame has exactly one object.
      - *.txt is a 4x4 matrix (cam_T_obj) in the COLOR camera frame.
      - Depth npy is HxW in meters (default depth_scale=1.0); change if stored in mm.
      - Color npy is HxW x 3 (typically BGR from cv2; we convert to RGB).

    Args:
      root: dataset root (folder that contains azurekinect.txt and Azure_Kinect_data/)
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
        calib_path = self.root / "azurekinect.txt"
        if not calib_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")
        self.calib = AzureKinectCalib(calib_path)
        self.K_depth = self.calib.K_depth
        self.K_color = self.calib.K_color
        self.T_d2c   = self.calib.T_d2c

        # ---- map object folder names to YCB-Video IDs ----
        # YCB list: 10=banana, 12=bleach_cleanser, 16=wood_block, 19=large_clamp, 20=extra_large_clamp
        self.name_to_ycb_id: Dict[str, int] = {
            "banana": 10,
            "cleanser": 12,      # bleach_cleanser
            "bleach_cleanser": 12,
            "woodblock": 16,
            "wood_block": 16,
            "mediumclamp": 19,   # choose 19 (large_clamp); change to 20 if you prefer
            "largeclamp": 19,
            "large_clamp": 19,
        }

        # ---- build index of frames ----
        self.items: List[Dict[str, Any]] = self._build_index()
        if len(self.items) == 0:
            raise RuntimeError(f"No Azure Kinect RGB-D samples found under {self.root}")

    # -------------------------------------------------
    # Index building
    # -------------------------------------------------
    def _build_index(self) -> List[Dict[str, Any]]:
        data_root = self.root / "Azure_Kinect_data"
        if not data_root.is_dir():
            raise FileNotFoundError(f"Expected Azure_Kinect_data/ under {self.root}")

        items: List[Dict[str, Any]] = []

        for obj_dir in sorted(data_root.iterdir()):
            if not obj_dir.is_dir():
                continue
            cls_raw = obj_dir.name
            cls_name = cls_raw.lower()
            if cls_name not in self.name_to_ycb_id:
                # silently skip unknown objects; or print a warning if you like
                print(f"[AzureKinectYCBDataset] Warning: skipping unknown class folder '{cls_raw}'")
                continue
            obj_id = self.name_to_ycb_id[cls_name]

            rgbd_dir = obj_dir / "rgbddata"
            if not rgbd_dir.is_dir():
                print(f"[AzureKinectYCBDataset] Warning: no rgbddata/ under {obj_dir}, skipping.")
                continue

            # For each pose .txt, find corresponding *_color.npy and *_depth.npy
            for pose_path in sorted(rgbd_dir.glob("*.txt")):
                stem = pose_path.stem  # e.g. "banana0"
                color_npy = rgbd_dir / f"{stem}_color.npy"
                depth_npy = rgbd_dir / f"{stem}_depth.npy"
                if not (color_npy.is_file() and depth_npy.is_file()):
                    print(f"[AzureKinectYCBDataset] Incomplete triplet for {stem} under {rgbd_dir}, skipping.")
                    continue

                items.append({
                    "cls_name": cls_name,
                    "obj_id": int(obj_id),
                    "pose_txt": pose_path,
                    "color_npy": color_npy,
                    "depth_npy": depth_npy,
                })

        print(f"[AzureKinectYCBDataset] Collected {len(items)} RGB-D frames.")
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
        # Expect H x W x 3 or H x W x 4 (from cv2 / Azure SDK)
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
            # if e.g. HxWx1, squeeze
            depth_np = np.squeeze(depth_np)
        if depth_np.dtype != np.float32:
            depth_np = depth_np.astype(np.float32)

        pts = _depth_to_points(depth_np, self.K_depth, self.depth_scale)  # (N,3) in depth-camera frame

        # Align to color cam if requested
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

        # If your poses are in millimetres, uncomment this:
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
            "annos": annos,        # list of dicts (per object; here exactly 1)
            "meta": meta,
        }
