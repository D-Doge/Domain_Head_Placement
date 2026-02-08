import os, json, glob, io
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from data.dataset import UnitySoloPoseDataset

# --- NEW: multi-sensor wrapper with domain_id --------------------------------
class MultiSensorSoloDataset(torch.utils.data.Dataset):
    """
    Wrap multiple UnitySoloPoseDataset instances (each with a different pointcloud_sensor)
    and return samples with a per-sample domain_id (0..K-1).
    """
    def __init__(self, roots_and_sensors, image_size=None, cam_id="camera", use_cache=False):
        self.subsets = []
        for k, cfg in enumerate(roots_and_sensors):
            ds = UnitySoloPoseDataset(
                root_dir=cfg["root_dir"],
                pointcloud_sensor=cfg["pointcloud_sensor"],
                image_size=image_size,
                cam_id=cam_id,
                use_cache=use_cache,
            )
            self.subsets.append((k, ds))  # k = domain_id
        self.max_len = max(len(ds) for _, ds in self.subsets)

    def __len__(self):
        return self.max_len * len(self.subsets)

    def __getitem__(self, i):
        k, ds = self.subsets[i % len(self.subsets)]
        item = ds[i // len(self.subsets) % len(ds)]
        item["domain_id"] = k
        return item

# --- REPLACE collate_pose with this version (adds "domains") ------------------
def collate_pose(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    points = [b["points"] for b in batch]
    annos  = [b["annos"]  for b in batch]
    metas  = [b["meta"]   for b in batch]
    domains = torch.tensor([b.get("domain_id", 0) for b in batch], dtype=torch.long)
    return {"images": images, "points": points, "annos": annos, "metas": metas, "domains": domains}
