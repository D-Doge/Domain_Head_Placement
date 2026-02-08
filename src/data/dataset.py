import os, json, glob, io
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

# ---------------------------
# Utilities
# ---------------------------

def _to_tensor_image(img: Image.Image, size: Optional[Tuple[int,int]]) -> torch.Tensor:
    if size is not None:
        img = img.resize((size[1], size[0]), Image.BILINEAR)  # (W,H)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)  # H,W,3
    arr = np.ascontiguousarray(arr)  
    t = torch.tensor(arr, dtype=torch.float32)  # makes a copy; no "read-only" hazard
    t = t.permute(2, 0, 1) / 255.0
    return t

def _parse_pcd_ascii(path: str) -> torch.Tensor:
    """
    Minimal PCD ASCII parser.
    Returns torch.FloatTensor [N, C] with at least xyz (and intensity if present).
    Keeps columns in the order of 'FIELDS' when possible.
    """
    with open(path, "r") as f:
        header_lines = []
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF while reading PCD header: {path}")
            header_lines.append(line.strip())
            if line.strip().lower().startswith("data"):
                break
        header = "\n".join(header_lines)

        # Extract fields, size, type, count, width, height, points
        def _get_token(prefix: str, default=None):
            for L in header_lines:
                if L.lower().startswith(prefix):
                    return L.split(None, 1)[1]
            return default

        fields = (_get_token("fields") or _get_token("field")).split()
        types  = (_get_token("type") or "").split()
        counts = (_get_token("count") or "").split()
        width  = int((_get_token("width") or "0").split()[0])
        height = int((_get_token("height") or "1").split()[0])
        points = _get_token("points")
        if points is not None:
            points = int(points.split()[0])
        else:
            points = width * height

        # Read remaining text as ASCII matrix
        data_txt = f.read().strip()
        if not data_txt:
            return torch.zeros(0, 3)

        # Some PCDs have variable whitespace; split to floats
        vals = np.fromstring(data_txt, sep=' ')
        C = len(fields)
        if vals.size % C != 0:
            # Try newline split as fallback
            rows = [list(map(float, ln.split())) for ln in data_txt.splitlines() if ln.strip()]
            arr = np.array(rows, dtype=np.float32)
        else:
            arr = vals.reshape(-1, C).astype(np.float32)

        # Select columns for at least x,y,z,(intensity?)
        col_map = {name: i for i, name in enumerate(fields)}
        xyz_cols = [col_map.get('x'), col_map.get('y'), col_map.get('z')]
        if any(c is None for c in xyz_cols):
            raise ValueError(f"PCD at {path} lacks x/y/z fields. Found fields={fields}")

        out_cols = xyz_cols
        # common intensity aliases
        for cand in ('intensity', 'i', 'intens'):
            if cand in col_map:
                out_cols.append(col_map[cand])
                break

        out = arr[:, out_cols]
        return torch.from_numpy(out)

def _find_capture(cam_list: List[Dict[str, Any]], cam_id: str = "camera") -> Dict[str, Any]:
    # Typically there is a single capture with id "camera"
    for c in cam_list:
        if c.get("id", "") == cam_id:
            return c
    # fallback: first capture
    return cam_list[0] if cam_list else {}

def _find_pointcloud_annotation(capture: Dict[str, Any], pointcloud_sensor: str) -> Optional[Dict[str, Any]]:
    annos = capture.get("annotations", [])
    # 1) prefer exact match in filename suffix (robust to @type/id variations)
    for a in annos:
        fn = a.get("filename", "")
        if fn.endswith(f".{pointcloud_sensor}.pcd"):
            return a
    # 2) try match by id or @type containing the sensor key
    key = pointcloud_sensor.lower()
    for a in annos:
        if key in a.get("id","").lower() or key in a.get("@type","").lower():
            return a
    # 3) give up: caller may construct the path
    return None

def _extract_bboxes(capture: Dict[str, Any]) -> List[Dict[str, Any]]:
    annos = capture.get("annotations", [])
    out = []
    for a in annos:
        if a.get("@type","").endswith("BoundingBox3DAnnotation") or a.get("id","").lower().startswith("bounding box 3d"):
            for v in a.get("values", []):
                out.append({
                    "instanceId": v.get("instanceId"),
                    "labelId": v.get("labelId"),
                    "labelName": v.get("labelName"),
                    "translation": v.get("translation"),  # [x,y,z] in Unity coords
                    "size": v.get("size"),                # [sx,sy,sz]
                    "rotation": v.get("rotation"),        # [qx,qy,qz,qw]
                    "velocity": v.get("velocity"),
                    "acceleration": v.get("acceleration"),
                })
    return out

# ---------------------------
# Dataset
# ---------------------------

class UnitySoloPoseDataset(Dataset):
    """
    Loads SOLO-format sequences:
        root/
          sequence.0/
            step0.camera.png
            step0.camera.<SENSOR>.pcd
            step0.frame_data.json
          sequence.1/
            ...

    Returns per sample:
        {
          "image":  FloatTensor [3,H,W] in [0,1],
          "points": FloatTensor [N,C] (xyz[+intensity]),
          "annos":  List[dict] (translation, rotation, size, labelName, instanceId, ...)
          "meta":   dict (paths, frame/sequence indices, intrinsics, extrinsics if available)
        }
    """
    def __init__(
        self,
        root_dir: str,
        pointcloud_sensor: str,                # e.g. "MID360_PointCloud", "VLP16_PointCloud", "FOV-Grid_PointCloud"
        image_size: Optional[Tuple[int,int]] = None,  # (H,W), None = keep native
        cam_id: str = "camera",
        use_cache: bool = False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.pointcloud_sensor = pointcloud_sensor
        self.image_size = image_size
        self.cam_id = cam_id
        self.use_cache = use_cache
        self.index = self._build_index()
        self._cache: Dict[int, Dict[str, Any]] = {}

    def _build_index(self) -> List[Dict[str, Any]]:
        seq_dirs = sorted(
            d for d in glob.glob(os.path.join(self.root_dir, "sequence.*"))
            if os.path.isdir(d)
        )
        samples = []
        for seq_path in seq_dirs:
            # support multiple steps (step0, step1, …)
            json_paths = sorted(glob.glob(os.path.join(seq_path, "step*.frame_data.json")))
            for jp in json_paths:
                with open(jp, "r") as f:
                    fd = json.load(f)
                captures = fd.get("captures", [])
                cap = _find_capture(captures, self.cam_id)
                if not cap:
                    continue

                # image file
                img_name = cap.get("filename")  # e.g., "step0.camera.png"
                if not img_name:
                    # fallback: look for step*.camera.png in the folder
                    base = os.path.splitext(os.path.basename(jp))[0].split('.')[0]  # "step0"
                    candidates = glob.glob(os.path.join(seq_path, f"{base}.camera*.png"))
                    img_path = candidates[0] if candidates else None
                else:
                    img_path = os.path.join(seq_path, img_name)

                # point cloud via annotation
                anno_pc = _find_pointcloud_annotation(cap, self.pointcloud_sensor)
                if anno_pc is not None:
                    pc_name = anno_pc.get("filename")
                    pc_path = os.path.join(seq_path, pc_name)
                else:
                    # fallback construct: stepX.camera.<sensor>.pcd
                    base = os.path.splitext(os.path.basename(jp))[0].split('.')[0]  # "step0"
                    pc_name = f"{base}.camera.{self.pointcloud_sensor}.pcd"
                    pc_path = os.path.join(seq_path, pc_name)

                samples.append({
                    "sequence_dir": seq_path,
                    "frame_json": jp,
                    "image_path": img_path,
                    "pcd_path": pc_path,
                })
        if not samples:
            raise RuntimeError(f"No SOLO samples found under {self.root_dir}")
        return samples

    def __len__(self) -> int:
        return len(self.index)

    def _load_json(self, path: str) -> Dict[str, Any]:
        with open(path, "r") as f:
            return json.load(f)

    def _load_image(self, capture: Dict[str, Any], record: Dict[str, Any]) -> torch.Tensor:
        ip = record["image_path"]
        if not ip or not os.path.isfile(ip):
            raise FileNotFoundError(f"Image not found: {ip}")
        img = Image.open(ip)
        return _to_tensor_image(img, self.image_size)

    def _load_points(self, capture: Dict[str, Any], record: Dict[str, Any]) -> torch.Tensor:
        pp = record["pcd_path"]
        if not os.path.isfile(pp):
            raise FileNotFoundError(f"Point cloud not found: {pp}")
        return _parse_pcd_ascii(pp)

    def _camera_intrinsics(self, capture: Dict[str, Any]) -> Optional[List[float]]:
        # capture["matrix"] appears to be a flattened 3x3 projection-ish matrix in your example.
        mat = capture.get("matrix")
        return mat

    def _load_annos(self, capture: Dict[str, Any]) -> List[Dict[str, Any]]:
        return _extract_bboxes(capture)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        if self.use_cache and i in self._cache:
            return self._cache[i]

        rec = self.index[i]
        fd = self._load_json(rec["frame_json"])
        cap = _find_capture(fd.get("captures", []), self.cam_id)

        image = self._load_image(cap, rec)        # 3xH*W
        points = self._load_points(cap, rec)      # Nx(3|4)
        annos = self._load_annos(cap)

        sample = {
            "image": image,
            "points": points,
            "annos": annos,
            "meta": {
                "sequence_dir": rec["sequence_dir"],
                "frame_json": rec["frame_json"],
                "image_path": rec["image_path"],
                "pcd_path": rec["pcd_path"],
                "frame": fd.get("frame"),
                "sequence": fd.get("sequence"),
                "step": fd.get("step"),
                "timestamp": fd.get("timestamp"),
                "camera_intrinsics_3x3": self._camera_intrinsics(cap),  # as list (len=9) if present
                "camera_position": cap.get("position"),
                "camera_rotation_xyzw": cap.get("rotation"),
            }
        }
        if self.use_cache:
            self._cache[i] = sample
        return sample


def collate_pose(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)  # B x 3 x H x W
    points = [b["points"] for b in batch]                     # list of tensors [Ni, C]
    annos  = [b["annos"] for b in batch]                      # list per sample
    metas  = [b["meta"]  for b in batch]
    return {"images": images, "points": points, "annos": annos, "metas": metas}
