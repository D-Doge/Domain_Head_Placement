"""
Helpers & Losses for 6D Pose + simple target building/decoding.
---------------------------------------------------------------
- Quaternion helpers and geodesic loss
- Focal/BCE objectness, SmoothL1 translation
- Target builder from Unity-style annotations into BEV feature map cells
- Top-K decoder (heatmap -> pose picks)
"""
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn.functional as F
from models.fusion_pose_model import LidarGridSpec

# ============ Quaternion helpers ============

def normalize_quaternion(q: torch.Tensor, eps=1e-8) -> torch.Tensor:
    return q / (q.norm(dim=-1, keepdim=True) + eps)

def quat_geodesic_loss(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    q_pred = normalize_quaternion(q_pred)
    q_gt   = normalize_quaternion(q_gt)
    d = torch.abs((q_pred * q_gt).sum(dim=-1))
    return (1.0 - d**2).mean()

# ============ Objectness losses ============

def focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha=0.25, gamma=2.0):
    prob = torch.sigmoid(logits)
    pt = prob * targets + (1 - prob) * (1 - targets)
    w = alpha * targets + (1 - alpha) * (1 - targets)
    loss = -w * (1 - pt).pow(gamma) * torch.log(pt + 1e-6)
    return loss.mean()

# ============ Regression losses ============

def smooth_l1_pos_only(pred: torch.Tensor, tgt: torch.Tensor, pos_mask: torch.Tensor, beta=1.0) -> torch.Tensor:
    # pred,tgt: (B,C,H,W); pos_mask: (B,1,H,W)
    diff = (pred - tgt) * pos_mask
    absd = torch.abs(diff)
    loss = torch.where(absd < beta, 0.5 * (absd**2) / beta, absd - 0.5*beta)
    denom = pos_mask.sum() + 1e-6
    return loss.sum() / denom

# ============ Target builder ============

def build_pose_targets_from_unity(
    annos: List[Dict],
    grid: LidarGridSpec,
    h_feat: int, w_feat: int,
    stride_cells: int = 2,
    device: str = "cuda",
    num_classes: int = 1,
    class_map: Optional[Dict[str,int]] = None,
):
    """Build per-cell targets for 6D pose.
    Returns:
      obj_t:  (1, num_classes, h,w)
      pose_t: (1, 7,           h,w)  (tx,ty,tz,qx,qy,qz,qw)
    """
    obj_t  = torch.zeros(1, num_classes, h_feat, w_feat, device=device)
    pose_t = torch.zeros(1, 7,           h_feat, w_feat, device=device)

    for o in annos:
        tx, ty, tz = o["translation"]
        qx, qy, qz, qw = o["rotation"]  # Unity typically [x,y,z,w]
        # Map (tx,ty) to grid (adjust if your horizontal plane uses XZ instead of XY)
        H, W = grid.grid_size()
        gx = int((tx - grid.x_min) / grid.resolution)
        gy = int((ty - grid.y_min) / grid.resolution)
        gx //= stride_cells; gy //= stride_cells
        if 0 <= gx < w_feat and 0 <= gy < h_feat:
            cls_idx = 0 if class_map is None else class_map.get(o.get("labelName",""), 0)
            obj_t[0, cls_idx, gy, gx] = 1.0
            pose_t[0, :, gy, gx] = torch.tensor([tx,ty,tz,qx,qy,qz,qw], device=device)
    return obj_t, pose_t

# ============ Decoder (top-K picks) ============

def topk_decode(obj_logits: torch.Tensor, pose_map: torch.Tensor, K: int = 50):
    """Return top-K detections per batch from heatmap and read pose at those cells.
    Returns list of length B; each item is dict with keys: scores, xy, pose.
    """
    B, C, H, W = obj_logits.shape
    prob = torch.sigmoid(obj_logits)
    scores, idx = prob.view(B, -1).topk(K, dim=1)
    dets = []
    for b in range(B):
        inds = idx[b]
        ys = (inds // W) % H
        xs = inds % W
        poses = pose_map[b, :, ys, xs].T  # K x 7
        dets.append({
            "scores": scores[b],
            "yx": torch.stack([ys, xs], dim=1),
            "pose": poses,
        })
    return dets