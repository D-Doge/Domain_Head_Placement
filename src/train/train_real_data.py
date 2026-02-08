"""
train_ffb6d.py
--------------
FFB6D-style training + per-epoch evaluation (logged to TensorBoard).

- Single-sensor or multi-sensor (true per-sample domain labels) training
- Optional GRL + Domain heads at flexible locations
- AMP, grad accumulation, checkpoints
- AFTER EACH EPOCH: evaluate on one or more eval datasets (like eval1.py)
  and log metrics under runs:  logs/ffb6d_style/<run>/eval/<dataset_name>/

Examples
--------
python train_ffb6d_multi_gpu_real_data_no_eval.py \
  --ycbv-root /data_private/data/YCB-Video \
  --ycbev-root /data_private/data/YCB_ev \
  --azure-root /data_private/data/azure_kinect_data/Azure_Kinect_data \
  --realsense-root /data_private/data/real_sense_data \
  --multi \
  --epochs 30 \
  --batch 24 \
  --workers 4 \
  --eval-batch 8 \
  --eval-workers 4 \
  --run-name ycb_real_with_azure_rs_eval

"""

import os, math, time, argparse, json
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import random

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

# ===== Your datasets & helpers (same signatures as in your repo) =====
from data.dataset import UnitySoloPoseDataset, collate_pose
from data.dataset_domain_head import MultiSensorSoloDataset as MultiDS, collate_pose as collate_pose_domain
from data.ycb_video_dataset import YCBVideoDataset
from data.ycb_ev_dataset import YCBEvDataset
from data.domain_mix_dataset import InterleaveDomains
from data.azure_kinect_dataset import AzureKinectYCBDataset
from data.realsense_ycb_dataset import RealSenseYCBDataset

from utils.helpers_and_losses import (
    focal_loss_with_logits,
    smooth_l1_pos_only,
    quat_geodesic_loss,
    build_pose_targets_from_unity,
)

# ===== Import your FFB6D-style model =====
from models.ffb6d_style_model import FFB6DStyleFusion


# -------------------------
# Lidar grid spec (BEV / target grid)
# -------------------------
class LidarGridSpec:
    def __init__(self, x_min, x_max, y_min, y_max, z_min, z_max, resolution):
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.z_min, self.z_max = z_min, z_max
        self.resolution = resolution
        # derived
        self.H = int((self.y_max - self.y_min) / self.resolution)
        self.W = int((self.x_max - self.x_min) / self.resolution)
    def grid_size(self):
        return self.H, self.W
    def as_dict(self):
        return {
            "x_min": self.x_min, "x_max": self.x_max,
            "y_min": self.y_min, "y_max": self.y_max,
            "z_min": self.z_min, "z_max": self.z_max,
            "H": self.H, "W": self.W, "resolution": self.resolution
        }

# -------------------------
# Utilities
# -------------------------
def grad_global_norm(parameters) -> float:
    s = 0.0
    for p in parameters:
        if p.grad is not None:
            g = p.grad.data
            s += float(torch.sum(g*g))
    return math.sqrt(s)

def _robust_stats(vals: List[float]) -> Tuple[float,float,float]:
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    import numpy as np
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(np.median(arr)), float(arr.std())

@torch.no_grad()
def _collect_auroc(labels: torch.Tensor, logits: torch.Tensor) -> Optional[float]:
    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        return None
    y = labels.detach().float().cpu().numpy().ravel()
    s = logits.detach().float().cpu().numpy().ravel()
    if len(set(y.tolist())) < 2:
        return None
    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return None

# -------------------------
# Evaluation (epoch-level), mirrors eval1.py
# -------------------------
def _is_dist():
    return dist.is_available() and dist.is_initialized()

def _is_main():
    return (not _is_dist()) or (dist.get_rank() == 0)


def _gather_1d_variable_length(vec: torch.Tensor, dst: int = 0):
    """
    Gather a 1D float tensor of arbitrary length from all ranks to 'dst'.
    Returns: concatenated CPU tensor on dst, None on others.
    """
    assert vec.dim() == 1
    device = vec.device
    length = torch.tensor([vec.numel()], device=device, dtype=torch.int64)
    if _is_dist():
        lengths = [torch.zeros_like(length) for _ in range(dist.get_world_size())]
        dist.all_gather(lengths, length)
        lengths = [int(l.item()) for l in lengths]
        maxlen = max(lengths)

        # pad to maxlen
        pad = maxlen - vec.numel()
        if pad > 0:
            vec = torch.nn.functional.pad(vec, (0, pad))

        # gather padded tensors
        gather_bufs = [torch.empty(maxlen, device=device, dtype=vec.dtype)
                       for _ in range(dist.get_world_size())]
        dist.all_gather(gather_bufs, vec)

        if _is_main():
            outs = []
            for t, L in zip(gather_bufs, lengths):
                if L > 0:
                    outs.append(t[:L].detach().cpu())
            if len(outs) == 0:
                return torch.empty(0, dtype=vec.dtype)
            return torch.cat(outs, dim=0)
        else:
            return None
    else:
        return vec.detach().cpu()

@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    grid: LidarGridSpec,
    dl: torch.utils.data.DataLoader,
    device: str,
    writer: Optional[SummaryWriter],
    dataset_name: str,
    use_amp: bool = True,
    global_epoch: int = 0,
    *,
    # ---- new, optional knobs (safe defaults) ----
    auroc_bins: int = 1024,             # histogram bins for AUROC (approx, very close to exact)
    max_error_samples: int = 20000,     # per-rank cap for pose error sampling
    rank0_subset_batches: Optional[int] = None  # if set, only rank0 evaluates up to N batches; others skip
) -> Dict[str, float]:

    def _all_reduce_sum_(t: torch.Tensor):
        if _is_dist():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)

    def _bcast_(t: torch.Tensor, src: int = 0):
        if _is_dist():
            dist.broadcast(t, src=src)

    def _reservoir_extend(buf: List[float], vals: torch.Tensor, cap: int):
        """Fast-enough reservoir sampler: fill, then random replace."""
        if vals.numel() == 0 or cap <= 0:
            return
        v = vals.detach().float().cpu().tolist()
        need = cap - len(buf)
        if need > 0:
            take = v[:need]
            buf.extend(take)
            v = v[need:]
        # replace with probability cap / (seen_so_far)
        seen = len(buf)
        for i, x in enumerate(v):
            seen += 1
            j = random.randint(1, seen)  # 1..seen
            if j <= cap:
                buf[j-1] = x

    model.eval()

    # Rank-0-only short-circuit (optional fallback)
    rank0_only = (rank0_subset_batches is not None)
    if rank0_only and not _is_main():
        # Do nothing on non-main ranks; we’ll receive scalars via broadcast.
        nb_local = torch.tensor([0], device=device, dtype=torch.int64)
        # placeholders
        loss_total_sum = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_obj_sum   = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_t_sum     = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_q_sum     = torch.tensor([0.0], device=device, dtype=torch.float64)
    else:
        nb_local = torch.tensor([0], device=device, dtype=torch.int64)
        loss_total_sum = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_obj_sum   = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_t_sum     = torch.tensor([0.0], device=device, dtype=torch.float64)
        loss_q_sum     = torch.tensor([0.0], device=device, dtype=torch.float64)

    # AUROC histograms (memory-light)
    pos_hist = torch.zeros(auroc_bins, device=device, dtype=torch.float64)
    neg_hist = torch.zeros(auroc_bins, device=device, dtype=torch.float64)

    # Pose error bounded samples
    trans_err_buf: List[float] = []
    rot_err_buf:   List[float] = []

    # ----------------- iterate -----------------
    for it, batch in enumerate(dl):
        if rank0_only and not _is_main():
            break
        if rank0_only and _is_main() and (rank0_subset_batches is not None) and (it >= rank0_subset_batches):
            break

        images = batch["images"].to(device, non_blocking=True)
        points = [p.to(device, non_blocking=True) for p in batch["points"]]
        annos_list = batch["annos"]

        out_probe = model(images, points, domain_lambda=0.0, proj_matrices=None)
        Hf, Wf = out_probe["obj_logits"].shape[-2:]

        # --- NEW: derive a stride_cells that matches grid -> feature map ---
        H_grid, W_grid = grid.grid_size()
        stride_cells_eff = max(1, round(H_grid / max(1, Hf)))
        # (Optional debug print)
        if global_epoch == 0 and it == 0 and _is_main():
            print(f"[DEBUG stride] grid H,W={H_grid},{W_grid} feat Hf,Wf={Hf},{Wf} -> stride_cells_eff={stride_cells_eff}")

        obj_targets = []
        pose_targets = []
        for b in range(len(points)):
            obj_t_b, pose_t_b = build_pose_targets_from_unity(
                annos_list[b],
                grid,
                Hf,
                Wf,
                stride_cells=stride_cells_eff,  # <--- use effective stride
                device=device,
            )
            obj_targets.append(obj_t_b)
            pose_targets.append(pose_t_b)
        obj_t = torch.cat(obj_targets, dim=0)
        pose_t = torch.cat(pose_targets, dim=0)

        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use_amp):
            out = model(images, points, domain_lambda=0.0, proj_matrices=None)
            obj_logits = out["obj_logits"]
            pose_map   = out["pose_map"]

            loss_obj = focal_loss_with_logits(obj_logits, obj_t)
            pos = (obj_t.max(dim=1, keepdim=True).values > 0.5).float()
            loss_t = smooth_l1_pos_only(pose_map[:,0:3], pose_t[:,0:3], pos)

            idx = pos.squeeze(1).bool().nonzero(as_tuple=False)
            if idx.numel() == 0:
                loss_q = torch.tensor(0.0, device=device)
            else:
                pred_q = pose_map[:,3:7].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]]
                tgt_q  =  pose_t[:,3:7].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]]
                loss_q = quat_geodesic_loss(pred_q, tgt_q)

            loss = loss_obj + loss_t + loss_q

        # accumulate losses as sums
        nb_local += 1
        loss_total_sum += loss.detach().double()
        loss_obj_sum   += loss_obj.detach().double()
        loss_t_sum     += loss_t.detach().double()
        loss_q_sum     += loss_q.detach().double()

        # pose errors on positives (bounded)
        if idx.numel() > 0:
            pred_t = pose_map[:,0:3].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]]
            tgt_t  = pose_t[:,0:3].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]]
            te = torch.linalg.norm(pred_t - tgt_t, dim=-1)
            _reservoir_extend(trans_err_buf, te, max_error_samples)

            q1 = torch.nn.functional.normalize(pose_map[:,3:7].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]], dim=-1)
            q2 = torch.nn.functional.normalize(pose_t[:,3:7].permute(0,2,3,1)[idx[:,0], idx[:,1], idx[:,2]], dim=-1)
            cos = torch.abs((q1*q2).sum(dim=-1)).clamp(-1+1e-7, 1-1e-7)
            ang = 2.0 * torch.arccos(cos) * (180.0 / math.pi)
            _reservoir_extend(rot_err_buf, ang, max_error_samples)

        # AUROC histograms (scores in [0,1])
        scores = torch.sigmoid(obj_logits.max(dim=1).values).reshape(-1)
        labels = (obj_t.max(dim=1).values > 0.5).float().reshape(-1)
        bins = torch.clamp((scores * auroc_bins).long(), 0, auroc_bins - 1)
        if labels.numel() > 0:
            pos_idx = bins[labels == 1]
            neg_idx = bins[labels == 0]
            if pos_idx.numel() > 0:
                pos_hist.scatter_add_(0, pos_idx, torch.ones_like(pos_idx, dtype=torch.float64))
            if neg_idx.numel() > 0:
                neg_hist.scatter_add_(0, neg_idx, torch.ones_like(neg_idx, dtype=torch.float64))

    # ---------- aggregate ----------
    # Losses: exact (sum across ranks / total batches)
    if not rank0_only:
        _all_reduce_sum_(nb_local)
        _all_reduce_sum_(loss_total_sum)
        _all_reduce_sum_(loss_obj_sum)
        _all_reduce_sum_(loss_t_sum)
        _all_reduce_sum_(loss_q_sum)
    # else: rank-0 only path — leave as-is

    tot_batches = max(1, int(nb_local.item()))
    losses = {
        "loss_total": float(loss_total_sum.item()) / tot_batches,
        "loss_obj":   float(loss_obj_sum.item())   / tot_batches,
        "loss_t":     float(loss_t_sum.item())     / tot_batches,
        "loss_q":     float(loss_q_sum.item())     / tot_batches,
    }

    # AUROC: histogram all-reduce (memory-light)
    if not rank0_only:
        _all_reduce_sum_(pos_hist); _all_reduce_sum_(neg_hist)

    # Compute AUC from histograms (flip for high->low threshold)
    tp = torch.cumsum(pos_hist.flip(0), dim=0)
    fp = torch.cumsum(neg_hist.flip(0), dim=0)
    P = pos_hist.sum().clamp(min=1.0)
    N = neg_hist.sum().clamp(min=1.0)
    tpr = tp / P
    fpr = fp / N
    # include endpoints (0,0) and (1,1) for robust trapezoid
    z = torch.tensor([0.0], device=device)
    o = torch.tensor([1.0], device=device)
    fpr_ext = torch.cat([z, fpr, o])
    tpr_ext = torch.cat([z, tpr, o])
    auroc_val = float(torch.trapz(tpr_ext, fpr_ext).item())

    # Pose stats: compute on local samples; then reduce/broadcast scalars
    def _robust_stats_list(xs: List[float]):
        if len(xs) == 0:
            return 0.0, 0.0, 0.0, 0
        import numpy as _np
        a = _np.array(xs, dtype=_np.float64)
        mean = float(a.mean())
        med  = float(_np.median(a))
        std  = float(a.std(ddof=0))
        return mean, med, std, int(a.size)

    t_mean_l, t_med_l, t_std_l, t_cnt_l = _robust_stats_list(trans_err_buf)
    r_mean_l, r_med_l, r_std_l, r_cnt_l = _robust_stats_list(rot_err_buf)

    # all-reduce counts and weighted means/std via sums (approx; medians are from local samples)
    # To keep it simple & stable: gather medians via rank-0 sample only (already representative with cap)
    # Aggregate means via sum of sums / sum of counts:
    t_sum_l = torch.tensor([t_mean_l * max(1, t_cnt_l)], device=device, dtype=torch.float64)
    r_sum_l = torch.tensor([r_mean_l * max(1, r_cnt_l)], device=device, dtype=torch.float64)
    t_cnt_t = torch.tensor([t_cnt_l], device=device, dtype=torch.float64)
    r_cnt_t = torch.tensor([r_cnt_l], device=device, dtype=torch.float64)

    if not rank0_only:
        _all_reduce_sum_(t_sum_l); _all_reduce_sum_(r_sum_l)
        _all_reduce_sum_(t_cnt_t); _all_reduce_sum_(r_cnt_t)

    t_mean_g = float((t_sum_l / t_cnt_t.clamp(min=1.0)).item()) if t_cnt_t.item() > 0 else 0.0
    r_mean_g = float((r_sum_l / r_cnt_t.clamp(min=1.0)).item()) if r_cnt_t.item() > 0 else 0.0

    # For medians/stds, use rank-0’s bounded sample (good approximation and stable)
    if not _is_main():
        med_std = torch.zeros(4, device=device, dtype=torch.float64)
    else:
        med_std = torch.tensor([t_med_l, t_std_l, r_med_l, r_std_l], device=device, dtype=torch.float64)
    _bcast_(med_std, src=0)
    t_med_g, t_std_g, r_med_g, r_std_g = [float(x) for x in med_std.tolist()]

    # ---------- logging (rank0 only) ----------
    if writer is not None and _is_main():
        prefix = f"eval/{dataset_name}"
        writer.add_scalar(f"{prefix}/loss_total", losses["loss_total"], global_epoch)
        writer.add_scalar(f"{prefix}/loss_obj",   losses["loss_obj"],   global_epoch)
        writer.add_scalar(f"{prefix}/loss_t",     losses["loss_t"],     global_epoch)
        writer.add_scalar(f"{prefix}/loss_q",     losses["loss_q"],     global_epoch)
        writer.add_scalar(f"{prefix}/trans_err_mean_m",   t_mean_g, global_epoch)
        writer.add_scalar(f"{prefix}/trans_err_median_m", t_med_g,  global_epoch)
        writer.add_scalar(f"{prefix}/rot_err_mean_deg",   r_mean_g, global_epoch)
        writer.add_scalar(f"{prefix}/rot_err_median_deg", r_med_g,  global_epoch)
        writer.add_scalar(f"{prefix}/obj_auroc", auroc_val, global_epoch)

    results = {
        **losses,
        "trans_err_mean_m": t_mean_g,
        "trans_err_median_m": t_med_g,
        "trans_err_std_m": t_std_g,
        "rot_err_mean_deg": r_mean_g,
        "rot_err_median_deg": r_med_g,
        "rot_err_std_deg": r_std_g,
        "obj_auroc": auroc_val,
        "n_batches": int(nb_local.item()),
        "n_pos_cells": int(max(0, int(t_cnt_t.item()))),
    }
    return results



# -------------------------
# Training (one epoch)
# -------------------------
def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    grid: LidarGridSpec,
    device: str,
    writer: Optional[SummaryWriter],
    *,
    use_amp: bool,
    accum_steps: int,
    global_step_start: int,
    domain_lambda_base: float,
    warmup_steps: int,
    log_grads: bool,
    is_multi_domain: bool
):
    model.train()
    avg = {"loss":0.0, "obj":0.0, "t":0.0, "q":0.0, "dom":0.0}
    n = 0
    global_step = global_step_start

    scaler = torch.amp.GradScaler(enabled=use_amp, device=device if device.startswith("cuda") else "cpu")
    optimizer.zero_grad(set_to_none=True)

    Hf = Wf = None
    stride_cells_eff = None


    for it, batch in enumerate(loader):
        images = batch["images"].to(device, non_blocking=True)
        points = [p.to(device, non_blocking=True) for p in batch["points"]]
        annos_list = batch["annos"]

        # Compute feature map size + stride only once
        if Hf is None:
            with torch.no_grad():
                out_probe = model(images, points, domain_lambda=0.0, proj_matrices=None)
                Hf, Wf = out_probe["obj_logits"].shape[-2:]

            H_grid, W_grid = grid.grid_size()
            stride_cells_eff = max(1, round(H_grid / max(1, Hf)))

            #if _is_main():
            #    print(
            #        f"[DEBUG stride] grid H,W={H_grid},{W_grid} "
            #        f"feat Hf,Wf={Hf},{Wf} -> stride_cells_eff={stride_cells_eff}"
            #    )

        obj_targets = []
        pose_targets = []
        for b in range(len(points)):
            obj_t_b, pose_t_b = build_pose_targets_from_unity(
                annos_list[b],
                grid,
                Hf,
                Wf,
                stride_cells=stride_cells_eff,  # <--- effective stride
                device=device,
            )
            obj_targets.append(obj_t_b)
            pose_targets.append(pose_t_b)

        obj_t = torch.cat(obj_targets, dim=0)
        pose_t = torch.cat(pose_targets, dim=0)


        # GRL warmup
        ramp = min(1.0, float(global_step + 1) / float(max(1, warmup_steps))) if warmup_steps > 0 else 1.0
        domain_lambda_eff = domain_lambda_base * ramp

        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=use_amp):
            out = model(images, points, domain_lambda=domain_lambda_eff, proj_matrices=None)
            obj_logits, pose_map = out["obj_logits"], out["pose_map"]

            loss_obj = focal_loss_with_logits(obj_logits, obj_t)
            pos = (obj_t.max(dim=1, keepdim=True).values > 0.5).float()
            loss_t = smooth_l1_pos_only(pose_map[:, 0:3], pose_t[:, 0:3], pos)

            idx = pos.squeeze(1).bool().nonzero(as_tuple=False)
            if idx.numel() == 0:
                loss_q = torch.tensor(0.0, device=device)
            else:
                pred_q = pose_map[:, 3:7].permute(0, 2, 3, 1)[idx[:, 0], idx[:, 1], idx[:, 2]]
                tgt_q  =  pose_t[:, 3:7].permute(0, 2, 3, 1)[idx[:, 0], idx[:, 1], idx[:, 2]]
                loss_q = quat_geodesic_loss(pred_q, tgt_q)

            loss = loss_obj + loss_t + loss_q

            # Domain losses (sum all heads)
            loss_dom = None
            if is_multi_domain and domain_lambda_eff > 0.0:
                dom_keys = [k for k in out.keys() if k.startswith("domain_logits_")]
                if dom_keys:
                    dom_labels = batch["domains"].to(device, non_blocking=True)
                    ce = 0.0
                    for k in dom_keys:
                        ce = ce + torch.nn.functional.cross_entropy(out[k], dom_labels)
                    loss = loss + ce
                    loss_dom = ce

        loss_to_backprop = loss / max(1, accum_steps)
        scaler.scale(loss_to_backprop).backward()
        step_now = ((it + 1) % max(1, accum_steps) == 0)
        grad_norm = None
        if step_now:
            scaler.unscale_(optimizer)
            if log_grads:
                #scaler.unscale_(optimizer)
                #grad_norm = grad_global_norm(model.parameters())
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # logs
        if writer is not None:
            writer.add_scalar("train_step/loss_total", float(loss.item()), global_step)
            writer.add_scalar("train_step/loss_obj", float(loss_obj.item()), global_step)
            writer.add_scalar("train_step/loss_t", float(loss_t.item()), global_step)
            writer.add_scalar("train_step/loss_q", float(loss_q.item()), global_step)
            writer.add_scalar("train_step/domain_lambda_eff", float(domain_lambda_eff), global_step)
            if loss_dom is not None:
                writer.add_scalar("train_step/loss_domain", float(loss_dom.item()), global_step)
            lr = optimizer.param_groups[0].get("lr", None)
            if lr is not None:
                writer.add_scalar("opt/lr", lr, global_step)
            if grad_norm is not None:
                writer.add_scalar("opt/grad_global_norm", grad_norm, global_step)

        avg["loss"] += float(loss.item())
        avg["obj"]  += float(loss_obj.item())
        avg["t"]    += float(loss_t.item())
        avg["q"]    += float(loss_q.item())
        if loss_dom is not None:
            avg["dom"] += float(loss_dom.item())
        n += 1
        global_step += 1

    for k in avg: avg[k] /= max(1, n)
    return avg, global_step


# -------------------------
# CLI / Main
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    # Data (train)
    p.add_argument("--data-root", type=str, default=r"E:\data\unity_syn_data\train1")
    p.add_argument("--sensor", type=str, default="FOV-Grid_PointCloud")
    p.add_argument("--multi", action="store_true",
                   help="Use multi-sensor dataset with domain labels.")
    p.add_argument("--roots-and-sensors", type=str, default="",
                   help="For --multi: semicolon-separated 'root:sensor' pairs.")
    # Real RGB-D eval (Azure Kinect / RealSense)
    p.add_argument("--azure-root", type=str, default="",
                   help="Root folder of Azure Kinect YCB RGB-D data (banana/.../rgbddata).")
    p.add_argument("--realsense-root", type=str, default="",
                   help="Root folder of RealSense YCB RGB-D data (banana/.../rgbddata).")

    # Data (eval after each epoch)
    p.add_argument("--eval-roots-and-sensors", type=str, default="",
                   help=("Semicolon-separated eval roots; for each root, you can list multiple sensors with '|'. "
                         "Example: 'E:/data/eval1:FOV-Grid_PointCloud|FOV-Radom_PointCloud|MID70_PointCloud'"))
    p.add_argument("--eval-batch", type=int, default=6)
    p.add_argument("--eval-workers", type=int, default=6)
    p.add_argument("--eval-amp", action="store_true", help="Use AMP during evaluation.")
    # Train hparams
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--accum", type=int, default=1, help="Grad accumulation.")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--log-grad-norms", action="store_true")
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--run-name", type=str, default="",
               help="Optional custom name added to the run directory (e.g., domain_head_fusion1)")

    # Domain settings
    p.add_argument("--use-domain", action="store_true")
    p.add_argument("--domain-layers", type=str, default="",
                   help="Comma list from {img_enc,pc_enc,fusion1,fusion2}")
    p.add_argument("--domain-lambda", type=float, default=0.0)
    p.add_argument("--warmup-frac", type=float, default=0.2)
    # DDP
    p.add_argument("--ddp", action="store_true", help="Use torch DistributedDataParallel")
    # Grid
    # p.add_argument("--x-min", type=float, default=-3.610)
    # p.add_argument("--x-max", type=float, default=3.617)
    # p.add_argument("--y-min", type=float, default=-1.808)
    # p.add_argument("--y-max", type=float, default=3.914)
    # p.add_argument("--z-min", type=float, default=-4.365)
    # p.add_argument("--z-max", type=float, default=5.288)
    # p.add_argument("--res", type=float, default=0.01)
    
    # Grid (real-data tuned)
    p.add_argument("--x-min", type=float, default=-2.650)
    p.add_argument("--x-max", type=float, default= 3.950)
    p.add_argument("--y-min", type=float, default=-2.600)
    p.add_argument("--y-max", type=float, default= 0.850)
    p.add_argument("--z-min", type=float, default= 0.450)
    p.add_argument("--z-max", type=float, default= 6.400)
    p.add_argument("--res",   type=float, default=0.015)  # or 0.020 for speed


    # Resume / Checkpoint
    p.add_argument("--resume", type=str, default="",
                   help="Path to a checkpoint .pt (best.pt or checkpoint_epoch_XX.pt) to resume from.")
    p.add_argument("--resume-strict", dest="resume_strict", action="store_true", default=True,
                   help="Strict state_dict loading for resume (default: True).")
    p.add_argument("--no-resume-strict", dest="resume_strict", action="store_false")
    p.add_argument("--resume-no-optim", action="store_true",
                   help="Do not load optimizer state (e.g., when changing LR).")
    # Epoch semantics: --epochs is ADDITIONAL epochs to run after the checkpoint's epoch.
    # (So if ckpt was at epoch 12 and --epochs 10, we run epochs 13..22.)

    # Real-data roots
    p.add_argument("--ycbv-root", type=str, default="",
                   help="Root of YCB-Video dataset (folder that contains 'data/').")
    p.add_argument("--ycbev-root", type=str, default="",
                   help="Root of YCB-Ev dataset (folder that contains calib_realsense.json)")

    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()



def _parse_eval_sets(spec: str) -> List[Dict[str, str]]:
    """
    Parse --eval-roots-and-sensors string into a flat list of {name, root_dir, sensor}.
    Format supports multiple roots; each root can list multiple sensors separated by '|'.
    Example:
      "E:/data/eval1:FOV-Grid_PointCloud|FOV-Radom_PointCloud|MID70_PointCloud;E:/data/eval2:MID70_PointCloud"
    """
    out = []
    if not spec.strip():
        return out
    for block in spec.split(";"):
        block = block.strip()
        if not block: continue
        if ":" not in block:
            # single sensor fallback?
            out.append({"name": os.path.basename(block), "root_dir": block, "sensor": ""})
            continue
        root, sensors_str = block.split(":", 1)
        sensors = [s.strip() for s in sensors_str.split("|") if s.strip()]
        for s in sensors:
            out.append({
                "name": f"{os.path.basename(root)}_{s}",
                "root_dir": root,
                "sensor": s
            })
    return out

def _clean_state_dict(m):
    # Works for both DDP-wrapped and vanilla models
    return m.module.state_dict() if hasattr(m, "module") else m.state_dict()

def _load_into_model(model: torch.nn.Module, state: dict, strict: bool = True):
    """Load a state_dict into a (possibly DDP-wrapped) model safely."""
    target = model.module if hasattr(model, "module") else model
    missing, unexpected = target.load_state_dict(state, strict=strict)
    # In strict=False, PyTorch returns empty lists; in strict=True it raises. Here we just log.
    return missing, unexpected

class DummyWriter:
    def add_scalar(self, *a, **k): pass
    def add_hparams(self, *a, **k): pass
    def add_text(self, *a, **k): pass
    def close(self): pass

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # DDP setup
    is_ddp = args.ddp and torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if is_ddp:
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank, timeout=timedelta(hours=10))
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    is_main = (rank == 0) if is_ddp else True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # Log dir
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    mode_suffix = "_MULTI" if args.multi else "_SINGLE"
    custom_suffix = f"_{args.run_name}" if args.run_name else ""
    run_name = f"{timestamp}{mode_suffix}{custom_suffix}"

    if args.use_domain: run_name += "_DA"
    log_dir = os.path.join("logs", "ffb6d_style", run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir, flush_secs=5) if is_main else DummyWriter()
    if is_main:
        print("TensorBoard:", os.path.abspath(log_dir))

    # Grid spec
    grid = LidarGridSpec(
        x_min=args.x_min, x_max=args.x_max,
        y_min=args.y_min, y_max=args.y_max,
        z_min=args.z_min, z_max=args.z_max,
        resolution=args.res
    )

    # Domain layers
    domain_layers = [s.strip() for s in args.domain_layers.split(",") if s.strip()] if args.use_domain else []

    # Model
    model = FFB6DStyleFusion(
        grid_spec=grid.as_dict(),
        num_classes=args.num_classes,
        use_domain=args.use_domain,
        domain_layers=domain_layers
    ).to(device)

    #model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    if is_ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True, broadcast_buffers=False)

    # Optimizer
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # -------- Resume from checkpoint (before data for grid checks; finalize after DL for steps) --------
    start_epoch = 0
    best_loss = float("inf")
    resumed = False
    if args.resume:
        if is_main:
            print(f"[Resume] Loading checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        # Warn if grid differs
        if "grid" in ckpt:
            gck = ckpt["grid"]
            # Compare basic keys if available
            def _gs(d): return (d.get("x_min"), d.get("x_max"), d.get("y_min"), d.get("y_max"), d.get("resolution"))
            try:
                if _gs(gck) != _gs(grid.as_dict()):
                    if is_main:
                        print("[Resume][WARN] Grid in ckpt differs from current args. Proceeding anyway.")
            except Exception:
                pass
        # Load model
        _load_into_model(model, ckpt["model_state"], strict=args.resume_strict)
        # Load optimizer (optional)
        if (not args.resume_no_optim) and ("optimizer_state" in ckpt):
            try:
                optim.load_state_dict(ckpt["optimizer_state"])
            except Exception as e:
                if is_main:
                    print(f"[Resume][WARN] Failed to load optimizer state: {e}. Continuing without it.")
        # Epoch / metrics
        start_epoch = int(ckpt.get("epoch", 0))
        best_loss = float(ckpt.get("metrics", {}).get("loss", float("inf")))
        resumed = True

    # Train dataset/loader
     # ---------------- Train dataset / loader ----------------
    # Case 1: real YCB datasets specified -> use them (as domains) via InterleaveDomains
    common_image_size = (480, 640) 
    if args.ycbv_root or args.ycbev_root:
        datasets = []

        if args.ycbv_root:
            ds_ycbv = YCBVideoDataset(
                root=args.ycbv_root,
                image_size=common_image_size,
                max_points=40000,        # adjust if needed
                domain_id=0              # explicit domain_id for domain heads
            )
            datasets.append(ds_ycbv)

        if args.ycbev_root:
            ds_ycbev = YCBEvDataset(
                root=args.ycbev_root,
                image_size=common_image_size,
                depth_scale=0.001,       # matches loader default
                align_to_color=True,
                max_points=40000         # adjust if needed
            )
            datasets.append(ds_ycbev)

        if len(datasets) == 1:
            # Just one real dataset -> still wrap in InterleaveDomains
            ds = InterleaveDomains(datasets[0])
        else:
            # Mix YCB-Video + YCB-Ev as domains
            ds = InterleaveDomains(*datasets)

        # For YCB mix we ALWAYS want domain labels -> use collate_pose_domain
        train_sampler = DistributedSampler(ds, shuffle=True, drop_last=True) if is_ddp else None
        dl = DataLoader(
            ds,
            batch_size=args.batch,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.workers,
            collate_fn=collate_pose_domain,
            pin_memory=True,
            persistent_workers=(args.workers > 0)
        )

        # Treat this as "multi-domain" training in the loss:
        is_multi_domain = True
    writer.add_scalar("data/num_train_samples", len(ds), 0)

    # ---- Eval datasets / loader configs ----
    eval_cfgs = _parse_eval_sets(args.eval_roots_and_sensors)
    eval_loaders = []

    # Extra eval datasets: Azure Kinect / RealSense real RGB-D YCB
    extra_eval_loaders: List[Tuple[str, DataLoader]] = []

    if args.azure_root:
        azure_ds = AzureKinectYCBDataset(
            root=args.azure_root,
            image_size=common_image_size,   # (H,W) = (480,640) as in your training
            max_points=40000,     # same cap as training
            depth_scale=0.001,              # you verified this scale in the grid test
        )
        azure_sampler = DistributedSampler(azure_ds, shuffle=False, drop_last=False) if is_ddp else None
        azure_dl = DataLoader(
            azure_ds,
            batch_size=args.eval_batch,
            shuffle=(azure_sampler is None),
            sampler=azure_sampler,
            num_workers=args.eval_workers,
            pin_memory=True,
            collate_fn=collate_pose,        # same API as Unity/YCB
        )
        extra_eval_loaders.append(("AzureKinectYCB", azure_dl))

    if args.realsense_root:
        rs_ds = RealSenseYCBDataset(
            root=args.realsense_root,
            image_size=common_image_size,
            max_points=40000,
            depth_scale=0.001,              # also fixed in your grid test
        )
        rs_sampler = DistributedSampler(rs_ds, shuffle=False, drop_last=False) if is_ddp else None
        rs_dl = DataLoader(
            rs_ds,
            batch_size=args.eval_batch,
            shuffle=(rs_sampler is None),
            sampler=rs_sampler,
            num_workers=args.eval_workers,
            pin_memory=True,
            collate_fn=collate_pose,
        )
        extra_eval_loaders.append(("RealSenseYCB", rs_dl))


    # Log once on rank0 only
    if is_main:
        writer.add_scalar("data/num_eval_sets", len(eval_cfgs), 0)


    # ---------- Continuous-run warm-up / step bookkeeping ----------
    steps_per_epoch = len(dl)

    # If you loaded a checkpoint earlier, you should already have:
    #   start_epoch = int(ckpt.get("epoch", 0))
    # Otherwise (fresh run), start_epoch = 0
    global_step = steps_per_epoch * start_epoch

    # Treat this resume as a continuation of the same long run:
    # total_epochs_planned = (epochs completed) + (epochs remaining you pass now)
    total_epochs_planned = start_epoch + args.epochs
    total_steps_target = steps_per_epoch * total_epochs_planned

    # Warm-up should be a fraction of the *full continuous run* (past + remaining).
    # This way, if you resume during warm-up, it continues; if you resume after,
    # warm-up is already finished and λ stays at its max.
    warmup_steps = int(args.warmup_frac * total_steps_target) if args.use_domain else 0

    if is_main:
        print(f"[GRL] cumulative warm-up:"
            f" steps_per_epoch={steps_per_epoch}, start_epoch={start_epoch}, "
            f"total_epochs_planned={total_epochs_planned}, "
            f"global_step_start={global_step}, warmup_steps={warmup_steps}, "
            f"total_steps_target={total_steps_target}")
    # ---------- end continuous-run warm-up block ----------


    # Train
    if not resumed:
        best_loss = float("inf")
        global_step = 0
        start_epoch = 0

    # Training will run epochs (start_epoch+1) .. (start_epoch+args.epochs)
    end_epoch = start_epoch + args.epochs
    for epoch in range(start_epoch + 1, end_epoch + 1):
        if is_ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        t0 = time.time()
        logs, global_step = train_one_epoch(
            model=model, optimizer=optim, loader=dl, grid=grid, device=device, writer=writer,
            use_amp=args.use_amp, accum_steps=args.accum, global_step_start=global_step,
            domain_lambda_base=(args.domain_lambda if args.use_domain else 0.0),
            warmup_steps=warmup_steps, log_grads=args.log_grad_norms,
            is_multi_domain=is_multi_domain
        )
        dt = time.time() - t0

        print(f"Epoch {epoch:02d} | loss={logs['loss']:.4f} obj={logs['obj']:.4f} "
              f"t={logs['t']:.4f} q={logs['q']:.4f} dom={logs['dom']:.4f} | {dt:.1f}s")
        # Epoch logs
        writer.add_scalar("train_epoch/loss_total", logs["loss"], epoch)
        writer.add_scalar("train_epoch/loss_obj",   logs["obj"],  epoch)
        writer.add_scalar("train_epoch/loss_t",     logs["t"],    epoch)
        writer.add_scalar("train_epoch/loss_q",     logs["q"],    epoch)
        writer.add_scalar("time/epoch_seconds",     dt,           epoch)
        if args.use_domain:
            writer.add_scalar("train_epoch/loss_domain", logs["dom"], epoch)

        # Wait for GPUS to finish training before eval
        torch.cuda.synchronize()
        # make ALL ranks wait here so nobody starts eval early
        if is_ddp:
            torch.distributed.barrier()

        if is_ddp:
            for _, edl in eval_loaders:
                if hasattr(edl.sampler, "set_epoch"):
                    edl.sampler.set_epoch(epoch)

        # ------ Per-epoch EVALUATION ------
        eval_summ = {}
        if len(eval_cfgs) > 0:
            print(f"[Eval] epoch {epoch} on {len(eval_cfgs)} eval set(s)...")

            # (optional) make sure everyone finished training
            torch.cuda.synchronize()
            if is_ddp:
                torch.distributed.barrier()

            model.eval()
            with torch.inference_mode():
                for cfg in eval_cfgs:
                    # --- build dataset/loader JUST for this cfg ---
                    eds = UnitySoloPoseDataset(
                        root_dir=cfg["root_dir"],
                        pointcloud_sensor=cfg["sensor"],
                        image_size=None,
                        cam_id="camera",
                        use_cache=False,
                    )

                    if is_ddp:
                        eval_sampler = torch.utils.data.distributed.DistributedSampler(
                            eds, shuffle=False, drop_last=False
                        )
                    else:
                        eval_sampler = None

                    dl_kwargs = dict(
                        batch_size=args.eval_batch,
                        sampler=eval_sampler,
                        shuffle=False,
                        num_workers=args.eval_workers,
                        collate_fn=collate_pose,
                        pin_memory=False,
                        persistent_workers=False,
                    )
                    if args.eval_workers > 0:
                        dl_kwargs["prefetch_factor"] = 1

                    edl = DataLoader(eds, **dl_kwargs)

                    # deterministic partitioning across ranks
                    if is_ddp and hasattr(edl.sampler, "set_epoch"):
                        edl.sampler.set_epoch(epoch)

                    # --- run eval for this dataset ---
                    name = cfg["name"]
                    metrics = evaluate_dataset(
                        model=model, grid=grid, dl=edl, device=device,
                        writer=writer if is_main else None,  # avoid multi-rank TB spam
                        dataset_name=name, use_amp=args.eval_amp,
                        global_epoch=epoch
                    )
                    eval_summ[name] = metrics

                    if is_main:
                        print(f"  - {name}: loss={metrics['loss_total']:.4f} "
                            f"t_med={metrics['trans_err_median_m']:.3f} m, "
                            f"r_med={metrics['rot_err_median_deg']:.2f} deg, "
                            f"auroc={metrics['obj_auroc']:.3f}")

                    # --- CLEAN UP immediately to free RAM/workers ---
                    del edl, eds
                    import gc; gc.collect()

                    # (optional) short sync between datasets; can remove if not needed
                    torch.cuda.synchronize()
                    if is_ddp:
                        torch.distributed.barrier()

        # ---- Extra eval on real RGB-D YCB (Azure / RealSense) ----
        if len(extra_eval_loaders) > 0:
            if is_main:
                print(f"[Eval-RealRGBD] epoch {epoch} on {len(extra_eval_loaders)} real RGB-D set(s)...")

            for name, edl in extra_eval_loaders:
                # For DDP, make sure sampler epoch is in sync
                sampler = getattr(edl, "sampler", None)
                if isinstance(sampler, DistributedSampler):
                    sampler.set_epoch(epoch)

                metrics = evaluate_dataset(
                    model=model,
                    grid=grid,
                    dl=edl,
                    device=device,
                    writer=writer if is_main else None,
                    dataset_name=name,
                    use_amp=args.eval_amp,
                    global_epoch=epoch,
                )
                eval_summ[name] = metrics

                if is_main:
                    print(
                        f"  - {name}: loss={metrics['loss_total']:.4f} "
                        f"t_med={metrics['trans_err_median_m']:.3f} m, "
                        f"r_med={metrics['rot_err_median_deg']:.2f} deg, "
                        f"auroc={metrics['obj_auroc']:.3f}"
                    )

        # If you dump eval_epoch_XX.json, keep it *after* both Unity + real RGB-D evals
        if is_main and len(eval_summ) > 0:
            with open(os.path.join(log_dir, f"eval_epoch_{epoch:02d}.json"), "w") as f:
                json.dump(eval_summ, f, indent=2)


        # ------ Checkpoints ------
        if is_main:
            pkg = {
            "epoch": epoch,
            "model_state": _clean_state_dict(model),
            "optimizer_state": optim.state_dict(),
            "grid": grid.as_dict(),
            "hparams": {
                "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "accum": args.accum,
                "use_amp": args.use_amp, "use_domain": args.use_domain, "domain_layers": domain_layers,
                "domain_lambda": args.domain_lambda, "warmup_frac": args.warmup_frac,
                "multi": args.multi, "num_classes": args.num_classes
            },
            "metrics": logs,
            "eval_epoch": eval_summ
        }
        if is_main and logs["loss"] < best_loss:
            best_loss = logs["loss"]
            torch.save(pkg, os.path.join(log_dir, "best.pt"))
        if is_main:
            torch.save(pkg, os.path.join(log_dir, f"checkpoint_epoch_{epoch:02d}.pt"))


    if is_main and writer is not None:
        writer.add_hparams(
        {
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "accum": args.accum,
            "use_amp": args.use_amp, "use_domain": args.use_domain, "domain_layers": domain_layers,
            "domain_lambda": args.domain_lambda, "warmup_frac": args.warmup_frac,
            "multi": args.multi, "num_classes": args.num_classes
        },
        {"hparam/final_loss": logs["loss"]}
    )
        writer.close()

if __name__ == "__main__":
    try:
        main()
    finally:
        # Clean up DDP if initialized
        if "dist" in globals():
            try:
                if dist.is_initialized():
                    dist.barrier()
                    dist.destroy_process_group()
            except Exception:
                pass
