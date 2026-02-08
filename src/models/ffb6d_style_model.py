# models/ffb6d_style_model.py
# FFB6D-inspired multi-stage fusion model (plain PyTorch)
# - ResNet-18 image encoder
# - PointNet++-style point encoder (two SA levels)
# - Bidirectional fusion at two mid levels
# - Per-cell 6D pose head (tx,ty,tz,qx,qy,qz,qw) + objectness
# - Optional Domain-Adversarial heads (GRL) attachable at multiple spots

from typing import List, Dict, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Gradient Reversal & Domain Disc
# =========================

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)

class DomainDiscriminator(nn.Module):
    def __init__(self, c_in: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 2),
        )
    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)

# =========================
# ResNet-18 Encoder (minimal, no torchvision dependency required)
# =========================

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.down  = None
        if stride != 1 or in_planes != planes:
            self.down = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        idn = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.down is not None:
            idn = self.down(idn)
        x = self.relu(x + idn)
        return x

def _make_layer(in_planes, planes, blocks, stride):
    layers = [BasicBlock(in_planes, planes, stride)]
    for _ in range(1, blocks):
        layers.append(BasicBlock(planes, planes, 1))
    return nn.Sequential(*layers)

class ResNet18Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)  # /2
        self.bn1   = nn.BatchNorm2d(64)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool2d(3, stride=2, padding=1)                  # /4
        # layers
        self.layer1 = _make_layer(64,  64,  2, 1)  # /4
        self.layer2 = _make_layer(64,  128, 2, 2)  # /8
        self.layer3 = _make_layer(128, 256, 2, 2)  # /16
        self.layer4 = _make_layer(256, 512, 2, 2)  # /32
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))  # /2
        x = self.pool(x)                        # /4
        f1 = self.layer1(x)                     # 64,  /4
        f2 = self.layer2(f1)                    # 128, /8
        f3 = self.layer3(f2)                    # 256, /16
        f4 = self.layer4(f3)                    # 512, /32
        return {"feat1": f1, "feat2": f2, "feat3": f3, "feat4": f4}

# =========================
# PointNet++-style Encoder (two SA layers; simple FPS/ball query)
# =========================

@torch.no_grad()
def farthest_point_sampling(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    N = xyz.shape[0]
    if npoint >= N:  # take-all fallback
        return torch.arange(N, device=xyz.device)
    idx = torch.empty(npoint, dtype=torch.long, device=xyz.device)
    # pick random start
    idx[0] = torch.randint(0, N, (1,), device=xyz.device)
    dist = torch.sum((xyz - xyz[idx[0]])**2, dim=1)
    for i in range(1, npoint):
        idx[i] = torch.argmax(dist)
        dist = torch.minimum(dist, torch.sum((xyz - xyz[idx[i]])**2, dim=1))
    return idx

@torch.no_grad()
def query_ball_point(xyz: torch.Tensor, new_xyz: torch.Tensor, radius: float, nsample: int) -> torch.Tensor:
    # xyz: (N,3), new_xyz: (M,3) -> return (M, nsample) neighbor indices (padded by repeating first idx)
    M = new_xyz.shape[0]
    idx = torch.full((M, nsample), -1, dtype=torch.long, device=xyz.device)
    # squared distances (M,N)
    d2 = torch.cdist(new_xyz.unsqueeze(0), xyz.unsqueeze(0), p=2).squeeze(0)**2
    r2 = radius * radius
    for m in range(M):
        sel = torch.nonzero(d2[m] <= r2, as_tuple=False).view(-1)
        if sel.numel() == 0:
            sel = torch.tensor([0], dtype=torch.long, device=xyz.device)
        if sel.numel() >= nsample:
            sel = sel[torch.randperm(sel.numel(), device=xyz.device)[:nsample]]
        else:
            sel = torch.cat([sel, sel.new_full((nsample - sel.numel(),), sel[0])], dim=0)
        idx[m] = sel
    return idx

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int, in_ch: int, mlp: List[int]):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        layers = []
        last = in_ch + 3  # + relative (dx,dy,dz)
        for out in mlp:
            layers += [nn.Conv2d(last, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            last = out
        self.mlp = nn.Sequential(*layers)
    def forward(self, xyz: torch.Tensor, feat: Optional[torch.Tensor]):
        # sample centroids
        inds = farthest_point_sampling(xyz, self.npoint)
        new_xyz = xyz[inds]  # (M,3)
        # group neighbors
        group_idx = query_ball_point(xyz, new_xyz, self.radius, self.nsample)  # (M,nsample)
        grouped_xyz = xyz[group_idx.clamp_min(0)]                     # (M,ns,3)
        rel = grouped_xyz - new_xyz.unsqueeze(1)                      # (M,ns,3)
        if feat is not None:
            grouped_feat = feat[group_idx.clamp_min(0)]               # (M,ns,C)
            grouped = torch.cat([rel, grouped_feat], dim=-1)          # (M,ns,C+3)
        else:
            grouped = rel                                             # (M,ns,3)
        # to (B,C,ns,1) with B=M here
        grouped = grouped.permute(0,2,1).unsqueeze(-1)                # (M, Cg, ns, 1)
        new_feat = self.mlp(grouped)                                  # (M, Cout, ns,1)
        new_feat = torch.max(new_feat, dim=2)[0].squeeze(-1)          # (M, Cout)
        return new_xyz, new_feat

class PointNetPPEncoder(nn.Module):
    def __init__(self,
                 sa1=(1024, 0.20, 32, 0,  [64,64,128]),   # (npoint, radius, nsample, in_ch, mlp)
                 sa2=( 256, 0.40, 64, 128,[128,128,256])):
        super().__init__()
        n1,r1,k1,in1,mlp1 = sa1
        n2,r2,k2,in2,mlp2 = sa2
        self.sa1 = PointNetSetAbstraction(n1, r1, k1, in1, mlp1)
        self.sa2 = PointNetSetAbstraction(n2, r2, k2, in2, mlp2)
    def forward(self, pts: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        # pts: (N,C) with C>=3 (xyz + optional features)
        if pts.size(1) > 3:
            xyz, feat = pts[:, :3], pts[:, 3:]
        else:
            xyz, feat = pts[:, :3], None
        xyz1, f1 = self.sa1(xyz, feat)   # (N1,3), (N1,128)
        xyz2, f2 = self.sa2(xyz1, f1)    # (N2,3), (N2,256)
        return {"sa1": (xyz1, f1), "sa2": (xyz2, f2)}

# =========================
# Fusion Modules (bidirectional)
# =========================

class FusionModule(nn.Module):
    """Bidirectional fusion: (image <- points) + (points <- image)."""
    def __init__(self, c_img: int, c_pts: int, c_fused_img: int):
        super().__init__()
        # fuse into image map
        self.img_mix = nn.Sequential(
            nn.Conv2d(c_img + c_pts, c_fused_img, 3, padding=1), nn.ReLU(inplace=True)
        )
        # fuse into point features
        self.pt_fc = nn.Sequential(
            nn.Linear(c_img + c_pts, c_pts), nn.ReLU(inplace=True)
        )
    def forward(self,
                img_feat: torch.Tensor,              # (B,Ci,H,W)
                pts_xyz: List[torch.Tensor],         # list of (Ni,3)
                pts_feat: List[torch.Tensor],        # list of (Ni,Cp)
                proj_mats: Optional[List[torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, Ci, H, W = img_feat.shape
        device = img_feat.device
        out_img = img_feat.clone()
        out_pts_list: List[torch.Tensor] = []
        for b in range(B):
            Ni = pts_xyz[b].shape[0]
            if Ni == 0:
                out_pts_list.append(pts_feat[b])
                continue
            xyz = pts_xyz[b]
            pf  = pts_feat[b]                             # (Ni,Cp)
            # project points -> pixels
            if proj_mats is not None and proj_mats[b] is not None:
                homog = torch.cat([xyz, torch.ones((Ni,1), device=device)], dim=1)   # (Ni,4)
                proj  = (proj_mats[b].to(device) @ homog.T).T                        # (Ni,3)
                uv    = proj[:, :2] / proj[:, 2:].clamp_min(1e-6)
            else:
                # fallback: normalize XY to image extents (approximate)
                uv = xyz[:, :2].clone()
                # avoid degenerate range
                for j in [0,1]:
                    mn, mx = uv[:,j].min(), uv[:,j].max()
                    uv[:,j] = (uv[:,j] - mn) / (mx - mn + 1e-6)
                uv[:,0] = uv[:,0] * (W-1)
                uv[:,1] = uv[:,1] * (H-1)
            # sample image feats for each point
            uvn = torch.stack((uv[:,0] / (W-1) * 2 - 1, uv[:,1] / (H-1) * 2 - 1), dim=1)  # (Ni,2) in [-1,1]
            grid = uvn.view(1, Ni, 1, 2)
            samp = F.grid_sample(img_feat[b:b+1], grid, align_corners=True)  # (1,Ci,Ni,1)
            samp = samp.view(Ci, Ni).T  # (Ni,Ci)
            # points <- image (MLP fusion into point features)
            pf_new = self.pt_fc(torch.cat([pf, samp], dim=1))  # (Ni, Cp)
            out_pts_list.append(pf_new)

            # image <- points (vectorized scatter-mean over pixels)
            Cp = pf_new.shape[1]
            u = uv[:, 0].long().clamp_(0, W - 1)     # (Ni,)
            v = uv[:, 1].long().clamp_(0, H - 1)     # (Ni,)
            flat = v * W + u                         # (Ni,) flattened pixel index

            # Sum features per pixel: shape (Cp, H*W)
            ptmap_flat = torch.zeros(Cp, H * W, device=device, dtype=pf_new.dtype)
            # expand indices to (Cp, Ni) to scatter per channel
            idx_expand = flat.unsqueeze(0).expand(Cp, -1)  # (Cp, Ni)
            val = pf_new.t()                               # (Cp, Ni)
            ptmap_flat.scatter_add_(1, idx_expand, val)    # sum per pixel

            # Count points per pixel (for mean)
            cnt = torch.bincount(flat, minlength=H * W).clamp_min(1).to(ptmap_flat.dtype)  # (H*W,)
            ptmap_flat = ptmap_flat / cnt.unsqueeze(0)  # broadcast divide
            ptmap = ptmap_flat.view(Cp, H, W)           # (Cp, H, W)

            fused = self.img_mix(torch.cat([img_feat[b], ptmap], dim=0).unsqueeze(0))  # (1,Cf,H,W)
            out_img[b] = fused.squeeze(0)
        return out_img, out_pts_list

# =========================
# BEV projector for point domain head (pc_enc)
# =========================

class BEVProjector:
    def __init__(self, grid_spec: Any):
        # support dict or object with attributes
        if isinstance(grid_spec, dict):
            self.x_min = grid_spec["x_min"]; self.x_max = grid_spec["x_max"]
            self.y_min = grid_spec["y_min"]; self.y_max = grid_spec["y_max"]
            self.H = grid_spec["H"]; self.W = grid_spec["W"]
        else:
            self.x_min = grid_spec.x_min; self.x_max = grid_spec.x_max
            self.y_min = grid_spec.y_min; self.y_max = grid_spec.y_max
            self.H, self.W = grid_spec.grid_size()
        self.dx = (self.x_max - self.x_min) / self.W
        self.dy = (self.y_max - self.y_min) / self.H

    def project(self, pts_xy_list, feat_list, B: int) -> torch.Tensor:
        # Return (B,C,H,W) using vectorized scatter-add (no per-point Python loop)
        C = feat_list[0].shape[1] if feat_list and feat_list[0] is not None else 0
        device = feat_list[0].device if C > 0 else "cpu"
        bev = torch.zeros((B, C, self.H, self.W), device=device, dtype=feat_list[0].dtype)

        H, W = self.H, self.W
        HW = H * W

        for b in range(B):
            pts = pts_xy_list[b]          # (N,2)
            feat = feat_list[b]           # (N,C)
            if pts.numel() == 0 or C == 0:
                continue

            ix = ((pts[:, 0] - self.x_min) / self.dx).long().clamp(0, W - 1)
            iy = ((pts[:, 1] - self.y_min) / self.dy).long().clamp(0, H - 1)
            flat = iy * W + ix            # (N,)

            # Sum features into flat BEV: (C, HW)
            bev_flat = torch.zeros((C, HW), device=device, dtype=feat.dtype)
            idx = flat.unsqueeze(0).expand(C, -1)     # (C, N)
            bev_flat.scatter_add_(1, idx, feat.t())   # add per cell

            # Count points per cell
            cnt = torch.bincount(flat, minlength=HW).clamp_min(1).to(feat.dtype)  # (HW,)
            bev_flat = bev_flat / cnt.unsqueeze(0)

            bev[b] = bev_flat.view(C, H, W)

        return bev

# =========================
# Pose Head
# =========================

class PoseHead(nn.Module):
    def __init__(self, c_in: int, num_classes: int = 1):
        super().__init__()
        self.obj = nn.Conv2d(c_in, num_classes, 1)
        self.pose = nn.Conv2d(c_in, 7, 1)  # tx,ty,tz,qx,qy,qz,qw
    def forward(self, f):
        return self.obj(f), self.pose(f)

# =========================
# Full Model
# =========================

class FFB6DStyleFusion(nn.Module):
    """
    FFB6D-inspired multi-stage fusion model.
    - grid_spec: dict or object with x_min/x_max/y_min/y_max and grid_size() or H/W fields
    - num_classes: channels in objectness map
    - use_domain: enable GRL-based domain heads
    - domain_layers: subset of {"img_enc","pc_enc","fusion1","fusion2"}
    """
    def __init__(self,
                 grid_spec: Any,
                 num_classes: int = 1,
                 use_domain: bool = False,
                 domain_layers: Optional[List[str]] = None):
        super().__init__()
        self.grid_spec = grid_spec
        # encoders
        self.img_enc = ResNet18Encoder()
        self.pt_enc  = PointNetPPEncoder()  # SA1->128, SA2->256
        # fusion blocks
        self.fuse1 = FusionModule(c_img=64,  c_pts=128, c_fused_img=64)   # after img layer1 + SA1
        self.fuse2 = FusionModule(c_img=128, c_pts=256, c_fused_img=128)  # after img layer2 + SA2
        # BEV projector for domain head on point encoder
        self.bev_proj = BEVProjector(grid_spec)
        # heads
        self.head = PoseHead(c_in=128, num_classes=num_classes)
        # domain
        self.use_domain = use_domain
        self.domain_layers = domain_layers or []
        self.dom_heads = nn.ModuleDict()
        if self.use_domain:
            if "img_enc"  in self.domain_layers: self.dom_heads["img_enc"]  = DomainDiscriminator(128)
            if "pc_enc"   in self.domain_layers: self.dom_heads["pc_enc"]   = DomainDiscriminator(256)  # BEV-projected SA2
            if "fusion1"  in self.domain_layers: self.dom_heads["fusion1"]  = DomainDiscriminator(64)
            if "fusion2"  in self.domain_layers: self.dom_heads["fusion2"]  = DomainDiscriminator(128)

    def forward(self,
                images: torch.Tensor,                      # (B,3,H,W)
                batch_points: List[torch.Tensor],          # list of B tensors (Ni, 3[+f])
                domain_lambda: float = 0.0,
                proj_matrices: Optional[List[torch.Tensor]] = None
                ) -> Dict[str, torch.Tensor]:
        B = images.shape[0]

        # ----- Image encoder -----
        img_feats = self.img_enc(images)
        f1 = img_feats["feat1"]      # (B,64,H/4,W/4)
        f2 = img_feats["feat2"]      # (B,128,H/8,W/8)

        # ----- Point encoder -----
        sa_batch = []
        for b in range(B):
            sa_out = self.pt_enc(batch_points[b])
            sa_batch.append(sa_out)
        pts1 = [sa_batch[b]["sa1"][0] for b in range(B)]   # list (N1b,3)
        pfe1 = [sa_batch[b]["sa1"][1] for b in range(B)]   # list (N1b,128)
        pts2 = [sa_batch[b]["sa2"][0] for b in range(B)]   # list (N2b,3)
        pfe2 = [sa_batch[b]["sa2"][1] for b in range(B)]   # list (N2b,256)

        # ----- Fusion-1 -----
        f1_fused, pfe1_new = self.fuse1(f1, pts1, pfe1, proj_matrices)
        # Continue image path using fused features at stage-1
        f2_upd = self.img_enc.layer2(f1_fused)  # (B,128,H/8,W/8)

        # ----- Fusion-2 -----
        f2_fused, pfe2_new = self.fuse2(f2_upd, pts2, pfe2, proj_matrices)
        fused = f2_fused  # final fused feature map

        # ----- Heads -----
        obj_logits, pose_map = self.head(fused)
        out = {
            "obj_logits": obj_logits,
            "pose_map":   pose_map,
            "img_feat1":  f1_fused,
            "img_feat2":  f2_fused,
            "pts_sa1":    pfe1_new,
            "pts_sa2":    pfe2_new,
            "fused_feat": fused,
        }

        # ----- Domain heads (optional) -----
        if self.use_domain and domain_lambda > 0.0 and len(self.dom_heads) > 0:
            if "img_enc" in self.dom_heads:
                d_img = self.dom_heads["img_enc"](grad_reverse(f2_upd, domain_lambda))
                out["domain_logits_img_enc"] = d_img
            if "pc_enc" in self.dom_heads:
                # project SA2 point feats to BEV and classify domain
                bev = self.bev_proj.project([p[:, :2] for p in pts2], pfe2_new, B)  # (B,256,H,W)
                d_pc = self.dom_heads["pc_enc"](grad_reverse(bev, domain_lambda))
                out["domain_logits_pc_enc"] = d_pc
            if "fusion1" in self.dom_heads:
                d_f1 = self.dom_heads["fusion1"](grad_reverse(f1_fused, domain_lambda))
                out["domain_logits_fusion1"] = d_f1
            if "fusion2" in self.dom_heads:
                d_f2 = self.dom_heads["fusion2"](grad_reverse(fused, domain_lambda))
                out["domain_logits_fusion2"] = d_f2

        return out

__all__ = ["FFB6DStyleFusion"]
