#!/usr/bin/env python3
import torch

from data.ycb_video_dataset import YCBVideoDataset
from data.ycb_ev_dataset import YCBEvDataset
from data.domain_mix_dataset import InterleaveDomains


COMMON_SIZE = (480, 640)   # same size you use in training


def build_dataset():
    # TODO: adjust to your actual paths
    ycbv_root = "/home/tobias/datasets/YCB-Video"
    ycbev_root = "/home/tobias/datasets/YCB_ev"

    datasets = []

    if ycbv_root:
        ds_ycbv = YCBVideoDataset(
            root=ycbv_root,
            image_size=COMMON_SIZE,
            max_points=40000,
            domain_id=0,
        )
        datasets.append(ds_ycbv)

    if ycbev_root:
        ds_ycbev = YCBEvDataset(
            root=ycbev_root,
            image_size=COMMON_SIZE,
            depth_scale=0.001,
            align_to_color=True,
            max_points=40000,
        )
        datasets.append(ds_ycbev)

    if len(datasets) == 1:
        return datasets[0]
    elif len(datasets) > 1:
        return InterleaveDomains(*datasets)
    else:
        raise RuntimeError("No datasets configured")


def check_sample(idx, sample):
    ok = True

    # --- image ---
    img = sample.get("image", None)
    if img is None:
        print(f"[{idx}] ERROR: no 'image' in sample")
        ok = False
    else:
        if img.ndim != 3 or img.shape[0] != 3:
            print(f"[{idx}] ERROR: bad image shape {img.shape}")
            ok = False
        if not torch.isfinite(img).all():
            print(f"[{idx}] ERROR: image contains NaN/Inf")
            ok = False

    # --- points ---
    pts = sample.get("points", None)
    if pts is not None:
        if pts.ndim != 2 or pts.shape[1] != 3:
            print(f"[{idx}] ERROR: bad points shape {pts.shape}")
            ok = False
        if not torch.isfinite(pts).all():
            print(f"[{idx}] ERROR: points contain NaN/Inf")
            ok = False

    # --- annotations ---
    annos = sample.get("annos", [])
    if len(annos) == 0:
        print(f"[{idx}] WARNING: no annos (empty frame)")
    else:
        for j, a in enumerate(annos):
            # a should be a dict with "translation" and "rotation" as lists
            t = torch.as_tensor(a.get("translation", []), dtype=torch.float32)
            q = torch.as_tensor(a.get("rotation", []), dtype=torch.float32)

            if t.numel() != 3:
                print(f"[{idx}] ERROR: translation has wrong size: {t}")
                ok = False
            if q.numel() != 4:
                print(f"[{idx}] ERROR: rotation has wrong size: {q}")
                ok = False

            if t.numel() > 0 and not torch.isfinite(t).all():
                print(f"[{idx}] ERROR: NaN/Inf translation in obj {j}: {t}")
                ok = False
            if q.numel() > 0 and not torch.isfinite(q).all():
                print(f"[{idx}] ERROR: NaN/Inf rotation in obj {j}: {q}")
                ok = False

    # --- domain id (if present) ---
    dom = sample.get("domain_id", None)
    if dom is None:
        # not an error, just info
        pass
    else:
        dom_t = torch.as_tensor(dom)
        if not torch.isfinite(dom_t).all():
            print(f"[{idx}] ERROR: domain_id contains NaN/Inf: {dom_t}")
            ok = False

    return ok


def main():
    ds = build_dataset()
    print("Dataset size:", len(ds))

    bad = 0
    for idx in range(len(ds)):
        sample = ds[idx]  # direct indexing, no DataLoader
        ok = check_sample(idx, sample)
        if not ok:
            bad += 1

        if idx % 500 == 0:
            print(f"Checked {idx}/{len(ds)} samples...")

    print("Done.")
    print("Bad samples:", bad)


if __name__ == "__main__":
    main()
