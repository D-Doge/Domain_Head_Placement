#!/usr/bin/env python3
import torch
import numpy as np

from data.ycb_video_dataset import YCBVideoDataset
from data.ycb_ev_dataset import YCBEvDataset


# Adjust these paths!
YCBV_ROOT = "/home/tobias/datasets/YCB-Video"
YCBEV_ROOT = "/home/tobias/datasets/YCB_ev"


COMMON_SIZE = (480, 640)


def stats(name, arr):
    arr = np.array(arr)
    mags = np.linalg.norm(arr, axis=1)
    print(f"\n{name} translation magnitudes:")
    print("  min:", mags.min())
    print("  max:", mags.max())
    print("  mean:", mags.mean())
    print("  sample values:")
    for v in arr[:10]:
        print("   ", v)


def extract_translations(ds, N=2000):
    """Return a list of translations from dataset ds."""
    ts = []
    length = min(len(ds), N)
    for i in range(length):
        s = ds[i]
        for a in s.get("annos", []):
            t = np.array(a["translation"], dtype=float)
            ts.append(t)
    return ts


def main():
    print("Loading datasets...")

    # ---- Load YCB-Video ------------------------------------------------------
    ycbv = YCBVideoDataset(
        root=YCBV_ROOT,
        image_size=COMMON_SIZE,
        max_points=40000,
        domain_id=0,
    )
    print("YCB-Video size:", len(ycbv))

    # ---- Load YCB-Ev ---------------------------------------------------------
    ycbev = YCBEvDataset(
        root=YCBEV_ROOT,
        image_size=COMMON_SIZE,
        depth_scale=0.001,
        align_to_color=True,
        max_points=40000,
    )
    print("YCB-Ev size:", len(ycbev))

    print("\nExtracting translations (first ~2000 frames each)...")

    # ---- Collect translations ----
    ts_v = extract_translations(ycbv, N=100)
    ts_ev = extract_translations(ycbev, N=100)

    # ---- Print stats ----
    stats("YCB-Video", ts_v)
    stats("YCB-Ev", ts_ev)

    # ---- Heuristic scaling hints ----
    print("\nHeuristic unit diagnosis:")
    def check_scale(arr, name):
        arr = np.array(arr)
        mags = np.linalg.norm(arr, axis=1)
        m = mags.mean()
        if m > 20:
            print(f"  {name}: looks like millimetres → values ~{m:.2f}")
        elif m < 1e-3:
            print(f"  {name}: extremely tiny → probably wrongly scaled (t*depth_scale twice?)")
        else:
            print(f"  {name}: looks like meters → values ~{m:.3f}")

    check_scale(ts_v, "YCB-Video")
    check_scale(ts_ev, "YCB-Ev")


if __name__ == "__main__":
    main()
