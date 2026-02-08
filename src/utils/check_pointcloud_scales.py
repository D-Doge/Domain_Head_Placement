#!/usr/bin/env python3
import numpy as np

from data.ycb_video_dataset import YCBVideoDataset
from data.ycb_ev_dataset import YCBEvDataset

# --- adjust these ---
YCBV_ROOT = "/home/tobias/datasets/YCB-Video"
YCBEV_ROOT = "/home/tobias/datasets/YCB_ev"
COMMON_SIZE = (480, 640)
MAX_FRAMES = 100  # how many frames to sample from each dataset


def collect_point_norms(ds, max_frames=MAX_FRAMES):
    norms = []
    length = min(len(ds), max_frames)
    for i in range(length):
        s = ds[i]
        pts = s.get("points", None)
        if pts is None:
            continue
        p = np.asarray(pts, dtype=np.float32)
        if p.size == 0:
            continue
        r = np.linalg.norm(p, axis=1)
        norms.append(r)
    if not norms:
        return np.array([])
    return np.concatenate(norms, axis=0)


def print_stats(name, arr):
    if arr.size == 0:
        print(f"\n{name}: no points found")
        return
    print(f"\n{name} point norms (||p|| in whatever units):")
    print("  count:", arr.size)
    print("  min  :", float(arr.min()))
    print("  max  :", float(arr.max()))
    print("  mean :", float(arr.mean()))
    for q in [5, 25, 50, 75, 95]:
        print(f"  p{q:02d} :", float(np.percentile(arr, q)))


def main():
    print("Loading datasets...")

    ycbv = YCBVideoDataset(
        root=YCBV_ROOT,
        image_size=COMMON_SIZE,
        max_points=40000,
        domain_id=0,
    )
    print("YCB-Video size:", len(ycbv))

    ycbev = YCBEvDataset(
        root=YCBEV_ROOT,
        image_size=COMMON_SIZE,
        depth_scale=0.001,   # this should already match how you train
        align_to_color=True,
        max_points=40000,
    )
    print("YCB-Ev size:", len(ycbev))

    print("\nCollecting point norms...")
    norms_v = collect_point_norms(ycbv)
    norms_ev = collect_point_norms(ycbev)

    print_stats("YCB-Video", norms_v)
    print_stats("YCB-Ev", norms_ev)

    print("\nHeuristic interpretation:")
    def interpret(name, arr):
        if arr.size == 0:
            print(f"  {name}: no points")
            return
        m = arr.mean()
        if m > 20:
            print(f"  {name}: looks like millimetres/cm (mean ||p|| ~ {m:.2f})")
        elif m < 0.01:
            print(f"  {name}: extremely tiny (mean ||p|| ~ {m:.4f}) – probably over-scaled")
        else:
            print(f"  {name}: looks like meters (mean ||p|| ~ {m:.3f})")

    interpret("YCB-Video", norms_v)
    interpret("YCB-Ev", norms_ev)


if __name__ == "__main__":
    main()
