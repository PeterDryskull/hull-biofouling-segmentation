"""Test D -- boundary-band exclusion sweep for the macrofouling channel.

Question: how much of the macro-IoU deficit is boundary localisation / IoU's
harshness on small objects, versus genuine region misclassification?

Method: recompute macro IoU while ignoring every pixel within n px of a GT macro
boundary, for n in {0, 3, 5, 10}. If IoU recovers toward ~0.9 as n grows, the
error is mostly boundary precision + small-object harshness (aleatoric, bounded),
NOT whole-region failure. If it stays flat, the model is getting whole regions
wrong -- consistent with the contradiction hypothesis.

Runs on the val-selected checkpoints of one arm (default LAB-corr, the canonical
pipeline), pooling each stratified holdout-split fold's TEST set -- so every frame
scored was held out of that checkpoint's training (out-of-fold). Load-and-score
only; trains nothing.

    python test_d_boundary_sweep.py                 # LAB-corr, folds 0-4
    python test_d_boundary_sweep.py --arm RGBr
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion

import config as C
from checkpoint import load_checkpoint, predict_split
from dataset import load_manifest
from splits import lof_stratified_split, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = C.DATA_DIR / "diagnostics"
ABLATION = C.DATA_DIR / "ablation"
BANDS = [0, 3, 5, 10]
SIZE_BINS = [(0, 2_000), (2_000, 10_000), (10_000, 50_000), (50_000, 10**9)]


def iou(pred: np.ndarray, gt: np.ndarray, keep: np.ndarray) -> tuple[int, int]:
    inter = int((pred & gt & keep).sum())
    union = int(((pred | gt) & keep).sum())
    return inter, union


def band_keep(gt: np.ndarray, valid: np.ndarray, n: int) -> np.ndarray:
    """Pixels to KEEP: valid, and (for n>0) outside the +-n px GT-boundary band."""
    if n == 0:
        return valid
    outer = binary_dilation(gt, iterations=n)
    inner = binary_erosion(gt, iterations=n)
    return valid & ~(outer & ~inner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="LABc", help="ablation arm tag, e.g. LABc / RGBr")
    ap.add_argument("--kfolds", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed()
    rows = load_manifest()

    band_inter = {n: 0 for n in BANDS}
    band_union = {n: 0 for n in BANDS}
    per_image = []          # (strict_iou, gt_area) for macro-bearing frames

    for fold in range(args.kfolds):
        ckpt = ABLATION / f"best_{args.arm}_f{fold}.pt"
        if not ckpt.exists():
            print(f"  ! missing {ckpt.name}, skipping fold {fold}")
            continue
        model, _ = load_checkpoint(ckpt, DEVICE)          # restores this arm's config
        _, _, test = lof_stratified_split(rows, fold, k=args.kfolds, holdout_split=True)
        d = predict_split(model, test, DEVICE)
        pred_all = (d["prob_macro"] > C.MACRO_THRESHOLD).numpy()
        gt_all = d["gt_macro"].numpy()
        valid_all = d["valid_macro"].numpy()
        print(f"fold {fold}: {len(test)} test frames  ({args.arm})")

        for pred, gt, valid in zip(pred_all, gt_all, valid_all):
            for n in BANDS:
                i, u = iou(pred, gt, band_keep(gt, valid, n))
                band_inter[n] += i
                band_union[n] += u
            i0, u0 = iou(pred, gt, valid)
            if u0 > 0 and gt.sum() > 0:                    # macro-present frames only
                per_image.append((i0 / u0, int(gt.sum())))

    print(f"\n=== Test D: boundary-band sweep ({args.arm}, pooled OOF test) ===")
    print("  band n (px) |  micro macro IoU  (kept-pixel)")
    base = band_inter[0] / max(band_union[0], 1)
    for n in BANDS:
        v = band_inter[n] / max(band_union[n], 1)
        print(f"     n={n:<2d}      |  {v:.3f}   ({v - base:+.3f} vs strict)")

    if per_image:
        arr = np.array([p[0] for p in per_image])
        print(f"\nper-image strict IoU over {len(arr)} macro-bearing frames:")
        print(f"  median {np.median(arr):.3f}   mean {arr.mean():.3f}   "
              f"p25 {np.percentile(arr,25):.3f}  p75 {np.percentile(arr,75):.3f}")
        print("\nby GT macro area (strict per-image IoU):")
        for lo, hi in SIZE_BINS:
            sel = [v for v, a in per_image if lo <= a < hi]
            if sel:
                label = f"{lo//1000}k-{hi//1000}k" if hi < 10**9 else f"{lo//1000}k+"
                print(f"  {label:>9s} px : mean {np.mean(sel):.3f}  (n={len(sel)})")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 4))
        plt.hist(arr, bins=20, range=(0, 1), color="seagreen", alpha=0.8)
        plt.axvline(arr.mean(), color="crimson", ls="--", label=f"mean {arr.mean():.3f}")
        plt.xlabel("per-image macro IoU (strict)"); plt.ylabel("frames")
        plt.title(f"Test D: per-image macro IoU ({args.arm})")
        plt.legend(); plt.tight_layout()
        p = OUT / f"test_d_hist_{args.arm}.png"
        plt.savefig(p, dpi=120)
        print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
