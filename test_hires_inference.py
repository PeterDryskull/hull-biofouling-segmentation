"""Higher-resolution inference sweep -- does a finer logit grid recover small macro?

The model is fully convolutional, so we can run the SAME trained weights at 512,
768 and 1024. Larger input -> finer decision grid (128 -> 192 -> 256), i.e. the
~1/4-res logit cell shrinks from ~4 input-px to ~2, so sub-resolution macro that
was dropped at 512 becomes representable. If the tiny-object IoU bin climbs with
resolution, that isolates the deficit as a RESOLUTION limit, not label noise.

Evaluated per size at that size's own resolution (pred@S vs GT@S), binned by macro
area measured at 512 so the bins match Test D. LAB-corr checkpoints, out-of-fold
holdout-split test sets pooled. Load-and-score only; trains nothing.

    python test_hires_inference.py                # 512/768/1024, LAB-corr
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint
from dataset import load_manifest
from preprocess import preprocess_image
from splits import lof_stratified_split, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = C.DATA_DIR / "diagnostics"
ABLATION = C.DATA_DIR / "ablation"
SIZES = [512, 768, 1024]
SIZE_BINS = [(0, 2_000), (2_000, 10_000), (10_000, 50_000), (50_000, 10**9)]


def bin_label(a):
    for lo, hi in SIZE_BINS:
        if lo <= a < hi:
            return f"{lo//1000}k-{hi//1000}k" if hi < 10**9 else f"{lo//1000}k+"
    return "?"


@torch.no_grad()
def infer(model, proc, S, mean, std):
    x = cv2.resize(proc, (S, S)).astype(np.float32) / 255.0
    x = (x - mean) / std
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].float().to(DEVICE)
    with torch.amp.autocast("cuda"):
        logits = model(x).float()
    return (torch.sigmoid(logits)[0, C.MACRO_CH] > C.MACRO_THRESHOLD).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="LABc")
    ap.add_argument("--kfolds", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed()
    rows = load_manifest()

    labels = [bin_label(lo) for lo, _ in SIZE_BINS]
    inter = {S: {b: 0 for b in labels} for S in SIZES}
    union = {S: {b: 0 for b in labels} for S in SIZES}
    tot_i = {S: 0 for S in SIZES}
    tot_u = {S: 0 for S in SIZES}

    for fold in range(args.kfolds):
        ckpt = ABLATION / f"best_{args.arm}_f{fold}.pt"
        if not ckpt.exists():
            print(f"  ! missing {ckpt.name}"); continue
        model, _ = load_checkpoint(ckpt, DEVICE)
        mean, std = np.array(C.NORM_MEAN, np.float32), np.array(C.NORM_STD, np.float32)
        _, _, test = lof_stratified_split(rows, fold, k=args.kfolds, holdout_split=True)
        print(f"fold {fold}: {len(test)} frames @ {SIZES}", flush=True)

        for r in test:
            bgr = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            proc = preprocess_image(rgb)                         # native-res corrected
            mraw = cv2.imread(r["macro_mask_path"], 0)
            macro_n = (mraw == 1).astype(np.uint8)
            valid_n = (mraw != C.IGNORE_VALUE).astype(np.uint8)
            area512 = int(cv2.resize(macro_n, (512, 512), interpolation=cv2.INTER_NEAREST).sum())
            if area512 == 0:
                b = None
            else:
                b = bin_label(area512)
            for S in SIZES:
                pred = infer(model, proc, S, mean, std)
                gt = cv2.resize(macro_n, (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
                keep = cv2.resize(valid_n, (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
                i = int((pred & gt & keep).sum())
                u = int(((pred | gt) & keep).sum())
                tot_i[S] += i; tot_u[S] += u
                if b is not None:
                    inter[S][b] += i; union[S][b] += u

    print(f"\n=== higher-resolution inference sweep ({args.arm}, OOF) ===")
    hdr = "  macro area (@512) |" + "".join(f"  IoU@{S}" for S in SIZES)
    print(hdr)
    for b in labels:
        line = f"  {b:>14s}   |"
        for S in SIZES:
            v = inter[S][b] / max(union[S][b], 1)
            line += f"   {v:.3f}"
        print(line)
    line = f"  {'OVERALL (micro)':>14s}   |"
    for S in SIZES:
        line += f"   {tot_i[S]/max(tot_u[S],1):.3f}"
    print(line)
    print("\n  (if the small bins climb with resolution, the deficit was the "
          "~1/4-res grid, not label noise)")


if __name__ == "__main__":
    main()
