"""Sweep MACRO_THRESHOLD on a trained checkpoint -- read-only, no retraining.

Loads a checkpoint (which carries its own norm stats + preprocess params), runs
the held-out split ONCE, then re-thresholds the cached probabilities. Reports per
threshold:

    macroIoU      micro IoU (sum-intersection / sum-union), the train.py number
    pred/GT area  total predicted macro px / total GT macro px  -- 1.0 = same
                  area as GT, <1 under-predicts. The direct test of "blobs too small".
    perImgIoU     addendum-2 per-image mean IoU over MACRO-BEARING frames only
                  (IoU is undefined 0/0 on zero-macro frames -- never score them 1.0)
    FPrate        % of ZERO-macro frames with any macro predicted (abstention quality)

    python threshold_sweep.py [--ckpt best.pt] [--split val|test] [--fold N]

Defaults to the VAL split -- the honest place to select a threshold, since
train.py checkpoints on val and leaves test untouched. Pass --split test only to
report a final number with an already-chosen threshold, never to pick one.
"""
from __future__ import annotations

import argparse

import torch

import config as C
from checkpoint import load_checkpoint, predict_split, summarise
from dataset import load_manifest
from splits import eval_rows, set_seed

SWEEP = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="val (default) is the honest selection set; test reports once")
    ap.add_argument("--fold", type=int, default=C.FOLD)
    args = ap.parse_args()

    set_seed()
    rows = eval_rows(load_manifest(), args.split, args.fold)

    # The checkpoint's own stats and preprocessing are restored -- never
    # recomputed, which would change the input distribution the weights expect.
    model, ck = load_checkpoint(args.ckpt)
    print(summarise(ck, args.ckpt))
    print(f"  scoring the {args.split.upper()} split: {len(rows)} frames\n")

    pred = predict_split(model, rows)
    macro_p, g, v = pred["prob_macro"], pred["gt_macro"], pred["valid_macro"]
    per_frame_gt = g.flatten(1).sum(1)
    has_macro = per_frame_gt > 0                      # exact GT condition, no threshold
    print(f"macro-bearing frames {int(has_macro.sum())} / zero-macro "
          f"{int((~has_macro).sum())} / GT macro px {int(per_frame_gt.sum())}\n")

    hdr = (f"{'thr':>5} {'macroIoU':>9} {'pred/GT area':>13} "
           f"{'perImgIoU':>10} {'FPrate':>8} {'FPpx/frame':>11}")
    print(hdr)
    print("-" * len(hdr))
    for thr in SWEEP:
        pred = (macro_p > thr) & v
        inter = (pred & g).flatten(1).sum(1)
        union = (pred | g).flatten(1).sum(1)

        micro = inter.sum().double() / union.sum().clamp(min=1).double()
        area = (pred[has_macro].flatten(1).sum(1).sum().double()
                / per_frame_gt[has_macro].sum().clamp(min=1).double())
        per_img = (inter[has_macro].double()
                   / union[has_macro].clamp(min=1).double()).mean()
        fp_px = pred[~has_macro].flatten(1).sum(1).double()
        fp_rate = (fp_px > 0).double().mean() * 100

        print(f"{thr:>5.2f} {micro:>9.3f} {area:>13.2f} "
              f"{per_img:>10.3f} {fp_rate:>7.1f}% {fp_px.mean():>11.0f}")

    print("\npred/GT area 1.0 = same total area as GT; <1 under-predicts.")
    print("Never mean ship+macro IoU. perImgIoU excludes zero-macro frames by design.")


if __name__ == "__main__":
    main()
