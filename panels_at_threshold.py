"""Render test-prediction panels at an arbitrary MACRO_THRESHOLD (eyeball only).

Overrides the threshold IN MEMORY, so config.py on disk is untouched and no
checkpoint, metric or reported number is affected. Same rows and same renderer as
train.py, so output is directly comparable to data/test_predictions.png.

Use it to SEE what a candidate threshold does (blob size, missed objects,
false positives on slime) before deciding anything -- not to pick one. Threshold
selection belongs on a val split, on macro IoU (addendum 1a).

    python panels_at_threshold.py --thr 0.03    -> data/test_predictions_thr003.png
"""
from __future__ import annotations

import argparse

import config as C
from checkpoint import DEVICE, load_checkpoint, summarise
from dataset import load_manifest
from splits import eval_rows, set_seed
from viz import render_panels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.03, help="MACRO_THRESHOLD to render at")
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fold", type=int, default=C.FOLD)
    args = ap.parse_args()

    set_seed()
    rows = eval_rows(load_manifest(), args.split, args.fold)

    model, ck = load_checkpoint(args.ckpt)
    print(summarise(ck, args.ckpt))

    # In-memory override ONLY -- applied AFTER the checkpoint restores its own
    # threshold, and config.py on disk is NOT modified.
    C.MACRO_THRESHOLD = args.thr
    print(f"  MACRO_THRESHOLD override -> {C.MACRO_THRESHOLD}  (config.py untouched)")

    tag = str(args.thr).replace(".", "")
    render_panels(model, rows, C.DATA_DIR / f"test_predictions_thr{tag}.png", device=DEVICE)


if __name__ == "__main__":
    main()
