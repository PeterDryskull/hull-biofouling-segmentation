"""Where do the macro head's probabilities actually live? (read-only diagnostic)

Answers "why is the optimal MACRO_THRESHOLD ~0.03 and not ~0.5?" by dumping the
sigmoid distribution separately over true-macro and true-background pixels, plus
the recall / background-above-threshold trade at each cut.

Interpreting it (see the 2026-07-17 log entry for the finding this produced):

  - BACKGROUND near 0 with a tiny p99  -> the head is confident and correct about
    non-macro; it is NOT globally "crushed" or miscalibrated.
  - TRUE MACRO bimodal (low p25, high p75) -> a hard core it is sure about, plus a
    set it confidently misses. The median then sits in the EMPTY TROUGH between the
    modes and means nothing on its own.
  - The gain from lowering the threshold is FRINGE RECOVERY: macro px in
    [low_thr, 0.5] are tapering blob EDGES. Small/thin fouling is mostly edge
    (addendum 2a: boundary/area explodes as things thin out), so recovering the
    fringe is worth a lot of IoU -- and it is cheap because background is so clean.
  - Macro px below the lowest threshold are whole objects missed. No threshold
    fixes those; that deficit is DATA.

  q* below is the pos_weight-corrected base rate -- where a pixel carrying NO
  discriminative evidence should sit. If mass PILES UP near q*, the head is
  operating at the base rate. If it does not, q* matching the median is a
  COINCIDENCE (it did on 2026-07-17 -- do not be fooled).

    python calibration_probe.py [--ckpt best.pt]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint, predict_split, summarise
from dataset import load_manifest
from splits import grouped_split, set_seed


def describe(name: str, a: np.ndarray) -> None:
    if a.size == 0:
        print(f"{name}: empty")
        return
    q = np.percentile(a, [5, 25, 50, 75, 90, 95, 99])
    print(f"{name:>12} (n={a.size:>10,})  mean {a.mean():.4f}  max {a.max():.4f}")
    print(f"{'':>12}  p5 {q[0]:.4f}  p25 {q[1]:.4f}  MEDIAN {q[2]:.4f}  "
          f"p75 {q[3]:.4f}  p90 {q[4]:.4f}  p95 {q[5]:.4f}  p99 {q[6]:.4f}")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fold", type=int, default=C.FOLD)
    args = ap.parse_args()

    set_seed()
    train_rows, val_rows, held_rows = grouped_split(load_manifest(), args.fold)
    rows = val_rows if args.split == "val" else held_rows

    model, ck = load_checkpoint(args.ckpt)
    print(summarise(ck, args.ckpt))
    print(f"  scoring the {args.split.upper()} split: {len(rows)} frames\n")
    w = float(ck["pos_weight"][C.MACRO_CH])

    pred = predict_split(model, rows)
    p, g, v = pred["prob_macro"], pred["gt_macro"], pred["valid_macro"]
    macro_px = p[g].numpy()
    bg_px = p[(~g) & v].numpy()

    # Base rate on the TRAIN split -- what the model actually saw.
    p_hat = (sum(int(r["n_macro_px"]) for r in train_rows)
             / max(1, sum(int(r["n_ship_px"]) for r in train_rows)))
    q_star = w * p_hat / (1 + p_hat * (w - 1))

    print(f"macro pos_weight w       : {w:.3f}")
    print(f"macro base rate p        : {p_hat:.5f}  ({100*p_hat:.3f}% of ship px)")
    print(f"no-evidence optimum q*   : {q_star:.4f}  "
          f"(a balanced-prior head would sit at 0.5)\n")

    describe("TRUE MACRO", macro_px)
    describe("BACKGROUND", bg_px)

    print("\nrecall = fraction of TRUE MACRO px above thr; "
          "background>thr drives the FP cost")
    for t in [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        print(f"  thr {t:<5}  recall {(macro_px > t).mean()*100:>5.1f}%   "
              f"background>thr {(bg_px > t).mean()*100:>6.3f}%")


if __name__ == "__main__":
    main()
