"""Side-by-side panel: two ablation arms' predictions on the SAME frames.

`render_panels` in viz.py draws one model at a time, and the per-arm panels in
data/ablation/ are therefore not comparable frame-to-frame. This puts two arms on
one canvas so the difference is visible rather than inferred from a mean.

Frame choice is by RULE, not by eye: the macro-bearing test frames are ranked by
GT macro area and sampled at fixed quantiles (largest, 75th, 50th, 25th), plus one
zero-macro frame so abstention stays on the page. Cherry-picking the frames where
a model looks good is how a panel starts lying.

  ! Both arms are drawn on the SAME canvas -- the original RGB, resized to the
    model's 512 input. Each arm's own input space (raw LAB vs raw RGB) would give
    two differently-coloured backgrounds and the eye would read the colour, not
    the mask. Only the overlays differ.

  ! config is reset between loads. restore_config() falls back to whatever config
    currently holds for any key a checkpoint lacks, so consecutive loads can leak
    settings across arms (see compare_stride_size.py for the measured case).

    python compare_arms_panel.py                        # LABr vs RGBr, fold 2
    python compare_arms_panel.py --arms LABc RGBc --fold 3
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint, predict_split
from dataset import load_manifest
from splits import lof_stratified_split, set_seed
from viz import caption, overlay_pair

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ABLATION = C.DATA_DIR / "ablation"
QUANTILES = [1.00, 0.75, 0.50, 0.25]      # of the macro-area ranking

_KEYS = ("NORM_MEAN", "NORM_STD", "PREPROCESS", "GAUSS_KERNEL", "FLATFIELD_EPS",
         "FLATFIELD_MODE", "RESCALE_PERCENTILE", "USE_CLAHE", "COLOUR_SPACE",
         "CHROMA_NORM", "IGNORE_BAND_PX", "SHIP_THRESHOLD", "MACRO_THRESHOLD",
         "CROP_SIZE", "ENCODER_OUTPUT_STRIDE", "DECODER_ATROUS_RATES")
_PRISTINE = {k: getattr(C, k) for k in _KEYS}


def pick_rows(test):
    """Macro frames at fixed quantiles of the GT-area ranking + one zero-macro."""
    macro = sorted([r for r in test if int(r["n_macro_px"]) > 0],
                   key=lambda r: -int(r["n_macro_px"]))
    idx = sorted({min(len(macro) - 1, int(round((1 - q) * (len(macro) - 1))))
                  for q in QUANTILES})
    chosen = [macro[i] for i in idx]
    zero = [r for r in test if int(r["n_macro_px"]) == 0]
    if zero:
        chosen.append(sorted(zero, key=lambda r: -int(r["n_ship_px"]))[0])
    return chosen


def score(arm, fold, rows):
    for k, v in _PRISTINE.items():
        setattr(C, k, v)
    model, ck = load_checkpoint(ABLATION / f"best_{arm}_f{fold}.pt", DEVICE)
    d = predict_split(model, rows, DEVICE)
    out = {"macro": (d["prob_macro"] > C.MACRO_THRESHOLD).numpy(),
           "ship": (d["prob_ship"] > C.SHIP_THRESHOLD).numpy(),
           "gt_macro": d["gt_macro"].numpy(), "gt_ship": d["gt_ship"].numpy(),
           "valid": d["valid_macro"].numpy(), "epoch": ck.get("epoch")}
    del model
    torch.cuda.empty_cache()
    return out


def cov(ship, macro):
    s = ship.sum()
    return 100.0 * float((ship & macro).sum()) / s if s else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs=2, default=["LABr", "RGBr"])
    ap.add_argument("--fold", type=int, default=2)
    ap.add_argument("--kfolds", type=int, default=5)
    ap.add_argument("--cell", type=int, default=384)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_seed()

    rows = load_manifest()
    _, _, test = lof_stratified_split(rows, args.fold, k=args.kfolds, holdout_split=True)
    chosen = pick_rows(test)
    print(f"fold {args.fold}: {len(test)} test frames, showing {len(chosen)}")

    res = {a: score(a, args.fold, chosen) for a in args.arms}
    for a in args.arms:
        print(f"  {a}: best_{a}_f{args.fold}.pt  (epoch {res[a]['epoch']})")

    S = args.cell
    panels = []
    for i, r in enumerate(chosen):
        bgr = cv2.resize(cv2.imread(r["image_path"], cv2.IMREAD_COLOR), (S, S))
        gt_m = cv2.resize(res[args.arms[0]]["gt_macro"][i].astype(np.uint8), (S, S),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        gt_s = cv2.resize(res[args.arms[0]]["gt_ship"][i].astype(np.uint8), (S, S),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

        stem = r["stem"] if "stem" in r else str(r["image_path"]).split("\\")[-1]
        cells = [caption(bgr.copy(), stem[:34]),
                 caption(overlay_pair(bgr, gt_s, gt_m),
                         f"GT  macro {int(r['n_macro_px']):,}px  cov {cov(gt_s, gt_m):.1f}%")]

        for a in args.arms:
            m, s, v = res[a]["macro"][i], res[a]["ship"][i], res[a]["valid"][i]
            g = res[a]["gt_macro"][i]
            inter, union = int((m & g & v).sum()), int(((m | g) & v).sum())
            iou = inter / union if union else float("nan")
            mm = cv2.resize(m.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
            ss = cv2.resize(s.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
            lab = (f"{a}  IoU {iou:.3f}  cov {cov(ss, mm):.1f}%" if union
                   else f"{a}  (no macro)  cov {cov(ss, mm):.1f}%")
            cells.append(caption(overlay_pair(bgr, ss, mm), lab))

        panels.append(np.hstack(cells))

    out = args.out or (C.DATA_DIR / "diagnostics" /
                       f"arms_{args.arms[0]}_vs_{args.arms[1]}_f{args.fold}.png")
    out = str(out)
    cv2.imwrite(out, np.vstack(panels))
    print(f"\nwrote {out}")
    print("  cols: original | GT | " + " | ".join(args.arms))
    print("  ship = magenta, macro = lime (macro drawn on top of ship)")


if __name__ == "__main__":
    main()
