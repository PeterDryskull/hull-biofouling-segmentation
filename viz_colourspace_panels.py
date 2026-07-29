"""Five-column input-pipeline panels for the colour-space ablation.

Columns, left to right:
  1. original           -- raw RGB, resized to the model's 512x512 input frame
  2. illumination adj.  -- homomorphic flat-field applied, shown back in NATURAL
                           colour so the correction is legible. For the RAW arms
                           there is no such step, so the whole column is a single
                           black block with a centred 'not applicable' label.
  3. in colour space    -- the actual preprocessed array fed to the network. RGB
                           is shown naturally; LAB/HSV have no natural RGB display,
                           so their raw channels are drawn as-is (false colour) --
                           which is the point: the net sees non-RGB numbers.
  4. ground truth       -- ship (magenta) + macro (lime) over the original
  5. prediction         -- predicted ship + macro over the original, + coverage %

One panel PNG per arm checkpoint -> data/ablation/colourspace_panels/. Frames are
a fixed fold's test set (identical across arms), so the columns line up frame-for-
frame when you compare arms. Load-and-render only; trains nothing.

    python viz_colourspace_panels.py              # all 6 arms, ALL folds, 6 frames
    python viz_colourspace_panels.py --fold 2 --n 8
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

import config as C
from augment import val_tf
from checkpoint import load_checkpoint
from dataset import HullDataset, load_manifest
from metrics import coverage_amodal, probs_to_masks
from preprocess import correct_illumination, preprocess_image
from splits import lof_stratified_split, set_seed
from viz import caption, overlay_pair

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ABLATION = C.DATA_DIR / "ablation"
OUT = ABLATION / "colourspace_panels"
SIZE = 512
ARMS = [("LAB", False), ("HSV", False), ("RGB", False),
        ("LAB", True), ("HSV", True), ("RGB", True)]

# Colour of the raw-arm "not applicable" label (BGR). Muted amber -- reads as a
# note/exception without the "error" connotation of red, and pops on black better
# than grey. Swap for (45, 45, 235) red or (200, 200, 200) grey to taste.
NA_COLOR = (60, 180, 225)
NA_LINES = ("RAW ARM", "no illumination", "correction  (N/A)")


def _read_rgb(path: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _rgb_to_cell(rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (SIZE, SIZE))


def _na_column(height: int) -> np.ndarray:
    """One tall black block with the N/A label centred once (raw arms' col 2)."""
    img = np.zeros((height, SIZE, 3), np.uint8)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3
    sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t in NA_LINES]
    line_h = max(s[1] for s in sizes) + 30
    y0 = (height - line_h * len(NA_LINES)) // 2 + sizes[0][1]
    for i, (t, (tw, _)) in enumerate(zip(NA_LINES, sizes)):
        cv2.putText(img, t, ((SIZE - tw) // 2, y0 + i * line_h),
                    font, scale, NA_COLOR, thick, cv2.LINE_AA)
    return img


@torch.no_grad()
def panel_for_arm(cs: str, raw: bool, fold: int, rows: list[dict], n: int) -> None:
    tag = f"_{cs}{'r' if raw else 'c'}_f{fold}"
    ckpt = ABLATION / f"best{tag}.pt"
    if not ckpt.exists():
        print(f"  ! missing {ckpt.name}, skipping")
        return
    # Restores this arm's COLOUR_SPACE, PREPROCESS, norm stats + thresholds.
    model, _ = load_checkpoint(ckpt, DEVICE)

    _, _, test = lof_stratified_split(rows, fold, k=5, holdout_split=True)
    ordered = ([r for r in test if int(r["n_macro_px"]) > 0]
               + [r for r in test if int(r["n_macro_px"]) == 0])
    tf = val_tf()

    orig_c, illum_c, fed_c, gt_c, pred_c = [], [], [], [], []
    for r in ordered[:n]:
        rgb = _read_rgb(r["image_path"])
        orig = _rgb_to_cell(rgb)
        orig_c.append(caption(orig.copy(), "original"))

        # 2. illumination-adjusted, natural colour (corrected arms only)
        if C.PREPROCESS:
            illum = cv2.cvtColor(correct_illumination(rgb), cv2.COLOR_LAB2RGB)
            illum_c.append(caption(_rgb_to_cell(illum), "illumination adj."))

        # 3. the array actually fed to the net
        fed = preprocess_image(rgb)                      # HxWx3 uint8 in COLOUR_SPACE
        fed_bgr = cv2.cvtColor(fed, cv2.COLOR_RGB2BGR) if C.COLOUR_SPACE == "RGB" else fed
        fed_c.append(caption(cv2.resize(fed_bgr, (SIZE, SIZE)),
                             f"fed: {C.COLOUR_SPACE}{'' if C.PREPROCESS else ' (raw)'}"))

        # 4/5. GT + prediction at model resolution, overlaid on the original
        img_t, target, _ = HullDataset([r], tf, preprocess=C.PREPROCESS)[0]
        logits = model(img_t.unsqueeze(0).to(DEVICE).float())
        pred_ship, pred_macro = probs_to_masks(logits.float())
        gt_c.append(caption(overlay_pair(orig.copy(),
                                         (target[C.SHIP_CH] > 0.5).numpy(),
                                         (target[C.MACRO_CH] > 0.5).numpy()), "ground truth"))
        cov = coverage_amodal(pred_ship[0], pred_macro[0])
        pred_c.append(caption(overlay_pair(orig.copy(),
                                           pred_ship[0].cpu().numpy(),
                                           pred_macro[0].cpu().numpy()), f"pred  cov={cov:.1f}%"))

    # Build column-wise so the raw arms' illumination column is ONE black block.
    col_orig = np.vstack(orig_c)
    col_illum = np.vstack(illum_c) if C.PREPROCESS else _na_column(col_orig.shape[0])
    panel = np.hstack([col_orig, col_illum, np.vstack(fed_c),
                       np.vstack(gt_c), np.vstack(pred_c)])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"panel{tag}.png"
    cv2.imwrite(str(path), panel)
    print(f"  wrote {path.name}  ({len(orig_c)} frames x 5 cols)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None,
                    help="a single stratified holdout-split fold; default renders all 5")
    ap.add_argument("--n", type=int, default=6, help="frames per panel (macro-bearing first)")
    args = ap.parse_args()

    set_seed()
    rows = load_manifest()
    folds = [args.fold] if args.fold is not None else list(range(5))
    print(f"rendering {len(ARMS)} arms x {len(folds)} fold(s) -> {OUT}")
    for fold in folds:
        print(f"=== fold {fold} ===")
        for cs, raw in ARMS:
            panel_for_arm(cs, raw, fold, rows, args.n)


if __name__ == "__main__":
    main()
