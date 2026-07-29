r"""Two-arm prediction comparison built from the existing colour-space panels.

Composites selected rows of `data/ablation/colourspace_panels/panel_<arm>_f<n>.png`
into one figure: original | ground truth | arm A prediction | arm B prediction.

Both source panels are rendered from the same fold, so they cover the same frames
in the same order -- verified here rather than assumed, since the whole figure is
worthless if the rows do not correspond.

Columns dropped from the source, and why:
  1 (illumination adj.) -- a solid black "N/A" block for raw arms; no content.
  2 (in colour space)   -- shows the input encoding, not performance. Keeping it
                           would put six 512px columns across the text block,
                           about 26mm each, too small to read.

    python panel_arm_compare_f1.py
    python panel_arm_compare_f1.py --arms LABr RGBr --fold 1 --rows 1 2 4 5
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

import config as C

SRC = C.DATA_DIR / "ablation" / "colourspace_panels"
OUT = C.DATA_DIR / "preprocessing"
CELL = 512
COL = {"original": 0, "illum": 1, "fed": 2, "gt": 3, "pred": 4}
BAND = 46
GAP = 5
BG = (255, 255, 255)


def col(img: np.ndarray, name: str, row: int) -> np.ndarray:
    c = COL[name]
    return img[row * CELL:(row + 1) * CELL, c * CELL:(c + 1) * CELL]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs=2, default=["LABr", "RGBr"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 5],
                    help="1-indexed rows of the source panel")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a, b = args.arms
    A = cv2.imread(str(SRC / f"panel_{a}_f{args.fold}.png"))
    B = cv2.imread(str(SRC / f"panel_{b}_f{args.fold}.png"))
    if A is None or B is None:
        raise SystemExit(f"missing panel for {a}/{b} fold {args.fold}")
    if not np.array_equal(A[:, :CELL], B[:, :CELL]):
        raise SystemExit("the two panels do not show the same frames -- refusing to composite")

    rows = [r - 1 for r in args.rows]
    if max(rows) >= A.shape[0] // CELL:
        raise SystemExit(f"row {max(rows) + 1} out of range ({A.shape[0] // CELL} rows)")

    gap_v = np.full((CELL, GAP, 3), BG, np.uint8)
    strips = []
    for r in rows:
        cells = [col(A, "original", r), col(A, "gt", r), col(A, "pred", r), col(B, "pred", r)]
        strip = cells[0]
        for c in cells[1:]:
            strip = np.hstack([strip, gap_v, c])
        strips.append(strip)

    width = strips[0].shape[1]
    gap_h = np.full((GAP, width, 3), BG, np.uint8)
    body = strips[0]
    for s in strips[1:]:
        body = np.vstack([body, gap_h, s])

    # Header: the per-cell captions are burnt into the source and do not name
    # which arm produced each prediction, so label the columns explicitly.
    band = np.full((BAND, width, 3), BG, np.uint8)
    titles = ["original", "ground truth", f"{a} prediction", f"{b} prediction"]
    for i, t in enumerate(titles):
        x = i * (CELL + GAP)
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(band, t, (x + (CELL - tw) // 2, BAND - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)

    out = np.vstack([band, body])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (args.out or f"arms_{a}_{b}_f{args.fold}.png")
    cv2.imwrite(str(path), out)
    print(f"wrote {path}  ({out.shape[1]}x{out.shape[0]})  rows {args.rows}")


if __name__ == "__main__":
    main()
