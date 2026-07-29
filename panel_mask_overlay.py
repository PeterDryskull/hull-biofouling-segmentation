r"""Single row: a frame beside the same frame under its Label Studio mask.

For the methodology chapter -- shows what an annotation actually is. Masks are
read from the exported PNGs named in data/manifest.csv, so what you see is the
ground truth the loss and the metrics use, not a re-render of it.

Colours follow config.VIZ_COLORS (ship magenta, macro lime) at 50% blend, the
same convention as every other visualiser in the project.

The frame is resolved through the MANIFEST, not by the path you type: the mask
was drawn on the Label Studio upload copy, so the manifest's own image_path is
the one guaranteed to be pixel-aligned with it. Naming the cawthron original is
fine -- only the stem is matched.

    python panel_mask_overlay.py --frame LOF2_Propeller_P6140432 --out shipSill
    python panel_mask_overlay.py --frame LOF2_Propeller_P6140432 --channels both
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

import config as C
from viz import overlay

OUT_DIR = C.DATA_DIR / "preprocessing"
GAP = 6
BG = (255, 255, 255)


def find_row(frame: str) -> dict:
    """Match a manifest row by frame stem, ignoring the upload-UUID prefix.

    The P-number is the real frame identity (the UUID is just which upload it
    came in on, and the same photo has been imported twice before), so that is
    what gets matched when a bare id is given.
    """
    stem = Path(frame).stem
    ident = m.group(0) if (m := re.search(r"P\d{7}", stem)) else stem
    rows = [r for r in csv.DictReader(open(C.MANIFEST)) if ident in r["image_path"]]
    if not rows:
        raise SystemExit(f"no manifest row matching {ident!r} -- re-run export_masks.py?")
    if len(rows) > 1:
        raise SystemExit(f"{len(rows)} rows match {ident!r}: " +
                         ", ".join(Path(r["image_path"]).name for r in rows))
    return rows[0]


def load_mask(path: str, shape: tuple[int, int]) -> np.ndarray:
    """Binary mask as bool. 255 is the macro ignore band and is NOT painted."""
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"missing mask {path}")
    if m.shape != shape:
        raise SystemExit(f"mask {Path(path).name} is {m.shape}, image is {shape}")
    return m == 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", required=True, help="frame id, filename or path")
    ap.add_argument("--channels", default="ship", choices=["ship", "macro", "both"])
    ap.add_argument("--out", default=None, help="output stem (default: <frame>_<channels>)")
    args = ap.parse_args()

    row = find_row(args.frame)
    bgr = cv2.imread(row["image_path"])
    if bgr is None:
        raise SystemExit(f"could not read {row['image_path']}")
    shape = bgr.shape[:2]

    painted = bgr.copy()
    if args.channels in ("ship", "both"):
        painted = overlay(painted, load_mask(row["ship_mask_path"], shape),
                          C.VIZ_COLORS["ship"])
    if args.channels in ("macro", "both"):
        painted = overlay(painted, load_mask(row["macro_mask_path"], shape),
                          C.VIZ_COLORS["macro"])

    gutter = np.full((shape[0], GAP, 3), BG, np.uint8)
    strip = np.hstack([bgr, gutter, painted])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.out or f"{Path(row['image_path']).stem}_{args.channels}"
    path = OUT_DIR / f"{stem}.png"
    cv2.imwrite(str(path), strip)
    print(f"frame  {Path(row['image_path']).name}")
    print(f"  ship {int(row['n_ship_px']):,} px   macro {int(row['n_macro_px']):,} px")
    print(f"  wrote {path}  ({strip.shape[1]}x{strip.shape[0]})  channels={args.channels}")


if __name__ == "__main__":
    main()
