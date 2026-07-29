"""Render every labelled frame with ONLY the macro overlay, for fast eyeball triage.

The problem this solves: re-checking macro labels across 400+ frames inside Label
Studio costs several clicks per frame (open task, find the region list, hide the
ship layer) because LS is an *editor*. Reviewing is not editing. This writes one
full-resolution PNG per frame to a folder, so you arrow-key through them in any
image viewer at zero clicks per frame, note the ids that need work, and only open
those in LS.

Ship is never drawn -- not hidden, simply not rendered -- so painted macro is
unambiguous against the raw imagery.

    python macro_review_sheet.py                  # frames with NO macro painted (default)
    python macro_review_sheet.py --which all      # every labelled frame
    python macro_review_sheet.py --which macro    # only frames that DO have macro
    python macro_review_sheet.py --lof 1          # restrict to one LOF band
    python macro_review_sheet.py --contours       # outline macro instead of filling it

Default is `--which none`: frames currently holding zero macro pixels are where
"I read it as heavy slime and left it unpainted" hides. Filenames are
`0001_LOF1_Hull_P6030348.png`, so the viewer's title bar IS the frame id -- write
down the ones to fix, then filter for them in LS (Filters -> image -> contains).

Read-only with respect to the dataset: reads the manifest and mask PNGs, writes
only into the output folder. No model, no checkpoint, nothing to configure.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

import config as C
from viz import overlay

OUT_DIR = C.DATA_DIR / "macro_review"


def load_rows() -> list[dict]:
    with open(C.MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def select(rows: list[dict], which: str, lof: str | None) -> list[dict]:
    if which == "none":
        rows = [r for r in rows if int(r["n_macro_px"]) == 0]
    elif which == "macro":
        rows = [r for r in rows if int(r["n_macro_px"]) > 0]
    if lof is not None:
        rows = [r for r in rows if r["lof"] == lof]
    return rows


def render(row: dict, contours: bool) -> np.ndarray:
    """Original frame + macro only (no ship), captioned with id and macro px."""
    bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
    macro = cv2.imread(row["macro_mask_path"], cv2.IMREAD_GRAYSCALE)

    painted = macro == 1
    if contours:
        cnts, _ = cv2.findContours(painted.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        out = bgr.copy()
        cv2.drawContours(out, cnts, -1, C.VIZ_COLORS["macro"], 2)
    else:
        out = overlay(bgr, painted, C.VIZ_COLORS["macro"])

    stem = Path(row["image_path"]).stem
    n = int(row["n_macro_px"])
    label = f"{stem}   macro={n:,}px" if n else f"{stem}   NO MACRO PAINTED"

    # Caption on a strip below the image so it never covers fouling.
    strip = np.zeros((30, out.shape[1], 3), np.uint8)
    cv2.putText(strip, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([out, strip])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=("none", "macro", "all"), default="none",
                    help="none = frames with zero macro painted (default, the suspects)")
    ap.add_argument("--lof", default=None, help="restrict to one LOF band, e.g. 1")
    ap.add_argument("--contours", action="store_true",
                    help="outline macro instead of filling it (keeps texture visible)")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    rows = select(load_rows(), args.which, args.lof)
    if not rows:
        raise SystemExit("no frames matched -- check --which/--lof")

    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)                     # stale pages would misnumber the run
    out_dir.mkdir(parents=True)

    rows.sort(key=lambda r: Path(r["image_path"]).stem)
    for i, row in enumerate(rows, 1):
        img = render(row, args.contours)
        # Strip the LS upload UUID prefix so the visible name is the frame id.
        stem = Path(row["image_path"]).stem.split("-", 1)[-1]
        cv2.imwrite(str(out_dir / f"{i:04d}_{stem}.png"), img)

    print(f"wrote {len(rows)} page(s) -> {out_dir}")
    print("Open the first one and hold the arrow key. Ship is NOT drawn; anything")
    print("macro-coloured is what you already painted -- everything else is unpainted.")
    print("Note the ids needing work, then in LS: Filters -> image -> contains.")


if __name__ == "__main__":
    main()
