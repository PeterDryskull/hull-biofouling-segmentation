r"""Two example rows: frames with no macrofouling, and frames with it.

Illustrates the macro channel's decision for the methodology chapter -- the
macro-negative row is the slimed/clean hull that the LOF1 block supplies (the
single largest source of macro-negative supervision, and the #1 false-positive
risk), the macro-positive row is visible macrofouling.

Each row is one PNG: the source frames side by side at native size, with the
label banded across the top so it survives being scaled down in a document.

    python panels_macro_examples.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config as C

SRC = Path(r"C:\Users\Peter\Documents\cawthron")
OUT = C.DATA_DIR / "preprocessing"

ROWS = {
    "notMacro": ["LOF1_Hull_P6140271.jpg",
                 "LOF1_Hull_P6040377.jpg",
                 "LOF1_Hull_P6140094.jpg"],
    "yesMacro": ["LOF3_Rudder_P6150573.jpg",
                 "LOF2_Hull_P6151079.jpg"],
}

BAND_H = 44          # label band height, px
GAP = 6              # gutter between frames, px
BG = (255, 255, 255)  # gutter / band background


def build_row(label: str, names: list[str]) -> np.ndarray:
    imgs = []
    for n in names:
        img = cv2.imread(str(SRC / n))
        if img is None:
            raise FileNotFoundError(SRC / n)
        imgs.append(img)

    h = min(i.shape[0] for i in imgs)
    imgs = [i if i.shape[0] == h else
            cv2.resize(i, (round(i.shape[1] * h / i.shape[0]), h)) for i in imgs]

    # White gutters so adjacent frames read as separate images, not one photo.
    gutter = np.full((h, GAP, 3), BG, np.uint8)
    strip = imgs[0]
    for img in imgs[1:]:
        strip = np.hstack([strip, gutter, img])

    band = np.full((BAND_H, strip.shape[1], 3), BG, np.uint8)
    cv2.putText(band, label, (10, BAND_H - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.95, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([band, strip])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for label, names in ROWS.items():
        row = build_row(label, names)
        path = OUT / f"{label}.png"
        cv2.imwrite(str(path), row)
        print(f"wrote {path.name}  ({row.shape[1]}x{row.shape[0]})  {len(names)} frames")


if __name__ == "__main__":
    main()
