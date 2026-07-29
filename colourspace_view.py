"""Visual comparison of colour spaces for a flat-field-corrected hull image.

Applies the Gaussian illumination correction, then for each major colour space
shows: the combined raw 3-channel array (displayed as if RGB -> false colour for
non-RGB spaces, e.g. LAB looks yellowish) plus the three channels separately,
which is what actually gets stacked and fed to the model.

    python colourspace_view.py [optional/path/to/image.jpg]
"""
from __future__ import annotations

import csv
import sys

import cv2
import numpy as np

import config as C
from preprocess import correct_illumination

CELL = 300


def fit(img):
    return cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_AREA)


def labelled(img_bgr, text):
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (CELL, 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def combined_false_colour(arr_native):
    """Show the raw 3-channel bytes as a naive RGB image (RGB->BGR to save)."""
    return cv2.cvtColor(fit(arr_native), cv2.COLOR_RGB2BGR)


def channel_strip(arr_native, names):
    chans = cv2.split(fit(arr_native))
    return [labelled(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR), n) for c, n in zip(chans, names)]


def pick_image() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    rows = list(csv.DictReader(open(C.MANIFEST)))
    return sorted(rows, key=lambda r: int(r["n_macro_px"]), reverse=True)[0]["image_path"]


def main() -> None:
    path = pick_image()
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    lab = correct_illumination(rgb)                       # corrected L + original A,B
    corrected_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)  # evened-out RGB to convert from

    spaces = [
        ("RGB", corrected_rgb, ("R", "G", "B")),
        ("LAB", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2LAB), ("L", "A", "B")),
        ("HSV", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2HSV), ("H", "S", "V")),
        ("HLS", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2HLS), ("H", "L", "S")),
        ("YCrCb", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2YCrCb), ("Y", "Cr", "Cb")),
        ("LUV", cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2LUV), ("L", "U", "V")),
    ]

    rows_img = []
    for name, arr, names in spaces:
        combined = labelled(combined_false_colour(arr), f"{name}  (combined)")
        rows_img.append(np.hstack([combined, *channel_strip(arr, names)]))
    grid = np.vstack(rows_img)

    out = C.DATA_DIR / "colourspaces_view.png"
    cv2.imwrite(str(out), grid)
    print(f"image: {path.split(chr(92))[-1]}")
    print(f"wrote {out}  ({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    main()
