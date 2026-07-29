r"""Three preprocessing illustration panels, all on one frame.

Renders what the preprocessing choices actually do, using the project's own
functions (`preprocess.preprocess_image` / `correct_illumination`) so the panels
cannot drift from the pipeline.

  1. raw_spaces      -- correction OFF, in RGB / HSV / LAB. The three "raw" arms
                        of the colour-space ablation. HSV and LAB have no natural
                        RGB rendering, so their arrays are drawn as-is (false
                        colour) -- that IS the point: the network sees non-RGB
                        numbers, not a picture.
  2. rgb_corrections -- RGB raw | CLAHE only | Gaussian only. Isolates the two
                        operations. "Gaussian only" is the project default
                        (homomorphic log flat-field, CLAHE off); "CLAHE only" is
                        a DIAGNOSTIC composition, not a pipeline arm -- the
                        pipeline never applies CLAHE without the flat-field.
  3. lab_ab_threshold-- the LAB A/B chroma probe: the original beside what the
                        two thresholds flag. Exploration only; the model is a
                        trained segmenter and thresholds nothing.

    python panels_preprocessing.py [--image PATH] [--a 105] [--b 161]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from preprocess import correct_illumination, preprocess_image
from viz import caption

DEFAULT_IMAGE = Path(r"C:\Users\Peter\Documents\cawthron\LOF1_Hull_P6140272.jpg")
OUT = C.DATA_DIR / "preprocessing"


def _bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def clahe_only(rgb: np.ndarray) -> np.ndarray:
    """CLAHE on L, with NO flat-field. Same operator and settings the pipeline
    would use (config.CLAHE_CLIP / CLAHE_TILE), just without the correction it
    normally follows -- so the two effects can be told apart."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=(C.CLAHE_TILE,) * 2)
    return cv2.cvtColor(cv2.merge([op.apply(L), A, B]), cv2.COLOR_LAB2RGB)


def panel_raw_spaces(rgb: np.ndarray) -> np.ndarray:
    """Correction off, encoded into each of the model's three input spaces."""
    cells = []
    for space in ("RGB", "HSV", "LAB"):
        arr = preprocess_image(rgb, preprocess=False, colour_space=space)
        # RGB gets a real RGB->BGR convert; HSV/LAB are shown as raw bytes.
        img = _bgr(arr) if space == "RGB" else arr.copy()
        cells.append(caption(img, f"{space} raw (no correction)"))
    return np.hstack(cells)


def panel_rgb_corrections(rgb: np.ndarray) -> np.ndarray:
    """One space (RGB), three correction states, so the variable is isolated."""
    gauss = cv2.cvtColor(correct_illumination(rgb, use_clahe=False), cv2.COLOR_LAB2RGB)
    return np.hstack([
        caption(_bgr(rgb), "RGB raw"),
        caption(_bgr(clahe_only(rgb)), f"CLAHE only (clip {C.CLAHE_CLIP}, {C.CLAHE_TILE}px)"),
        caption(_bgr(gauss), f"Gaussian only  k={C.GAUSS_KERNEL} {C.FLATFIELD_MODE}  <- pipeline"),
    ])


def panel_lab_ab(rgb: np.ndarray, a_thr: int, b_thr: int) -> np.ndarray:
    """Original beside what the two chroma thresholds flag.

    A pixel must clear BOTH thresholds: A (green-/red+) catches orange/rust
    fouling, B (blue-/yellow+) then rejects the green-grey hull pixels that
    happen to score moderately on A. Background is desaturated so the flagged
    pixels read against it.
    """
    _, A, B = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    a_n = cv2.normalize(A, None, 0, 255, cv2.NORM_MINMAX)
    b_n = cv2.normalize(B, None, 0, 255, cv2.NORM_MINMAX)
    mask = (a_n > a_thr) & (b_n > b_thr)

    grey = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR)
    over = grey.copy()
    over[mask] = (60, 20, 255)                       # BGR: vivid magenta-red
    blended = cv2.addWeighted(grey, 0.4, over, 0.6, 0)
    pct = 100.0 * mask.sum() / mask.size

    return np.hstack([
        caption(_bgr(rgb), "original"),
        caption(blended, f"LAB A>{a_thr} AND B>{b_thr}   flagged {pct:.1f}%"),
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--a", type=int, default=105, help="LAB A threshold")
    ap.add_argument("--b", type=int, default=161, help="LAB B threshold")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        print(f"ERROR: could not load {args.image}")
        return
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    OUT.mkdir(parents=True, exist_ok=True)
    panels = {
        "raw_spaces": panel_raw_spaces(rgb),
        "rgb_corrections": panel_rgb_corrections(rgb),
        "lab_ab_threshold": panel_lab_ab(rgb, args.a, args.b),
    }
    print(f"frame: {Path(args.image).name}  ({rgb.shape[1]} x {rgb.shape[0]} px)")
    for name, img in panels.items():
        path = OUT / f"{name}.png"
        cv2.imwrite(str(path), img)
        print(f"  wrote {path.name}  ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
