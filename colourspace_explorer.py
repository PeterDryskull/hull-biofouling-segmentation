r"""Interactive colour-space / illumination explorer -- on the REAL pipeline.

Successor to the June-era `C:\Users\Peter\image_color_convert.py`, which had
drifted from the project. That version applied CLAHE *before* a multiplicative
`L / blur` flat-field, rescaled by the original mean L, and doubled the kernel
(its "radius 105" slider meant a 211px kernel). None of that is what the model
is fed.

This one calls `preprocess.correct_illumination` DIRECTLY -- the same function
`dataset.py` calls every forward pass -- so what you see is what the network
sees, and the two cannot drift apart again. Every slider is a real parameter of
that function or of `preprocess_image`, and each one's default is the current
value in config.py.

Pipeline (mirrors preprocess.preprocess_image):
    BGR -> RGB -> correct_illumination(L only) -> [chroma norm] -> LAB
        -> back to RGB -> convert to the display space you picked

Keys
----
  0 normal (corrected, natural colour)     4 lab      8 LAB-A/B fouling probe
  1 gray    2 hsv    3 hls                 5 luv      f  toggle false colour (8 only)
                                           6 yuv      s  save saved_frame.png
                                           7 xyz      q  quit

Sliders (live, no keypress needed)
----------------------------------
  Correction on/off  -- mirrors config.PREPROCESS (off = the raw arm)
  Gauss kernel       -- config.GAUSS_KERNEL, forced odd. Used as-is, NOT doubled.
  Mode log/divide    -- config.FLATFIELD_MODE
  Rescale pct x10    -- config.RESCALE_PERCENTILE; 0 = None (raw min/max)
  CLAHE clip x10     -- config.USE_CLAHE / CLAHE_CLIP; 0 = off (the project default)
  CLAHE tile         -- config.CLAHE_TILE
  Chroma norm        -- config.CHROMA_NORM (grey-world A/B recentre)
  A / B threshold    -- the mode-8 fouling probe only; not part of the pipeline

Nothing here writes to config.py; overrides are per-frame arguments only.

    python colourspace_explorer.py
    python colourspace_explorer.py --image path\to\frame.jpg
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import config as C
from preprocess import correct_illumination, normalise_chroma

WINDOW = "Hull analyser (project pipeline)"
DEFAULT_IMAGE = Path(r"C:\Users\Peter\Documents\cawthron\LOF1_Hull_P6140272.jpg")

# Display-only spaces. Wider than the model's LAB/HSV/RGB on purpose -- this is
# an exploration tool, and seeing luv/yuv/xyz is the point of having it.
COLOR_SPACES = {
    "1: gray": cv2.COLOR_BGR2GRAY,
    "2: hsv": cv2.COLOR_BGR2HSV,
    "3: hls": cv2.COLOR_BGR2HLS,
    "4: lab": cv2.COLOR_BGR2LAB,
    "5: luv": cv2.COLOR_BGR2LUV,
    "6: yuv": cv2.COLOR_BGR2YUV,
    "7: xyz": cv2.COLOR_BGR2XYZ,
}
LAB_A_KEY = ord("8")

# (name, default, max) -- defaults read from config so the tool opens showing
# exactly the current pipeline.
SLIDERS = [
    ("Correction on/off", int(C.PREPROCESS), 1),
    ("Gauss kernel", C.GAUSS_KERNEL, 301),
    ("Mode 0log 1div", 0 if C.FLATFIELD_MODE == "log" else 1, 1),
    ("Rescale pct x10", int((C.RESCALE_PERCENTILE or 0.0) * 10), 50),
    ("CLAHE clip x10", int(C.CLAHE_CLIP * 10) if C.USE_CLAHE else 0, 400),
    ("CLAHE tile", C.CLAHE_TILE, 32),
    ("Chroma norm", int(C.CHROMA_NORM), 1),
    ("A threshold", 105, 255),
    ("B threshold", 161, 255),
]


def _nothing(_):
    pass


def pick_image(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    if DEFAULT_IMAGE.exists():
        return DEFAULT_IMAGE
    rows = list(csv.DictReader(open(C.MANIFEST)))          # fall back to the dataset
    return Path(sorted(rows, key=lambda r: int(r["n_macro_px"]), reverse=True)[0]["image_path"])


def corrected_bgr(bgr: np.ndarray, p: dict) -> np.ndarray:
    """Run the project's correction and hand back a natural-colour BGR image.

    `preprocess_image` is not called directly because it only speaks the model's
    three spaces (LAB/HSV/RGB); this reproduces its exact order and then leaves
    the result in BGR so any display space can be derived from it.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if not p["on"]:                                        # the raw arm
        return bgr
    lab = correct_illumination(
        rgb,
        gauss_kernel=p["kernel"],
        eps=C.FLATFIELD_EPS,
        mode=p["mode"],
        rescale_percentile=p["pct"],
        use_clahe=p["clip"] > 0,
        clahe_clip=max(p["clip"], 0.1),
        tile=max(2, p["tile"]),
    )
    if p["chroma"]:
        lab = normalise_chroma(lab)
    return cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), cv2.COLOR_RGB2BGR)


def lab_ab_channels(bgr: np.ndarray):
    """Contrast-stretched LAB A and B. A: green<->red, B: blue<->yellow."""
    _, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    return (cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX),
            cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX))


def lab_ab_false_colour(bgr: np.ndarray, a_thr: int, b_thr: int):
    """Mark pixels clearing BOTH thresholds. Exploration only -- the model does
    not threshold colour channels; it is a trained segmenter."""
    a_norm, b_norm = lab_ab_channels(bgr)
    mask = (a_norm > a_thr) & (b_norm > b_thr)
    bg = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    overlay = bg.copy()
    overlay[mask] = (60, 20, 255)
    return cv2.addWeighted(bg, 0.4, overlay, 0.6, 0), mask


def read_sliders() -> dict:
    get = lambda n: cv2.getTrackbarPos(n, WINDOW)          # noqa: E731
    pct = get("Rescale pct x10") / 10.0
    return {
        "on": bool(get("Correction on/off")),
        "kernel": max(3, get("Gauss kernel") | 1),         # force odd; the
        "mode": "log" if get("Mode 0log 1div") == 0 else "divide",
        "pct": pct if pct > 0 else None,                   # 0 -> None (min/max)
        "clip": get("CLAHE clip x10") / 10.0,
        "tile": get("CLAHE tile"),
        "chroma": bool(get("Chroma norm")),
        "a_thr": get("A threshold"),
        "b_thr": get("B threshold"),
    }


def describe(p: dict) -> str:
    """The live pipeline state, for the window title."""
    if not p["on"]:
        return "RAW (correction off)"
    clahe = "off" if p["clip"] <= 0 else f"{p['clip']:.1f}/{max(2, p['tile'])}px"
    chroma = "  chroma" if p["chroma"] else ""
    return f"{p['mode']}  k={p['kernel']}  pct={p['pct']}  clahe={clahe}{chroma}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive colour-space explorer.")
    ap.add_argument("--image", default=None, help="frame to inspect (default: a cawthron frame)")
    args = ap.parse_args()

    path = pick_image(args.image)
    image = cv2.imread(str(path))
    if image is None:
        print(f"ERROR: could not load image:\n  {path}")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    img_h, img_w = image.shape[:2]
    scale = min(1280 / img_w, (960 - 260) / img_h, 1.0)
    cv2.resizeWindow(WINDOW, max(800, int(img_w * scale)), max(600, int(img_h * scale) + 260))
    for name, default, top in SLIDERS:
        cv2.createTrackbar(name, WINDOW, default, top, _nothing)

    space_names = list(COLOR_SPACES)
    current_space = space_names[1]
    lab_a_mode = False
    false_colour = False
    key_map = {ord("0"): None, **{ord(str(i + 1)): n for i, n in enumerate(COLOR_SPACES)}}

    print("\n-- Controls -----------------------------------------")
    print("  0 normal   1 gray   2 hsv   3 hls   4 lab   5 luv   6 yuv   7 xyz")
    print("  8 LAB-A/B fouling probe    f false colour (8 only)    s save    q quit")
    print("-----------------------------------------------------")
    print("correction: preprocess.correct_illumination  (the pipeline's own function)")
    print(f"config defaults: kernel={C.GAUSS_KERNEL}  mode={C.FLATFIELD_MODE}  "
          f"pct={C.RESCALE_PERCENTILE}  clahe={C.USE_CLAHE}  chroma={C.CHROMA_NORM}")
    print(f"loaded: {path.name}  ({img_w} x {img_h} px)\n")

    while True:
        p = read_sliders()
        result = corrected_bgr(image, p)

        if lab_a_mode:
            if false_colour:
                display, mask = lab_ab_false_colour(result, p["a_thr"], p["b_thr"])
                head = (f"LAB-AB probe  A>{p['a_thr']} AND B>{p['b_thr']}  "
                        f"flagged {100.0 * mask.sum() / mask.size:.1f}%")
            else:
                display = lab_ab_channels(result)[0]
                head = f"LAB-A greyscale  A threshold {p['a_thr']}"
        elif current_space is None:
            display, head = result, "0: normal (corrected, natural colour)"
        else:
            display, head = cv2.cvtColor(result, COLOR_SPACES[current_space]), current_space

        cv2.setWindowTitle(WINDOW, f"{head}  |  {describe(p)}  |  s=save  q=quit")
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key in key_map:
            current_space, lab_a_mode = key_map[key], False
            print(f"  -> {'normal (corrected)' if current_space is None else current_space}")
        elif key == LAB_A_KEY:
            lab_a_mode = True
            print("  -> LAB-A/B fouling probe  (f = false colour)")
        elif key == ord("f"):
            if lab_a_mode:
                false_colour = not false_colour
                print(f"  -> false colour: {'ON' if false_colour else 'OFF'}")
            else:
                print("  (false colour is mode-8 only -- press 8 first)")
        elif key == ord("s"):
            cv2.imwrite("saved_frame.png", display)
            print("  -> saved saved_frame.png")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
