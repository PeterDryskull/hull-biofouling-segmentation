"""On-the-fly preprocessing + one-off dataset statistics.

Contains the illumination-correction function used live in the Dataset, plus two
helpers you run once to populate config.py:

    python preprocess.py            # prints NORM_MEAN/STD and per-channel POS_WEIGHT

- correct_illumination : retinex / homomorphic flat-field on the L channel only
  (no CLAHE by default). Returns a 3-channel LAB uint8 image.
- compute_norm_stats   : per-channel mean/std over the *corrected* images.
- compute_pos_weight   : per-channel BCE positive-class weight (ship, macro) from
  the two binary masks -- macro is rare, so its positives get up-weighted.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

import config as C


# --------------------------------------------------------------------------- #
# Illumination correction (called live in the Dataset, on the FULL frame before
# any crop -- the blur estimates the gradient over the whole image).
# --------------------------------------------------------------------------- #
def _rescale_L(Lc: np.ndarray, percentile: float | None) -> np.ndarray:
    """Stretch a flat-fielded L (any range) to uint8 0-255.

    percentile=None -> min/max (fragile: single glint/dead pixel sets the range).
    percentile=p     -> anchor the stretch on the p-th and (100-p)-th percentiles
                        and clip the tails, so outliers can't crush the mid-tones.
    Per-image either way (keeps the adaptive contrast stretch).
    """
    if percentile is None:
        lo, hi = float(Lc.min()), float(Lc.max())
    else:
        lo, hi = (float(x) for x in np.percentile(Lc, [percentile, 100.0 - percentile]))
    if hi <= lo:
        hi = lo + 1e-6                                              # flat image guard
    out = np.clip((Lc - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return out.astype(np.uint8)


def correct_illumination(
    rgb: np.ndarray,
    gauss_kernel: int = C.GAUSS_KERNEL,
    eps: float = C.FLATFIELD_EPS,
    mode: str = C.FLATFIELD_MODE,
    rescale_percentile: float | None = C.RESCALE_PERCENTILE,
    use_clahe: bool = C.USE_CLAHE,
    clahe_clip: float = C.CLAHE_CLIP,
    tile: int = C.CLAHE_TILE,
) -> np.ndarray:
    """Flat-field the L channel only. Returns 3-channel LAB uint8.

    `rgb` is an HxWx3 uint8 RGB image. `gauss_kernel` must be odd and much larger
    than fouling features (consistent across the dataset and at inference). `mode`
    is "log" (homomorphic, default) or "divide" (multiplicative); `eps` guards
    both against near-zero values. The stretched result is rescaled to 0-255 via
    `rescale_percentile` (see _rescale_L). A and B are left untouched.
    """
    assert gauss_kernel % 2 == 1, "gauss_kernel must be odd"
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    Lf = L.astype(np.float32)
    illum = cv2.GaussianBlur(Lf, (gauss_kernel, gauss_kernel), 0)   # low-freq illumination estimate
    if mode == "log":                                              # homomorphic (stay in log space)
        Lc = np.log(Lf + eps) - np.log(illum + eps)
    elif mode == "divide":                                         # multiplicative flat-field
        Lc = Lf / (illum + eps)
    else:
        raise ValueError(f"unknown FLATFIELD_MODE {mode!r} (expected 'log' or 'divide')")
    L = _rescale_L(Lc, rescale_percentile)                         # -> uint8 0-255
    if use_clahe:
        L = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile, tile)).apply(L)
    return cv2.merge([L, A, B])


def normalise_chroma(lab: np.ndarray) -> np.ndarray:
    """Grey-world: recentre A and B on their own per-image mean (-> neutral 128).

    Removes the per-frame colour cast that drifts between images, so macro's
    relative chroma offset lands at consistent absolute A/B values. L is untouched.
    """
    L, A, B = cv2.split(lab)

    def _centre(ch: np.ndarray) -> np.ndarray:
        out = ch.astype(np.float32) - float(ch.mean()) + 128.0
        return np.clip(out, 0, 255).astype(np.uint8)

    return cv2.merge([L, _centre(A), _centre(B)])


def preprocess_image(
    rgb: np.ndarray,
    preprocess: bool | None = None,
    colour_space: str | None = None,
    chroma_norm: bool | None = None,
) -> np.ndarray:
    """Full on-the-fly preprocessing -> the 3-channel uint8 image fed to the model.

    Order: (flat-field L) -> (optional chroma norm) -> convert to COLOUR_SPACE.
    We correct ONCE in L, then convert that single corrected image into the chosen
    input space (LAB / RGB / HSV) -- don't correct separately per space.

    preprocess=False skips the flat-field correction but STILL encodes the image
    into COLOUR_SPACE, so the raw arms form a clean 2x3 factorial with the
    corrected arms (correction on/off  x  LAB/HSV/RGB). All three params resolve
    from config when None, so a runtime override of C.PREPROCESS / C.COLOUR_SPACE
    takes effect (default args would otherwise bind once, at import).
    """
    preprocess = C.PREPROCESS if preprocess is None else preprocess
    colour_space = (C.COLOUR_SPACE if colour_space is None else colour_space).upper()
    chroma_norm = C.CHROMA_NORM if chroma_norm is None else chroma_norm
    if not preprocess:                                   # raw arm: no flat-field,
        if colour_space == "LAB":                        # still encode in the space
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        if colour_space == "HSV":
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        if colour_space == "RGB":
            return rgb
        raise ValueError(f"unknown COLOUR_SPACE {colour_space!r} (expected LAB/RGB/HSV)")
    lab = correct_illumination(rgb)
    if chroma_norm:
        lab = normalise_chroma(lab)
    if colour_space == "LAB":
        return lab                                        # corrected LAB (default)
    rgb_corr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)      # single corrected image
    if colour_space == "RGB":
        return rgb_corr
    if colour_space == "HSV":
        return cv2.cvtColor(rgb_corr, cv2.COLOR_RGB2HSV)
    raise ValueError(f"unknown COLOUR_SPACE {colour_space!r} (expected LAB/RGB/HSV)")


def to_display_bgr(proc: np.ndarray, colour_space: str | None = None) -> np.ndarray:
    """Convert a model-space image back to a human-viewable BGR image.

    Keys off COLOUR_SPACE only: the raw arms (PREPROCESS=False) still encode the
    frame in LAB/HSV/RGB, so display must undo that encoding whether or not the
    illumination correction ran.
    """
    colour_space = (C.COLOUR_SPACE if colour_space is None else colour_space).upper()
    if colour_space == "LAB":
        rgb = cv2.cvtColor(proc, cv2.COLOR_LAB2RGB)
    elif colour_space == "HSV":
        rgb = cv2.cvtColor(proc, cv2.COLOR_HSV2RGB)
    else:                                                 # RGB
        rgb = proc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _manifest_rows() -> list[dict]:
    with open(C.MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# One-off statistics
# --------------------------------------------------------------------------- #
def compute_norm_stats(rows: list[dict] | None = None) -> tuple[list[float], list[float]]:
    """Per-channel mean/std over the preprocessed images, on a [0,1] scale.

    Uses the full preprocess chain (COLOUR_SPACE + CHROMA_NORM), so the stats
    always match the active config -- RE-RUN this after changing either flag.
    NOTE: for the real run, restrict `rows` to the training split to avoid
    leaking val/test statistics.
    """
    rows = rows or _manifest_rows()
    n_pix = 0
    csum = np.zeros(3, dtype=np.float64)
    csum_sq = np.zeros(3, dtype=np.float64)
    for r in rows:
        img = preprocess_image(_read_rgb(r["image_path"])).astype(np.float64) / 255.0
        flat = img.reshape(-1, 3)
        n_pix += flat.shape[0]
        csum += flat.sum(0)
        csum_sq += (flat ** 2).sum(0)
    mean = csum / n_pix
    std = np.sqrt(csum_sq / n_pix - mean ** 2)
    return mean.tolist(), std.tolist()


def compute_pos_weight(
    rows: list[dict] | None = None, power: float = C.WEIGHT_POWER
) -> list[float]:
    """Per-channel BCE positive-class weight (ship, macro) from the two masks.

    For each channel, pos_weight = (#negative / #positive) ** power, matching the
    inverse-frequency idea but for a binary channel. `power` softens it: 1.0 =
    full inverse-frequency (aggressive on rare macro -> floods predictions), 0.5 =
    sqrt (the sane default from the log). Ignore pixels (255) count as neither.
    """
    rows = rows or _manifest_rows()
    pos = np.zeros(C.NUM_CHANNELS, dtype=np.float64)
    neg = np.zeros(C.NUM_CHANNELS, dtype=np.float64)
    key = {C.SHIP_CH: "ship_mask_path", C.MACRO_CH: "macro_mask_path"}
    for r in rows:
        for ch in range(C.NUM_CHANNELS):
            m = cv2.imread(r[key[ch]], cv2.IMREAD_GRAYSCALE)
            pos[ch] += int((m == 1).sum())
            neg[ch] += int((m == 0).sum())            # 255 (ignore) excluded
    ratio = neg / np.clip(pos, 1.0, None)
    return (ratio ** power).tolist()


if __name__ == "__main__":
    rows = _manifest_rows()
    print(f"Using {len(rows)} images from {C.MANIFEST.name}\n")

    mean, std = compute_norm_stats(rows)
    print("# paste into config.py:")
    print(f"NORM_MEAN = ({mean[0]:.5f}, {mean[1]:.5f}, {mean[2]:.5f})")
    print(f"NORM_STD  = ({std[0]:.5f}, {std[1]:.5f}, {std[2]:.5f})")

    pw = compute_pos_weight(rows)
    names = [C.CHANNEL_MAP[i] for i in range(C.NUM_CHANNELS)]
    print(f"\n# BCE pos_weight (neg/pos ** {C.WEIGHT_POWER}):")
    for n, w in zip(names, pw):
        print(f"#   {n:6s}: {w:.4f}")
    print(f"POS_WEIGHT = ({', '.join(f'{w:.4f}' for w in pw)})")
