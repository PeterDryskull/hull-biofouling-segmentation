"""Central configuration for the hull-biofouling segmentation pipeline.

Single source of truth for the channel map, on-disk paths, preprocessing params,
normalisation stats and training hyperparameters. Import from here everywhere.

Design (2026-07 pivot): TWO INDEPENDENT binary output channels, not a mutually
exclusive class map. Per-channel sigmoid, BCE + per-channel Dice, no softmax/argmax.
  ch0 = ship-presence (amodal hull silhouette, painted THROUGH on-hull macro)
  ch1 = macrofouling  (appearance-based, wherever macro is visible)
Coverage = |macro & ship| / |ship|.  "Background" is not a class -- it is the
absence of both channels (ship=0, macro=0).
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Channel map  --  THE keystone config. Everything (model, loss, metrics) derives
# from this. These are INDEPENDENT binary layers, so a pixel can be [1,1]
# (on-hull macro), [1,0] (clean/slime hull), [0,1] (macro overhanging water) or
# [0,0] (open water / background). NUM_CHANNELS drives the model's `classes`.
# --------------------------------------------------------------------------- #
# channel index -> human-readable name.
CHANNEL_MAP: dict[int, str] = {
    0: "ship",    # amodal ship-presence: is there hull/ship BEHIND this pixel?
    1: "macro",   # macrofouling: is macro visibly present here?
}
NUM_CHANNELS: int = len(CHANNEL_MAP)        # -> classes= for the model
SHIP_CH: int = 0
MACRO_CH: int = 1

# Value written into an on-disk mask PNG to mark "exclude from this channel's
# loss". Only ever appears in the MACRO mask (the ignore band, see below).
IGNORE_VALUE: int = 255

# How Label Studio BrushLabels names map onto our channels. You paint `ship`
# (whole hull silhouette, through the macro) and `macro` (macro patches) as two
# overlapping brush layers in a single annotation. Anything unpainted -> [0,0].
LS_LABEL_TO_CHANNEL: dict[str, int] = {
    "ship": SHIP_CH,
    "macro": MACRO_CH,
}

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MASK_DIR: Path = DATA_DIR / "masks"            # generated binary mask PNGs
MANIFEST: Path = DATA_DIR / "manifest.csv"     # image_path, ship/macro mask paths, lof, group, counts

# Per-frame masks are stored as TWO binary PNGs (values {0,1,255}), one per
# channel, because independent overlapping layers can't share one index map.
MASK_SUFFIX: dict[int, str] = {
    SHIP_CH: "__ship.png",     # values {0,1}         (no ignore band on ship)
    MACRO_CH: "__macro.png",   # values {0,1,255}     (255 = macro-edge ignore band)
}


def mask_path(stem: str, channel: int) -> Path:
    """Absolute path to a frame's per-channel mask PNG."""
    return MASK_DIR / f"{stem}{MASK_SUFFIX[channel]}"


# Label Studio install (RGB images stay here -- single source of truth, no copy)
LS_BASE: Path = Path.home() / "AppData" / "Local" / "label-studio" / "label-studio"
LS_DB: Path = LS_BASE / "label_studio.sqlite3"
LS_MEDIA: Path = LS_BASE / "media"             # "/data/..." in tasks -> here
LS_PROJECT_ID: int = 1                         # "hull-biofouling"

# --------------------------------------------------------------------------- #
# Preprocessing (applied on the fly in the Dataset -- see preprocess.py)
# Retinex / homomorphic flat-field on the L channel only. Kernel must be ODD and
# much larger than fouling features; ~105 suits these ~640x480 frames. CLAHE off.
# --------------------------------------------------------------------------- #
GAUSS_KERNEL: int = 105
FLATFIELD_EPS: float = 1.0         # guard on the illumination estimate (div-by-0 / log(0))

# Flat-field mode:
#   "log"    (default): homomorphic -- Lc = log(L+eps) - log(illum+eps). Stays in
#            log space (no exp back); compresses the dynamic range so bright/dark
#            ratios don't explode -> a more symmetric, stable input to rescale.
#   "divide": multiplicative -- Lc = L / (illum + eps). The original form.
FLATFIELD_MODE: str = "log"

# L-channel rescale to 0-255 after flat-fielding:
#   None -> min/max (fragile: a single glint/dead pixel sets the range).
#   p (e.g. 1.0) -> clip at the p-th and (100-p)-th percentiles, then stretch.
#     Robust to outliers; keeps the per-image adaptive contrast stretch.
RESCALE_PERCENTILE: float | None = 1.0

USE_CLAHE: bool = False
CLAHE_CLIP: float = 2.0
CLAHE_TILE: int = 8
PREPROCESS: bool = True            # False -> raw arm: skip flat-field but still
                                   # encode in COLOUR_SPACE (raw-RGB needs
                                   # COLOUR_SPACE="RGB"). Train via train.py --raw.

# Model-input colour space AFTER illumination correction (ablation lever).
#   "LAB" (default): feed corrected L + A,B.  "HSV" / "RGB" also available.
# Correct ONCE in L, then convert the single corrected image into this space.
# Changing this CHANGES THE INPUT DISTRIBUTION -> re-run preprocess.py for stats.
COLOUR_SPACE: str = "LAB"

# Per-image grey-world chroma normalisation: recentre A,B on their own mean to
# strip the colour cast that drifts between frames. False = current behaviour.
# Also changes the distribution -> re-run preprocess.py for stats if enabled.
CHROMA_NORM: bool = False

# Ignore band: dilation width (px) of the IGNORE_VALUE boundary band around the
# MACRO boundary only. Scale to fouling size -- too wide on thin fouling starves
# supervision (log: keep 1-2 for thin/spiky tubeworms).
IGNORE_BAND_PX: int = 1

# --------------------------------------------------------------------------- #
# Normalisation  --  computed over the *corrected* training images, NOT ImageNet.
# Depends only on images + preprocessing (not labels), so the old LAB values
# still apply as a placeholder -- but RECOMPUTE over the new training split once
# it exists (and whenever COLOUR_SPACE / CHROMA_NORM change).
# --------------------------------------------------------------------------- #
NORM_MEAN: tuple[float, float, float] | None = (0.34082, 0.49048, 0.50692)
NORM_STD: tuple[float, float, float] | None = (0.15583, 0.03676, 0.07669)

# --------------------------------------------------------------------------- #
# Loss weighting  --  per-channel BCE `pos_weight` (replaces the old multiclass
# CLASS_WEIGHTS). Macro pixels are rare -> up-weight positive macro pixels.
# WEIGHT_POWER softens it: 1.0 = full inverse-frequency (floods predictions),
# 0.5 = sqrt-inverse-frequency (the sane default from the log). Recompute on the
# training split via preprocess.py once real 2-channel masks exist.
# --------------------------------------------------------------------------- #
WEIGHT_POWER: float = 0.5
# Per-channel positive-class weight (ship, macro); None -> unweighted BCE.
# Filled in by preprocess.compute_pos_weight() over the training split.
POS_WEIGHT: tuple[float, float] | None = None

# Cap on the MACRO channel's pos_weight (None = uncapped, current behaviour).
# On this data compute_pos_weight returns ~17 for macro. BCE pos_weight and the
# Tversky `beta` below push in the SAME direction (both punish misses), so
# cranking both overshoots into false positives. If you turn TVERSKY on, cap this
# to ~3-5 and tune ONE lever at a time.
MACRO_POS_WEIGHT_MAX: float | None = None

# --------------------------------------------------------------------------- #
# Region loss (the Dice term, generalised to Tversky)
#
#   TI   = TP / (TP + alpha*FP + beta*FN)
#   loss = (1 - TI) ** gamma
#
# alpha == beta == 0.5 and gamma == 1.0 is EXACTLY Dice -- that is the OFF state.
# Raising beta above alpha punishes misses harder, which pushes predictions to
# extend past the confident core (the 2026-07 fringe finding). gamma > 1 (Focal
# Tversky) concentrates gradient on badly-segmented examples.
#
# Asymmetry is applied to the MACRO channel only; ship keeps plain Dice. Ship IoU
# is ~0.98 and is not the problem.
# --------------------------------------------------------------------------- #
# Reduce the region term per-IMAGE (sum over spatial dims only, then average over
# the batch) rather than per-BATCH. Per-batch lets a few large-macro frames
# dominate the gradient and drowns out scarce positives.
# NOTE: True is a bug fix, not an ablation -- it changes results vs the
# 2026-07-17 run. Set False to reproduce the old per-batch reduction.
DICE_PER_IMAGE: bool = True

USE_TVERSKY: bool = False          # False -> macro uses plain Dice (alpha=beta=0.5)
TVERSKY_ALPHA: float = 0.3         # FP penalty, macro channel
TVERSKY_BETA: float = 0.7          # FN penalty, macro channel (> alpha = punish misses)
TVERSKY_GAMMA: float = 1.0         # focal exponent; 1.0 = plain Tversky
LAMBDA_REGION: float = 1.0         # weight of the region term against BCE

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
ENCODER_NAME: str = "resnet50"
ENCODER_WEIGHTS: str | None = "imagenet"
IN_CHANNELS: int = 3
# Multi-label head: raw logits out (no baked-in activation); sigmoid per channel.
ACTIVATION: str | None = None
# Encoder output stride: 16 (default) keeps the semantic grid at input/16; 8 dilates
# one more stage -> input/8 (finer detail for small macro) at ~2-3x VRAM/time. When
# 8, double the ASPP rates to preserve receptive field (train.py does this).
ENCODER_OUTPUT_STRIDE: int = 16
DECODER_ATROUS_RATES: tuple[int, int, int] = (12, 24, 36)

# Per-channel sigmoid threshold at inference (tunable per channel later).
SHIP_THRESHOLD: float = 0.5
MACRO_THRESHOLD: float = 0.5

# --------------------------------------------------------------------------- #
# Visualisation  --  overlay colours (BGR, for cv2) shared by all visualisers
# (train panels, infer overlays, sanity checks). Chosen to NOT occur in the
# underwater scene: magenta reads against both blue ocean and brown hull; lime
# against reddish fouling. On-hull macro (ship & macro) blends to a distinct
# third tone. Change here once -> every visualiser updates.
# --------------------------------------------------------------------------- #
VIZ_COLORS: dict[str, tuple[int, int, int]] = {
    "ship": (255, 0, 255),      # magenta
    "macro": (0, 255, 0),       # lime green
    "ignore": (255, 255, 255),  # white
}

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
CROP_SIZE: int = 512
BATCH_SIZE: int = 6               # lower for high-res (1024) runs to fit VRAM
SEED: int = 42

# --------------------------------------------------------------------------- #
# Split  --  GROUPED by capture day (see export_masks.group_of), never random
# frame. Video bursts share a capture day, so grouping blocks the near-duplicate
# leak. Sorted group list; FOLD picks which group is TEST, and VAL is the next
# group round-robin, so val != test always. Run every FOLD in 0..n_groups-1 for
# leave-one-group-out CV with error bars.
# --------------------------------------------------------------------------- #
FOLD: int = 0

# Oversample macro-bearing frames in the TRAIN split (image-level imbalance:
# ~37 positives in 297 frames means most batches contain no macro at all).
# Rows are repeated POSITIVE_REPEAT times. False = current behaviour.
OVERSAMPLE_POSITIVES: bool = False
POSITIVE_REPEAT: int = 4

# Probability of centring the training crop window on a macro pixel when the
# frame has macro. Oversampling alone is weak here: macro is 0.36% of ship px, so
# RandomResizedCrop often lands on a macro-bearing frame and still cuts a window
# with no macro in it. 0.0 = off (current behaviour).
MACRO_FOCUS_P: float = 0.0

VAL_FRACTION: float = 0.2          # legacy: used only by the ungrouped fallback
