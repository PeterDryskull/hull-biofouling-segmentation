"""HullDataset: read RGB -> correct_illumination -> albumentations -> tensors.

Multi-label targets: two independent binary channels (ship, macro). Each frame
has two mask PNGs (values {0,1,255}); they are stacked to HxWx2, carried through
the geometric augmentations together, then split into:

    target : [2,H,W] float k-hot   (1.0 where channel==1, else 0.0)
    valid  : [2,H,W] float mask    (0.0 where channel==255 ignore, else 1.0)

Illumination correction runs on the FULL frame before any crop (the crop happens
inside `transform`). Set preprocess=False for the raw-RGB ablation.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C
from preprocess import preprocess_image


def load_manifest(path=C.MANIFEST) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _macro_window(macro: np.ndarray, rng: np.random.Generator):
    """Slice bounds for a square window centred on a random macro pixel.

    Macro is ~0.36% of ship pixels, so a RandomResizedCrop over the full frame
    lands on empty hull most of the time even when the frame HAS macro. Pre-
    selecting a window around a real macro pixel is what makes positive
    oversampling actually deliver macro to the batch.

    Returns None when the frame has no macro. The window side is jittered so the
    downstream RandomResizedCrop still sees scale variety.
    """
    ys, xs = np.nonzero(macro == 1)
    if len(ys) == 0:
        return None
    h, w = macro.shape
    i = rng.integers(len(ys))
    side = int(min(h, w) * rng.uniform(0.5, 1.0))
    half = max(side // 2, 16)
    cy = int(np.clip(ys[i], half, max(h - half, half)))
    cx = int(np.clip(xs[i], half, max(w - half, half)))
    return (max(0, cy - half), min(h, cy + half),
            max(0, cx - half), min(w, cx + half))


class HullDataset(Dataset):
    def __init__(self, rows: list[dict], transform, preprocess: bool = C.PREPROCESS,
                 macro_focus_p: float = 0.0):
        self.rows = rows
        self.transform = transform
        self.preprocess = preprocess
        # Probability of cropping to a macro-centred window first. Train only --
        # leave at 0.0 for val/test, which must stay deterministic.
        self.macro_focus_p = macro_focus_p
        self._rng = None

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def rng(self) -> np.random.Generator:
        """Per-worker RNG, created lazily inside the worker process.

        DataLoader workers are forked AFTER __init__, so a generator built there
        is copied into every worker with identical state -- all six workers would
        then draw the same macro-focus windows in lockstep, silently collapsing
        the crop diversity this feature exists to provide. Seeding from
        torch.initial_seed() (which the DataLoader sets per worker, per epoch)
        gives independent streams that are still reproducible from C.SEED.
        """
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._rng

    def __getitem__(self, i: int):
        r = self.rows[i]
        bgr = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Correct the FULL frame before any crop (done inside transform).
        image = preprocess_image(rgb, preprocess=self.preprocess)

        # Two independent binary channels stacked as HxWx2 ({0,1,255}).
        ship = cv2.imread(r["ship_mask_path"], cv2.IMREAD_GRAYSCALE)
        macro = cv2.imread(r["macro_mask_path"], cv2.IMREAD_GRAYSCALE)
        mask = np.stack([ship, macro], axis=-1)

        # Optional macro-centred window. Applied AFTER illumination correction,
        # so the flat-field estimate is still made on the full frame.
        if self.macro_focus_p and self.rng.random() < self.macro_focus_p:
            win = _macro_window(macro, self.rng)
            if win is not None:
                y0, y1, x0, x1 = win
                image = image[y0:y1, x0:x1]
                mask = mask[y0:y1, x0:x1]

        out = self.transform(image=image, mask=mask)
        image_t = out["image"].float()           # [3,H,W]
        mask_t = out["mask"]                      # [2,H,W] uint8, values {0,1,255}

        target = (mask_t == 1).float()            # [2,H,W] k-hot
        valid = (mask_t != C.IGNORE_VALUE).float()  # [2,H,W], 0 where ignore
        return image_t, target, valid
