"""Albumentations transform factories (2-channel mask aware).

Geometric ops route to the image AND both mask channels; photometric to the image
only (albumentations handles this when you pass image= and mask=). The mask is an
HxWx2 stack (ship, macro); rotated/affine borders fill with IGNORE_VALUE so those
pixels are excluded from BOTH channels' loss (we don't know what's outside frame).

ToTensorV2(transpose_mask=True) yields a [2,H,W] mask tensor to match the image's
[3,H,W]. Val/test: Resize + Normalize only -- no random augmentation.
"""
from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

import config as C


def train_tf(crop: int | None = None) -> A.Compose:
    crop = C.CROP_SIZE if crop is None else crop      # resolve at call time
    return A.Compose(
        [
            # --- geometric (image + both mask channels) ---
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(0.0, 0.05),
                rotate=(-15, 15),
                fill=0,
                fill_mask=C.IGNORE_VALUE,
                p=0.5,
            ),
            A.RandomResizedCrop(size=(crop, crop), scale=(0.5, 1.0), ratio=(0.75, 1.33)),
            # --- photometric (image only) ---
            A.RandomBrightnessContrast(p=0.5),
            A.RandomGamma(p=0.3),
            A.RandomShadow(p=0.2),
            A.OneOf(
                [A.GaussNoise(), A.MotionBlur(), A.GaussianBlur()],
                p=0.3,
            ),
            # --- to tensor ---
            A.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD),
            ToTensorV2(transpose_mask=True),
        ]
    )


def val_tf(size: int | None = None) -> A.Compose:
    size = C.CROP_SIZE if size is None else size      # resolve at call time
    return A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD),
            ToTensorV2(transpose_mask=True),
        ]
    )
