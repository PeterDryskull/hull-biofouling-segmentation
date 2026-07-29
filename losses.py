"""Per-channel BCE + Dice for the multi-label (ship, macro) head, ignore-aware.

Both terms honour the per-channel valid mask (0 where that channel's pixel was
IGNORE_VALUE -- the macro-edge band, or an augmentation border). Macro pixels are
rare, so Dice fights the imbalance and `pos_weight` up-weights positive macro in
the BCE term. Swap BCE for focal via use_focal=True (identical structure) if
macro still lags after tuning pos_weight.

    logits, target, valid : all [B, NUM_CHANNELS, H, W]  (target/valid float)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

_EPS = 1.0


def _masked_bce(logits, target, valid, pos_weight, focal_gamma=None):
    """Per-pixel BCE (or focal) averaged over valid pixels only."""
    pw = None if pos_weight is None else pos_weight.view(1, -1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pw, reduction="none"
    )
    if focal_gamma is not None:                       # down-weight easy pixels
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        bce = bce * (1 - p_t).pow(focal_gamma)
    return (bce * valid).sum() / valid.sum().clamp(min=1.0)


def _masked_region(logits, target, valid, alpha, beta, gamma, per_image: bool):
    """Soft Tversky per channel over valid pixels; alpha=beta=0.5, gamma=1 == Dice.

        TI   = TP / (TP + alpha*FP + beta*FN)
        loss = (1 - TI) ** gamma

    `alpha`/`beta`/`gamma` are per-channel tensors, so the macro channel can be
    made asymmetric (beta > alpha punishes misses) while ship stays on Dice.

    per_image=True sums over spatial dims only and averages over the batch, so
    every frame contributes equally. Per-batch (False) lets a few large-macro
    frames dominate the gradient and drowns out the scarce positives.

    Masking: probs and target are zeroed on invalid pixels, so those pixels
    contribute 0 to TP, FP and FN alike and drop out of the index entirely.
    """
    p = torch.sigmoid(logits) * valid
    g = target * valid
    dims = (2, 3) if per_image else (0, 2, 3)
    tp = (p * g).sum(dims)
    fp = (p * (1.0 - g)).sum(dims)
    fn = ((1.0 - p) * g).sum(dims)

    shape = (1, -1) if per_image else (-1,)            # broadcast over the batch dim
    a, b = alpha.view(*shape), beta.view(*shape)
    ti = (tp + _EPS) / (tp + a * fp + b * fn + _EPS)
    return ((1.0 - ti) ** gamma.view(*shape)).mean()


class MultilabelLoss(nn.Module):
    """BCE + region term. Region asymmetry (Tversky) applies to MACRO only.

    Off state (`use_tversky=False`) is alpha=beta=0.5, gamma=1.0 on both channels,
    which is exactly Dice -- so the default reproduces the previous loss apart
    from the per-image reduction (see C.DICE_PER_IMAGE).
    """

    def __init__(self, pos_weight=None, use_focal: bool = False, focal_gamma: float = 2.0,
                 use_tversky: bool | None = None, per_image: bool | None = None):
        super().__init__()
        self.use_focal = use_focal
        self.focal_gamma = focal_gamma
        self.per_image = C.DICE_PER_IMAGE if per_image is None else per_image
        use_tversky = C.USE_TVERSKY if use_tversky is None else use_tversky

        # Symmetric (== Dice) on every channel, then override MACRO if asked.
        alpha = torch.full((C.NUM_CHANNELS,), 0.5)
        beta = torch.full((C.NUM_CHANNELS,), 0.5)
        gamma = torch.ones(C.NUM_CHANNELS)
        if use_tversky:
            alpha[C.MACRO_CH] = C.TVERSKY_ALPHA
            beta[C.MACRO_CH] = C.TVERSKY_BETA
            gamma[C.MACRO_CH] = C.TVERSKY_GAMMA
        self.register_buffer("alpha", alpha)
        self.register_buffer("beta", beta)
        self.register_buffer("gamma", gamma)

        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        gamma = self.focal_gamma if self.use_focal else None
        bce = _masked_bce(logits, target, valid, self.pos_weight, focal_gamma=gamma)
        region = _masked_region(logits, target, valid, self.alpha, self.beta,
                                self.gamma, self.per_image)
        return bce + C.LAMBDA_REGION * region
