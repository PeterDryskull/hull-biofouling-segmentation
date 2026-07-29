"""Model factory. DeepLabV3+ with a resnet50 ImageNet encoder.

Multi-label head: `classes = NUM_CHANNELS` (ship, macro) with NO baked-in
activation -- raw logits out, sigmoid applied per channel in the loss/metrics.
The architecture is a commodity choice; the contribution is the two-head amodal
decoupling + coverage metric, not DeepLabV3+.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp

import config as C


def build_model() -> smp.DeepLabV3Plus:
    return smp.DeepLabV3Plus(
        encoder_name=C.ENCODER_NAME,
        encoder_weights=C.ENCODER_WEIGHTS,
        encoder_output_stride=C.ENCODER_OUTPUT_STRIDE,
        decoder_atrous_rates=C.DECODER_ATROUS_RATES,
        in_channels=C.IN_CHANNELS,
        classes=C.NUM_CHANNELS,
        activation=C.ACTIVATION,      # None -> raw logits
    )
