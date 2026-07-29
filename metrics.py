"""Per-channel IoU and the operational coverage metrics (multi-label).

No argmax/softmax -- threshold each channel independently. Print MACRO IoU
prominently; the mean hides macro stagnation. The headline application metric is
coverage error (predicted vs GT), and the KEY EXPERIMENT compares:

    naive (old):  |macro| / |macro OR ship|     -- inflated by over-water macro
    amodal (ours): |macro AND ship| / |ship|     -- fouling on the hull only
"""
from __future__ import annotations

import torch

import config as C

_EPS = 1e-6


def probs_to_masks(logits: torch.Tensor):
    """Sigmoid + per-channel threshold -> bool ship/macro masks (each [B,H,W])."""
    p = torch.sigmoid(logits)
    ship = p[:, C.SHIP_CH] > C.SHIP_THRESHOLD
    macro = p[:, C.MACRO_CH] > C.MACRO_THRESHOLD
    return ship, macro


class ChannelIoU:
    """Accumulate per-channel binary IoU over batches, honouring the valid mask."""

    def __init__(self, device):
        self.inter = torch.zeros(C.NUM_CHANNELS, dtype=torch.float64, device=device)
        self.union = torch.zeros(C.NUM_CHANNELS, dtype=torch.float64, device=device)

    def reset(self):
        self.inter.zero_(); self.union.zero_()

    @torch.no_grad()
    def update(self, logits, target, valid):
        p = torch.sigmoid(logits)
        thr = torch.tensor([C.SHIP_THRESHOLD, C.MACRO_THRESHOLD], device=logits.device)
        pred = (p > thr.view(1, -1, 1, 1)) & (valid > 0.5)
        tgt = (target > 0.5) & (valid > 0.5)
        dims = (0, 2, 3)
        self.inter += (pred & tgt).sum(dims).double()
        self.union += (pred | tgt).sum(dims).double()

    def compute(self) -> list[float]:
        iou = self.inter / self.union.clamp(min=1.0)
        return iou.tolist()


def _coverage(ship: torch.Tensor, macro: torch.Tensor, mode: str) -> float:
    """Coverage % from bool ship/macro masks (any shape). mode: 'amodal' | 'naive'."""
    on_hull = (macro & ship).sum().item()
    if mode == "amodal":
        denom = ship.sum().item()
        return 100.0 * on_hull / denom if denom else 0.0
    if mode == "naive":                               # old metric: macro / (macro OR ship)
        denom = (macro | ship).sum().item()
        num = macro.sum().item()
        return 100.0 * num / denom if denom else 0.0
    raise ValueError(mode)


def coverage_amodal(ship, macro) -> float:
    return _coverage(ship, macro, "amodal")


def coverage_naive(ship, macro) -> float:
    return _coverage(ship, macro, "naive")
