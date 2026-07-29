"""Shared overlay rendering. Colours come from config.VIZ_COLORS -- change once.

Ship is painted first and macro on top, so on-hull macro (the [1,1] overlap that
the whole two-channel design exists to represent) stays visible rather than being
buried under the ship layer.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

import config as C
from augment import val_tf
from dataset import HullDataset
from metrics import coverage_amodal, probs_to_masks
from preprocess import to_display_bgr


def overlay(bgr: np.ndarray, mask: np.ndarray, colour) -> np.ndarray:
    """Blend `colour` at 50% into `bgr` wherever `mask` is set."""
    out = bgr.copy()
    out[mask] = (0.5 * np.array(colour) + 0.5 * out[mask]).astype(np.uint8)
    return out


def caption(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


def overlay_pair(bgr: np.ndarray, ship: np.ndarray, macro: np.ndarray) -> np.ndarray:
    """Ship then macro, so macro stays visible on the overlap."""
    return overlay(overlay(bgr, ship, C.VIZ_COLORS["ship"]), macro, C.VIZ_COLORS["macro"])


def denorm_to_bgr(img_t: torch.Tensor) -> np.ndarray:
    """Undo Normalize() and convert the model-space image back to viewable BGR."""
    mean, std = np.array(C.NORM_MEAN), np.array(C.NORM_STD)
    x = img_t.detach().cpu().permute(1, 2, 0).numpy() * std + mean
    return to_display_bgr(np.clip(x * 255, 0, 255).astype(np.uint8))


@torch.no_grad()
def render_panels(model, rows, path, max_rows: int = 8, device: str = "cuda") -> None:
    """input | GT (ship magenta, macro lime) | prediction + coverage, one row per frame.

    Macro-bearing frames are shown FIRST. Manifest order is arbitrary and macro is
    rare (~15% of frames), so taking the first N rows reliably yields a page of
    zero-macro hull -- which says nothing about the channel that matters. The tail
    is filled with zero-macro frames so abstention stays visible.
    """
    model.eval()
    tf = val_tf()
    ordered = ([r for r in rows if int(r["n_macro_px"]) > 0]
               + [r for r in rows if int(r["n_macro_px"]) == 0])

    panels = []
    for row in ordered[:max_rows]:
        img_t, target, _ = HullDataset([row], tf, preprocess=C.PREPROCESS)[0]
        logits = model(img_t.unsqueeze(0).to(device).float())
        pred_ship, pred_macro = probs_to_masks(logits.float())
        gt_ship = target[C.SHIP_CH] > 0.5
        gt_macro = target[C.MACRO_CH] > 0.5

        bgr = denorm_to_bgr(img_t)
        gt_panel = overlay_pair(bgr, gt_ship.numpy(), gt_macro.numpy())
        pred_panel = overlay_pair(bgr, pred_ship[0].cpu().numpy(), pred_macro[0].cpu().numpy())
        cov = coverage_amodal(pred_ship[0], pred_macro[0])
        panels.append(np.hstack([
            caption(bgr.copy(), "input"),
            caption(gt_panel, "GT ship/macro"),
            caption(pred_panel, f"pred  cov(amodal)={cov:.1f}%"),
        ]))

    cv2.imwrite(str(path), np.vstack(panels))
    print(f"wrote {path}")
