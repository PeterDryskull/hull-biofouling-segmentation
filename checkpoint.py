"""Load a checkpoint and reproduce its exact inference conditions.

A checkpoint carries the normalisation stats, the preprocessing parameters and
the per-channel thresholds it was trained with. Restoring ALL of them -- not just
the norm stats -- is what makes `best.pt` reproducible months later, and what
lets a checkpoint trained under one preprocessing config be evaluated correctly
while config.py sits on a different one.

  ! This used to be duplicated across infer.py and five diagnostics, and only
    infer.py restored the full set. The diagnostics restored norm stats alone, so
    a checkpoint trained with (say) FLATFIELD_MODE="divide" would have been
    scored using whatever config.py happened to say -- silently wrong inputs, and
    nothing in the output would have looked unusual. One implementation now.

Everything here mutates the `config` module in place, which is how the rest of
the pipeline reads its settings. That is a deliberate (if blunt) choice: it means
a restored checkpoint reconfigures the dataset, the transforms and the metrics
together, with no parameter threading.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

import config as C
from augment import val_tf
from dataset import HullDataset
from model import build_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def restore_config(ck: dict) -> None:
    """Copy a checkpoint's norm stats, preprocessing params and thresholds into config."""
    if ck.get("norm_mean"):
        C.NORM_MEAN, C.NORM_STD = tuple(ck["norm_mean"]), tuple(ck["norm_std"])

    pp = ck.get("preprocess", {})
    C.PREPROCESS = pp.get("apply", C.PREPROCESS)   # False for the raw-arm checkpoints
    C.GAUSS_KERNEL = pp.get("gauss_kernel", C.GAUSS_KERNEL)
    C.FLATFIELD_EPS = pp.get("flatfield_eps", C.FLATFIELD_EPS)
    C.FLATFIELD_MODE = pp.get("flatfield_mode", C.FLATFIELD_MODE)
    C.RESCALE_PERCENTILE = pp.get("rescale_percentile", C.RESCALE_PERCENTILE)
    C.USE_CLAHE = pp.get("use_clahe", C.USE_CLAHE)
    C.COLOUR_SPACE = pp.get("colour_space", C.COLOUR_SPACE)
    C.CHROMA_NORM = pp.get("chroma_norm", C.CHROMA_NORM)
    C.IGNORE_BAND_PX = pp.get("ignore_band_px", C.IGNORE_BAND_PX)

    th = ck.get("thresholds", {})
    C.SHIP_THRESHOLD = th.get("ship", C.SHIP_THRESHOLD)
    C.MACRO_THRESHOLD = th.get("macro", C.MACRO_THRESHOLD)

    arch = ck.get("arch", {})       # crop/output-stride/atrous (old ckpts: config defaults)
    C.CROP_SIZE = arch.get("crop_size", C.CROP_SIZE)
    C.ENCODER_OUTPUT_STRIDE = arch.get("output_stride", C.ENCODER_OUTPUT_STRIDE)
    if arch.get("atrous_rates"):
        C.DECODER_ATROUS_RATES = tuple(arch["atrous_rates"])


def load_checkpoint(path, device: str = DEVICE, restore: bool = True):
    """-> (model in eval mode, raw checkpoint dict).

    `restore=False` loads the weights without touching config -- only for the
    rare case where you deliberately want current-config preprocessing.
    """
    ck = torch.load(str(path), map_location=device, weights_only=False)
    if restore:
        restore_config(ck)
    model = build_model().to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck


def summarise(ck: dict, path=None) -> str:
    """One-line provenance banner for diagnostic output."""
    macro_iou = ck.get("macro_iou")
    iou = f"{macro_iou:.3f}" if isinstance(macro_iou, float) else "n/a"
    groups = ck.get("groups") or {}
    where = f"{path}  " if path else ""
    return (f"{where}epoch {ck.get('epoch')}  val macro_iou {iou}  "
            f"fold {ck.get('fold')}  val={groups.get('val')} test={groups.get('test')}\n"
            f"  thresholds {ck.get('thresholds')}  "
            f"ignore_band_px {ck.get('preprocess', {}).get('ignore_band_px')}")


@torch.no_grad()
def predict_split(model, rows, device: str = DEVICE, batch_size: int = 6,
                  num_workers: int = 4):
    """One forward pass over `rows`; cached probabilities, GT and valid masks.

    Returns a dict of [N,H,W] CPU tensors:
        prob_ship, prob_macro   sigmoid probabilities (NOT thresholded -- the
                                caller re-thresholds freely, which is the whole
                                point of caching them)
        gt_ship, gt_macro       bool ground truth
        valid_macro             bool; False on the macro ignore band

    Deterministic: val_tf() only, no augmentation, no shuffle.
    """
    loader = DataLoader(HullDataset(rows, val_tf(), preprocess=C.PREPROCESS),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    prob_ship, prob_macro, gt_ship, gt_macro, valid_macro = [], [], [], [], []
    for img, target, valid in loader:
        with torch.amp.autocast(device):
            logits = model(img.to(device)).float()
        prob = torch.sigmoid(logits).cpu()
        prob_ship.append(prob[:, C.SHIP_CH])
        prob_macro.append(prob[:, C.MACRO_CH])
        gt_ship.append(target[:, C.SHIP_CH] > 0.5)
        gt_macro.append(target[:, C.MACRO_CH] > 0.5)
        valid_macro.append(valid[:, C.MACRO_CH] > 0.5)

    cat = torch.cat
    valid = cat(valid_macro)
    return {
        "prob_ship": cat(prob_ship), "prob_macro": cat(prob_macro),
        "gt_ship": cat(gt_ship), "gt_macro": cat(gt_macro) & valid,
        "valid_macro": valid,
    }
