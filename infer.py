"""Inference + coverage report for the 2-channel (ship, macro) segmenter.

Runs a trained checkpoint on a single image or a folder, thresholds each channel
independently, and reports BOTH coverage metrics side by side:

    amodal (ours): |macro AND ship| / |ship|     -- fouling on the hull
    naive  (old):  |macro| / |macro OR ship|      -- inflated by over-water macro

Preprocessing params, normalisation stats and thresholds are restored FROM THE
CHECKPOINT so inference exactly reproduces training. Writes an overlay panel per
image (input | ship+macro prediction) and prints a coverage table.

    python infer.py --ckpt best.pt --input path/to/img_or_folder [--out data/infer]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import config as C
from augment import val_tf
from checkpoint import DEVICE, load_checkpoint
from metrics import coverage_amodal, coverage_naive, probs_to_masks
from preprocess import preprocess_image, to_display_bgr
from viz import caption, overlay_pair

_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@torch.no_grad()
def infer_image(model, img_path: Path):
    """-> (display_panel_bgr, dict of coverage numbers)."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    proc = preprocess_image(rgb)
    t = val_tf()(image=proc)["image"].unsqueeze(0).to(DEVICE).float()
    with torch.amp.autocast(DEVICE):
        logits = model(t).float()
    ship, macro = probs_to_masks(logits)              # [1,H,W] bool each
    ship0, macro0 = ship[0], macro[0]

    disp = cv2.resize(to_display_bgr(proc), (ship0.shape[1], ship0.shape[0]))
    pred = overlay_pair(disp, ship0.cpu().numpy(), macro0.cpu().numpy())
    amodal = coverage_amodal(ship0, macro0)
    naive = coverage_naive(ship0, macro0)
    panel = np.hstack([caption(disp.copy(), img_path.name),
                       caption(pred, f"amodal={amodal:.1f}%  naive={naive:.1f}%")])
    return panel, {"image": img_path.name, "amodal": amodal, "naive": naive}


def main(ckpt: str, inp: str, out: str) -> None:
    model, _ = load_checkpoint(ckpt)
    src = Path(inp)
    images = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in _EXTS)
    if not images:
        print(f"no images found at {src}"); return
    out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'image':<44} {'amodal%':>9} {'naive%':>9}")
    print("-" * 64)
    reports = []
    for p in images:
        panel, rep = infer_image(model, p)
        cv2.imwrite(str(out_dir / f"{p.stem}__pred.png"), panel)
        reports.append(rep)
        print(f"{rep['image']:<44} {rep['amodal']:>9.1f} {rep['naive']:>9.1f}")

    if len(reports) > 1:
        am = np.mean([r["amodal"] for r in reports]); nv = np.mean([r["naive"] for r in reports])
        print("-" * 64)
        print(f"{'MEAN':<44} {am:>9.1f} {nv:>9.1f}")
    print(f"\noverlays -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default=str(C.DATA_DIR / "infer"))
    args = ap.parse_args()
    main(args.ckpt, args.input, args.out)
