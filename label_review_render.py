"""Review GT macro regions the model is most confident are NOT macro. Read-only.

A labelling-review tool, not an evaluation. It answers the question the erosion probe
could not: are whole regions painted as `macro` actually slime / bare hull / shadow?

Method: score every connected component of GT macro by the model's MEAN predicted
macro probability over that component, then render the lowest-scoring ones enlarged,
each shown twice -- raw crop, and the same crop with the GT outline drawn -- so the
texture can be judged without the label covering it.

Each such region is one of two things, and only you can say which:
  * real fouling the model misses  -> a DATA problem (label more of it)
  * something that is not fouling  -> a LABEL problem (fix it in Label Studio)

    python label_review_render.py                 # 24 most-suspicious regions
    python label_review_render.py --n 40
    python label_review_render.py --confident     # control sheet: the most confident
                                                  # macro, to calibrate your eye

Note on splits: every macro-bearing frame is included, tagged train/test. A TRAIN
frame scoring low is the stronger signal -- the model saw that label during training
and still refuses to fit it.

Probabilities come from the model at 512 (what it actually sees) and are resized back
to native resolution for display; crops are from the untouched RGB source. Nothing is
written to config.py and no retraining happens.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

import config as C
from augment import val_tf
from checkpoint import DEVICE, load_checkpoint, summarise
from dataset import HullDataset, load_manifest
from splits import eval_rows, set_seed

CROP = 300          # px per crop panel in the output grid
COLS = 3            # tiles per row (each tile = raw + outlined)
PAD_FRAC = 0.45     # context padding around each region's bounding box
BAR = 26            # caption bar height


@torch.no_grad()
def region_scores(model, rows, min_area: int):
    """Every GT macro component, scored by the model's mean probability over it."""
    out = []
    tf = val_tf()
    for r in rows:
        img_t, _, _ = HullDataset([r], tf, preprocess=True)[0]
        with torch.amp.autocast("cuda"):
            logits = model(img_t.unsqueeze(0).to(DEVICE)).float()
        p512 = torch.sigmoid(logits)[0, C.MACRO_CH].cpu().numpy()

        macro = cv2.imread(r["macro_mask_path"], cv2.IMREAD_GRAYSCALE) == 1
        h, w = macro.shape
        prob = cv2.resize(p512, (w, h), interpolation=cv2.INTER_LINEAR)

        n, lab, stats, _ = cv2.connectedComponentsWithStats(macro.astype(np.uint8))
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            sel = lab == i
            out.append({
                "row": r, "mask": sel, "area": area,
                "mean_p": float(prob[sel].mean()),
                "max_p": float(prob[sel].max()),
                "bbox": (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                         int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])),
            })
    return out


def crop_pair(reg):
    """(raw crop, outlined crop) around a region, padded for context and squared."""
    bgr = cv2.imread(reg["row"]["image_path"], cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    x, y, bw, bh = reg["bbox"]
    pad = int(PAD_FRAC * max(bw, bh)) + 12
    cx, cy = x + bw // 2, y + bh // 2
    half = max(bw, bh) // 2 + pad                       # square window, keeps aspect
    x0, x1 = max(0, cx - half), min(w, cx + half)
    y0, y1 = max(0, cy - half), min(h, cy + half)

    raw = bgr[y0:y1, x0:x1].copy()
    outlined = raw.copy()
    sub = reg["mask"][y0:y1, x0:x1].astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outlined, cnts, -1, C.VIZ_COLORS["macro"], 2)

    fit = lambda im: cv2.resize(im, (CROP, CROP), interpolation=cv2.INTER_CUBIC)
    return fit(raw), fit(outlined)


def make_tile(reg, split: str, rank: int):
    raw, outlined = crop_pair(reg)
    body = np.hstack([raw, outlined])
    bar = np.zeros((BAR, body.shape[1], 3), dtype=np.uint8)
    stem = reg["row"]["image_path"].replace("\\", "/").rsplit("/", 1)[-1]
    stem = stem.split("-", 1)[-1].rsplit(".", 1)[0]     # drop the LS uuid prefix
    txt = (f"#{rank}  p_mean={reg['mean_p']:.4f}  p_max={reg['max_p']:.2f}  "
           f"{reg['area']}px  [{split}]  {stem}")
    cv2.putText(bar, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, body])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--n", type=int, default=24, help="regions to render")
    ap.add_argument("--min-area", type=int, default=50, help="skip specks below this")
    ap.add_argument("--confident", action="store_true",
                    help="show the MOST confident macro instead (control sheet)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fold", type=int, default=C.FOLD)
    args = ap.parse_args()

    set_seed()
    rows = load_manifest()
    held_ids = {r["image_path"] for r in eval_rows(rows, args.split, args.fold)}
    macro_rows = [r for r in rows if int(r["n_macro_px"]) > 0]

    model, ck = load_checkpoint(args.ckpt)
    print(summarise(ck, args.ckpt))
    print(f"scoring GT macro regions over {len(macro_rows)} macro-bearing frames ...")

    regs = region_scores(model, macro_rows, args.min_area)
    regs.sort(key=lambda d: d["mean_p"], reverse=args.confident)
    print(f"{len(regs)} regions >= {args.min_area}px")
    lo = sum(1 for d in regs if d["mean_p"] < 0.01)
    print(f"{lo} of them ({100*lo/max(len(regs),1):.0f}%) have mean prob < 0.01 "
          f"-- the confidently-rejected set\n")

    pick = regs[:args.n]
    tiles = [make_tile(d, args.split if d["row"]["image_path"] in held_ids else "train", i + 1)
             for i, d in enumerate(pick)]
    if not tiles:
        print("nothing to render"); return

    blank = np.zeros_like(tiles[0])
    while len(tiles) % COLS:
        tiles.append(blank)
    grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])

    name = "label_review_confident.png" if args.confident else "label_review_suspicious.png"
    out = args.out or str(C.DATA_DIR / name)
    cv2.imwrite(out, grid)
    print(f"wrote {out}   ({len(pick)} regions, left=raw / right=GT outline)")
    for i, d in enumerate(pick[:10], 1):
        stem = d["row"]["image_path"].replace("\\", "/").rsplit("/", 1)[-1]
        print(f"  #{i:<2} p={d['mean_p']:.4f}  {d['area']:>6}px  {stem}")


if __name__ == "__main__":
    main()
