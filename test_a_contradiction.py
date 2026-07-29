"""Test A -- superpixel k-NN contradiction rate (the headline diagnostic).

Question: what fraction of macrofouling regions have near-identical-looking
counterparts elsewhere that were labelled background (and vice versa)? That rate is
an appearance-space proxy for the task's irreducible label noise -- a floor on
achievable macro IoU that no architecture can beat.

Pipeline (per the spec):
  1. SLIC over-segment each frame into ~300 superpixels.
  2. Keep only superpixels >=50% inside the ship mask.
  3. Label by macro coverage: >=0.8 -> macro(1), <=0.2 -> background(0), else DISCARD
     (mixed = the boundary-vagueness problem, not the contradiction problem).
  4. Embed each surviving superpixel with a STOCK ImageNet ResNet-50 (layer2+layer3,
     mask-average-pooled) -- an instrument that never saw our labels.
  5. Cosine k-NN, neighbours from OTHER images; report the fraction whose label
     differs, at k=1,5,10, by class. Then repeat with WITHIN-image neighbours only
     (lighting/turbidity/day controlled by construction -- the stronger result).
  6. Render the top disagreeing cross-image pairs -- the figure that carries it.

Load-and-embed only; trains nothing; uses cached ImageNet weights (no download).

    python test_a_contradiction.py            # all frames
    python test_a_contradiction.py --limit 60 # quick smoke test
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from skimage.segmentation import slic
from sklearn.neighbors import NearestNeighbors

import config as C
from dataset import load_manifest
from splits import set_seed
from viz import caption

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = C.DATA_DIR / "diagnostics"
PAIRS = OUT / "test_a_pairs"
SIZE = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_encoder():
    enc = smp.encoders.get_encoder("resnet50", in_channels=3, depth=5, weights="imagenet")
    return enc.eval().to(DEVICE)


@torch.no_grad()
def features(enc, rgb):
    """-> (f8 [512,64,64], f16 [1024,32,32]) numpy, ImageNet-normalised input."""
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEVICE)
    with torch.amp.autocast("cuda"):
        feats = enc(x)
    return feats[3][0].float().cpu().numpy(), feats[4][0].float().cpu().numpy()


def pool(feat, seg_ds, sp_id, centroid_ds):
    m = seg_ds == sp_id
    if m.any():
        return feat[:, m].mean(1)
    r, c = centroid_ds
    return feat[:, min(r, feat.shape[1] - 1), min(c, feat.shape[2] - 1)]


def build(rows, enc):
    vecs, labels, img_idx, bboxes = [], [], [], []
    for k, r in enumerate(rows):
        bgr = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE))
        ship = cv2.resize(cv2.imread(r["ship_mask_path"], 0), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0
        macro = cv2.resize(cv2.imread(r["macro_mask_path"], 0), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) == 1

        seg = slic(rgb, n_segments=300, compactness=10, start_label=0)
        f8, f16 = features(enc, rgb)
        seg8 = seg[4:SIZE:8, 4:SIZE:8]        # 64x64, cell centres
        seg16 = seg[8:SIZE:16, 8:SIZE:16]     # 32x32, cell centres

        for sp in np.unique(seg):
            m = seg == sp
            if ship[m].mean() < 0.5:
                continue
            frac = macro[m].mean()
            if frac >= 0.8:
                lab = 1
            elif frac <= 0.2:
                lab = 0
            else:
                continue
            ys, xs = np.nonzero(m)
            cen = (int(ys.mean()), int(xs.mean()))
            v = np.concatenate([pool(f8, seg8, sp, (cen[0] // 8, cen[1] // 8)),
                                pool(f16, seg16, sp, (cen[0] // 16, cen[1] // 16))])
            vecs.append(v)
            labels.append(lab)
            img_idx.append(k)
            bboxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
        if (k + 1) % 100 == 0:
            print(f"  embedded {k+1}/{len(rows)} frames, {len(vecs)} superpixels", flush=True)

    vecs = np.asarray(vecs, np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    return vecs, np.asarray(labels), np.asarray(img_idx), bboxes


def cross_image_knn(vecs, labels, img_idx, ks=(1, 5, 10), buffer=80):
    nn = NearestNeighbors(n_neighbors=min(buffer, len(vecs)), metric="cosine").fit(vecs)
    _, idx = nn.kneighbors(vecs)
    dis = {k: {0: [], 1: []} for k in ks}
    best_opp = []                                    # (sim, i, j) top opposite-label pairs
    for i, row in enumerate(idx):
        nb = [j for j in row[1:] if img_idx[j] != img_idx[i]]
        for k in ks:
            kk = nb[:k]
            if kk:
                dis[k][labels[i]].append(np.mean([labels[j] != labels[i] for j in kk]))
        opp = [j for j in nb if labels[j] != labels[i]]
        if opp:
            j = opp[0]
            best_opp.append((float(vecs[i] @ vecs[j]), i, j))
    return dis, best_opp


def within_image_knn(vecs, labels, img_idx):
    dis = {0: [], 1: []}
    for im in np.unique(img_idx):
        sel = np.where(img_idx == im)[0]
        if len(sel) < 2:
            continue
        sub = vecs[sel]
        sim = sub @ sub.T
        np.fill_diagonal(sim, -1)
        for a in range(len(sel)):
            b = int(sim[a].argmax())
            dis[labels[sel[a]]].append(int(labels[sel[b]] != labels[sel[a]]))
    return dis


def summarise(dis, title):
    print(f"\n{title}")
    for k in sorted(dis):
        macro, bg = dis[k][1], dis[k][0]
        allv = macro + bg
        print(f"  k={k:<2d}  overall {np.mean(allv):.3f}   "
              f"macro->bg {np.mean(macro) if macro else float('nan'):.3f}   "
              f"bg->macro {np.mean(bg) if bg else float('nan'):.3f}   "
              f"(n_macro={len(macro)}, n_bg={len(bg)})")


def render_pairs(rows, best_opp, vecs, labels, img_idx, bboxes, top=40):
    PAIRS.mkdir(parents=True, exist_ok=True)
    best_opp.sort(reverse=True)                      # highest cosine similarity first
    seen, chosen = set(), []
    for sim, i, j in best_opp:
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        chosen.append((sim, i, j))
        if len(chosen) >= top:
            break

    def crop(k):
        r = rows[img_idx[k]]
        bgr = cv2.resize(cv2.imread(r["image_path"], cv2.IMREAD_COLOR), (SIZE, SIZE))
        y0, y1, x0, x1 = bboxes[k]
        p = 15
        c = bgr[max(0, y0 - p):min(SIZE, y1 + p), max(0, x0 - p):min(SIZE, x1 + p)]
        return cv2.resize(c, (220, 220))

    tiles = []
    for sim, i, j in chosen:
        a = caption(crop(i), f"{'macro' if labels[i] else 'bg'}")
        b = caption(crop(j), f"{'macro' if labels[j] else 'bg'}  sim={sim:.2f}")
        gap = np.full((220, 6, 3), 255, np.uint8)
        tiles.append(np.hstack([a, gap, b]))
    # contact sheet, 4 pairs per row
    per_row = 4
    rows_img = []
    for i in range(0, len(tiles), per_row):
        chunk = tiles[i:i + per_row]
        while len(chunk) < per_row:
            chunk.append(np.full_like(tiles[0], 30))
        rows_img.append(np.hstack([np.hstack([t, np.full((220, 10, 3), 30, np.uint8)]) for t in chunk]))
    if rows_img:
        w = max(r.shape[1] for r in rows_img)
        rows_img = [np.hstack([r, np.full((220, w - r.shape[1], 3), 30, np.uint8)]) for r in rows_img]
        sheet = np.vstack([np.vstack([r, np.full((12, w, 3), 30, np.uint8)]) for r in rows_img])
        cv2.imwrite(str(PAIRS / "contact_sheet.png"), sheet)
        print(f"\nwrote {PAIRS/'contact_sheet.png'}  ({len(chosen)} opposite-label pairs, most similar first)")

    # Larger curated montage of the top pairs -- legible enough to judge texture.
    big = min(9, len(chosen))

    def bigcrop(k):
        r = rows[img_idx[k]]
        bgr = cv2.resize(cv2.imread(r["image_path"], cv2.IMREAD_COLOR), (SIZE, SIZE))
        y0, y1, x0, x1 = bboxes[k]
        p = 20
        c = bgr[max(0, y0 - p):min(SIZE, y1 + p), max(0, x0 - p):min(SIZE, x1 + p)]
        return cv2.resize(c, (300, 300))

    btiles = []
    for sim, i, j in chosen[:big]:
        a = caption(bigcrop(i), f"{'MACRO' if labels[i] else 'BG'}")
        b = caption(bigcrop(j), f"{'MACRO' if labels[j] else 'BG'}  sim={sim:.2f}")
        btiles.append(np.hstack([a, np.full((300, 8, 3), 255, np.uint8), b]))
    per = 3
    brows = []
    for i in range(0, len(btiles), per):
        ch = btiles[i:i + per]
        while len(ch) < per:
            ch.append(np.full_like(btiles[0], 30))
        brows.append(np.hstack([np.hstack([t, np.full((300, 16, 3), 30, np.uint8)]) for t in ch]))
    if brows:
        w = max(r.shape[1] for r in brows)
        brows = [np.hstack([r, np.full((300, w - r.shape[1], 3), 30, np.uint8)]) for r in brows]
        cv2.imwrite(str(PAIRS / "contact_sheet_large.png"),
                    np.vstack([np.vstack([r, np.full((16, w, 3), 30, np.uint8)]) for r in brows]))
        print(f"wrote {PAIRS/'contact_sheet_large.png'}  (top {big} pairs, large)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only the first N frames (smoke test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed()
    rows = load_manifest()
    if args.limit:
        rows = rows[:args.limit]
    print(f"Test A: {len(rows)} frames, stock ImageNet ResNet-50 (layer2+layer3)\n")

    enc = load_encoder()
    vecs, labels, img_idx, bboxes = build(rows, enc)
    print(f"\n{len(vecs)} hull superpixels kept  "
          f"(macro {int((labels==1).sum())}, background {int((labels==0).sum())})")

    cross, best_opp = cross_image_knn(vecs, labels, img_idx)
    summarise(cross, "=== cross-image k-NN label disagreement (neighbours from OTHER frames) ===")
    within = within_image_knn(vecs, labels, img_idx)
    summarise({1: within}, "=== within-image 1-NN disagreement (lighting/day controlled) ===")

    one = cross[1][1] + cross[1][0]
    print(f"\nHEADLINE 1-NN contradiction rate (cross-image, overall): {np.mean(one):.1%}")
    print("  <5% separable | 5-20% meaningful noise floor | >20% classes overlap in appearance")
    render_pairs(rows, best_opp, vecs, labels, img_idx, bboxes)


if __name__ == "__main__":
    main()
