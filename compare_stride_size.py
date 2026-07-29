"""Is output_stride 8 better on SMALL macro objects and worse on large ones?

The 5-fold os8 run came out tied with os16 on pooled macro IoU (0.626 vs 0.633
LAB-raw, 0.632 vs 0.641 RGB-raw). A pooled mean can hide a trade, and micro-IoU
is area-weighted, so a real small-object gain would be invisible behind the few
large blobs that own most of the pixels. This scores the two strides by OBJECT
size instead.

Paired by construction: for each fold, both checkpoints are scored on the SAME
holdout-split test rows at the SAME 512 input, so stride is the only variable.

  ! The existing size-stratified tools (test_d, test_hires) bin by WHOLE-FRAME
    macro area -- a frame holding twenty 300-px objects lands in their "50k+"
    bin. That answers "hard frames vs easy frames", not "small objects vs large
    objects". This bins by connected component, and keeps the frame-level table
    alongside so the older numbers remain comparable.

  ! Recall is attributable to an object size; PRECISION IS NOT (a false positive
    has no GT object to be sized by). So the FP side is measured on the other
    axis -- predicted components touching no GT, binned by their own size, which
    is how a stride would pay for any small-object recall gain.

Load-and-score only; trains nothing, writes nothing to config.

    python compare_stride_size.py                    # LABr + RGBr, folds 0-4
    python compare_stride_size.py --arms RGBr
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint, predict_split
from dataset import load_manifest
from splits import lof_stratified_split, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ABLATION = C.DATA_DIR / "ablation"          # os16 baseline (2026-07-26 factorial)
ABLATION8 = C.DATA_DIR / "ablation_os8"     # os8 5-fold (2026-07-28)

# (lo, hi, label) -- 2k/10k/50k boundaries kept from the existing lineage, with
# the bottom bin split at 500 px because that is where the resolution argument lives.
OBJ_BINS = [(0, 500, "<0.5k"), (500, 2_000, "0.5-2k"), (2_000, 10_000, "2-10k"),
            (10_000, 50_000, "10-50k"), (50_000, 10**9, "50k+")]
FRAME_BINS = [(0, 2_000, "0-2k"), (2_000, 10_000, "2-10k"),
              (10_000, 50_000, "10-50k"), (50_000, 10**9, "50k+")]
DET = 0.5       # a GT object counts as "detected" at >=50% of its pixels recalled
TOUCH = 0.1     # ...and as "touched" at >=10%, a softer criterion reported beside it

# ! restore_config() mutates config in place and falls back to whatever config
#   CURRENTLY holds for any key a checkpoint does not carry. The 2026-07-26
#   ablation checkpoints predate the `arch` key (arch=None), so after an os8
#   checkpoint has been loaded they would inherit output_stride=8 and atrous
#   (24,48,72). Dilation is not a weight SHAPE, so load_state_dict succeeds
#   silently and os16 weights get run through an os8 schedule -- measured at
#   -0.077 pooled macro IoU, with nothing odd in the output. Snapshot the
#   pristine config and reset before every load so no checkpoint can inherit
#   the previous one's architecture.
_RESTORED_KEYS = ("NORM_MEAN", "NORM_STD", "PREPROCESS", "GAUSS_KERNEL",
                  "FLATFIELD_EPS", "FLATFIELD_MODE", "RESCALE_PERCENTILE",
                  "USE_CLAHE", "COLOUR_SPACE", "CHROMA_NORM", "IGNORE_BAND_PX",
                  "SHIP_THRESHOLD", "MACRO_THRESHOLD", "CROP_SIZE",
                  "ENCODER_OUTPUT_STRIDE", "DECODER_ATROUS_RATES")
_PRISTINE = {k: getattr(C, k) for k in _RESTORED_KEYS}


def reset_config() -> None:
    for k, v in _PRISTINE.items():
        setattr(C, k, v)


def bin_of(area: int, bins) -> str:
    for lo, hi, lab in bins:
        if lo <= area < hi:
            return lab
    return bins[-1][2]


def score_fold(ckpt_path, rows):
    """-> (pred[N,H,W] bool, gt bool, valid bool) for one checkpoint on one split."""
    reset_config()                                   # no inheritance from the last load
    model, ck = load_checkpoint(ckpt_path, DEVICE)   # restores this arm's preprocessing
    assert C.ENCODER_OUTPUT_STRIDE == (8 if "os8" in str(ckpt_path) else 16), (
        f"{ckpt_path.name} built at output_stride {C.ENCODER_OUTPUT_STRIDE}")
    d = predict_split(model, rows, DEVICE)
    pred = (d["prob_macro"] > C.MACRO_THRESHOLD).numpy()
    gt, valid = d["gt_macro"].numpy(), d["valid_macro"].numpy()
    del model
    torch.cuda.empty_cache()
    return pred, gt, valid, ck


def accumulate(pred, gt, valid, obj, frame, glob, fp, key):
    """Fold one checkpoint's predictions into the per-object / per-frame tallies."""
    for p, g, v in zip(pred, gt, valid):
        p = p & v                                    # ignore band out of both sides
        glob[key][0] += int((p & g).sum())           # inter
        glob[key][1] += int((p | g).sum())           # union
        glob[key][2] += int(p.sum())                 # predicted area
        glob[key][3] += int(g.sum())                 # GT area

        # --- per GT object: pixel recall, binned by that object's own area ---
        n, lab = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            comp = lab == c
            a = int(comp.sum())
            hit = int((comp & p).sum())
            b = bin_of(a, OBJ_BINS)
            s = obj[key + (b,)]
            s[0] += hit; s[1] += a; s[2] += 1
            s[3] += hit >= DET * a
            s[4] += hit >= TOUCH * a

        # --- per frame: micro IoU, binned by TOTAL frame macro area (old lineage) ---
        ga = int(g.sum())
        if ga:
            s = frame[key + (bin_of(ga, FRAME_BINS),)]
            s[0] += int((p & g).sum()); s[1] += int((p | g).sum()); s[2] += 1

        # --- predicted components touching no GT: the FP cost, by their own size ---
        n, lab = cv2.connectedComponents(p.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            comp = lab == c
            b = bin_of(int(comp.sum()), OBJ_BINS)
            fp[key + (b,)][0] += 1
            if not (comp & g).any():
                fp[key + (b,)][1] += 1
                fp[key + (b,)][2] += int(comp.sum())


def paired_delta(per_fold: dict, strides, folds, bins, arms):
    """mean +- sd of the per-fold (os8 - os16) delta, pooled over arms x folds."""
    out = {}
    for b in bins:
        ds = []
        for arm in arms:
            for f in folds:
                a = per_fold.get((arm, f, strides[0], b))
                c = per_fold.get((arm, f, strides[1], b))
                if a and c and a[1] and c[1]:
                    ds.append(c[0] / c[1] - a[0] / a[1])
        out[b] = (np.mean(ds), np.std(ds, ddof=1) if len(ds) > 1 else float("nan"), len(ds))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["LABr", "RGBr"])
    ap.add_argument("--kfolds", type=int, default=5)
    args = ap.parse_args()
    set_seed()
    rows = load_manifest()
    folds = list(range(args.kfolds))
    strides = ["os16", "os8"]

    # key = (arm, fold, stride[, bin]) -> tallies
    obj = defaultdict(lambda: [0, 0, 0, 0, 0])    # hit, gt_area, n_obj, n_det, n_touch
    frame = defaultdict(lambda: [0, 0, 0])        # inter, union, n_frames
    glob = defaultdict(lambda: [0, 0, 0, 0])      # inter, union, pred_area, gt_area
    fp = defaultdict(lambda: [0, 0, 0])           # n_comp, n_fp_comp, fp_area

    for arm in args.arms:
        for f in folds:
            paths = {"os16": ABLATION / f"best_{arm}_f{f}.pt",
                     "os8": ABLATION8 / f"best_{arm}_os8_512_f{f}.pt"}
            if not all(p.exists() for p in paths.values()):
                print(f"  ! {arm} fold {f}: missing checkpoint, skipping")
                continue
            _, _, test = lof_stratified_split(rows, f, k=args.kfolds, holdout_split=True)
            for s in strides:
                pred, gt, valid, ck = score_fold(paths[s], test)
                accumulate(pred, gt, valid, obj, frame, glob, fp, (arm, f, s))
                print(f"  {arm} f{f} {s:>4s}: {len(test)} frames  "
                      f"ep{ck.get('epoch')}  thr {C.MACRO_THRESHOLD}", flush=True)

    arms = [a for a in args.arms
            if any((a, f, "os8") in glob for f in folds)]
    if not arms:
        print("nothing scored"); return

    def pooled(d, key_prefix, bins=None):
        """Sum tallies over arms x folds (optionally per bin)."""
        acc = defaultdict(lambda: [0] * 8)
        for arm in arms:
            for f in folds:
                for b in (bins or [None]):
                    k = (arm, f) + key_prefix + ((b,) if b else ())
                    if k in d:
                        for i, v in enumerate(d[k]):
                            acc[b][i] += v
        return acc

    print(f"\n=== output_stride 8 vs 16, by macro OBJECT size ===")
    print(f"    arms {arms} x folds {folds}, paired on identical holdout-split test rows\n")

    # sanity: pooled micro IoU should reproduce the summary.csv means
    print("  pooled micro macro IoU (cross-check vs summary.csv)")
    for s in strides:
        g = pooled(glob, (s,))[None]
        print(f"    {s:>4s}: IoU {g[0]/max(g[1],1):.3f}   "
              f"pred/GT area {g[2]/max(g[3],1):.2f}   "
              f"precision {g[0]/max(g[2],1):.3f}   recall {g[0]/max(g[3],1):.3f}")

    print("\n  PER-OBJECT pixel recall, by that object's own area")
    print("   object area |   n obj |  os16   os8      delta (paired, per fold)")
    per_fold = {(arm, f, s, b): (obj[(arm, f, s, b)][0], obj[(arm, f, s, b)][1])
                for arm in arms for f in folds for s in strides
                for _, _, b in OBJ_BINS if (arm, f, s, b) in obj}
    deltas = paired_delta(per_fold, strides, folds, [b for _, _, b in OBJ_BINS], arms)
    for _, _, b in OBJ_BINS:
        a16 = pooled(obj, ("os16",), [b])[b]
        a8 = pooled(obj, ("os8",), [b])[b]
        if not a16[2]:
            continue
        m, sd, n = deltas[b]
        print(f"   {b:>11s} | {a16[2]:>7d} | {a16[0]/max(a16[1],1):.3f} "
              f"{a8[0]/max(a8[1],1):.3f}   {m:+.3f} +- {sd:.3f} (n={n})")

    print("\n  PER-OBJECT detection rate (fraction of GT objects recovered)")
    print("   object area |   n obj |  >=50% recalled     |  >=10% recalled")
    print("               |         |  os16    os8    d   |  os16    os8    d")
    for _, _, b in OBJ_BINS:
        a16 = pooled(obj, ("os16",), [b])[b]
        a8 = pooled(obj, ("os8",), [b])[b]
        if not a16[2]:
            continue
        d50 = (a16[3] / a16[2], a8[3] / a8[2])
        d10 = (a16[4] / a16[2], a8[4] / a8[2])
        print(f"   {b:>11s} | {a16[2]:>7d} |  {d50[0]:.3f}  {d50[1]:.3f} "
              f"{d50[1]-d50[0]:+.3f} |  {d10[0]:.3f}  {d10[1]:.3f} {d10[1]-d10[0]:+.3f}")

    print("\n  PER-FRAME micro IoU, by TOTAL frame macro area (old lineage bins)")
    print("    frame area |  frames |  os16    os8      delta")
    for _, _, b in FRAME_BINS:
        a16 = pooled(frame, ("os16",), [b])[b]
        a8 = pooled(frame, ("os8",), [b])[b]
        if not a16[2]:
            continue
        v16, v8 = a16[0] / max(a16[1], 1), a8[0] / max(a8[1], 1)
        print(f"   {b:>11s} | {a16[2]//len(arms):>7d} |  {v16:.3f}  {v8:.3f}   {v8-v16:+.3f}")

    print("\n  FALSE-POSITIVE predicted components, by their own size")
    print("      pred size |  os16 comps (fp)   |  os8 comps (fp)    |  d fp area")
    for _, _, b in OBJ_BINS:
        a16 = pooled(fp, ("os16",), [b])[b]
        a8 = pooled(fp, ("os8",), [b])[b]
        if not (a16[0] or a8[0]):
            continue
        print(f"   {b:>12s} | {a16[0]:>6d} ({a16[1]:>5d}) | {a8[0]:>6d} ({a8[1]:>5d}) |"
              f" {a8[2]-a16[2]:>+9d} px")

    # --- the actual test: does the SIZE PROFILE differ, net of run quality? ---
    # Each run carries a global offset from val-selection noise that lands in every
    # bin at once, so a per-bin delta cannot separate "os8 is better at small" from
    # "this os8 run was better everywhere". Difference-in-differences within a fold
    # cancels the offset: (d recall on small objects) - (d recall on large objects).
    def rec(arm, f, s, bins):
        h = sum(obj[(arm, f, s, b)][0] for b in bins if (arm, f, s, b) in obj)
        a = sum(obj[(arm, f, s, b)][1] for b in bins if (arm, f, s, b) in obj)
        return h / a if a else None

    SMALL, LARGE = ["<0.5k", "0.5-2k"], ["10-50k", "50k+"]
    print("\n  SIZE-PROFILE CONTRAST  (d small<2k) - (d large>=10k), per fold")
    print("           |  d small   d large   contrast")
    contrasts = []
    for arm in arms:
        for f in folds:
            rs = [rec(arm, f, s, SMALL) for s in strides]
            rl = [rec(arm, f, s, LARGE) for s in strides]
            if None in rs or None in rl:
                continue
            ds, dl = rs[1] - rs[0], rl[1] - rl[0]
            contrasts.append((arm, f, ds, dl, ds - dl))
            print(f"   {arm} f{f} |  {ds:+.3f}    {dl:+.3f}    {ds-dl:+.3f}")
    if len(contrasts) > 1:
        c = np.array([x[4] for x in contrasts])
        se = c.std(ddof=1) / np.sqrt(len(c))
        print(f"\n   mean contrast {c.mean():+.3f} +- {c.std(ddof=1):.3f} "
              f"(n={len(c)}, SE {se:.3f}, t={c.mean()/se:+.2f}), "
              f"{int((c > 0).sum())}/{len(c)} positive")
        for arm in arms:      # arms share folds+data, so they are NOT independent
            ca = np.array([x[4] for x in contrasts if x[0] == arm])
            print(f"     {arm}: {ca.mean():+.3f} +- {ca.std(ddof=1):.3f} (n={len(ca)})")

    # per-fold recalls to CSV so re-analysis needs no second GPU pass
    p = C.DATA_DIR / "diagnostics" / "stride_object_recall.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        fh.write("arm,fold,stride,bin,hit_px,gt_px,n_obj,n_det50,n_touch10\n")
        for (arm, f, s, b), v in sorted(obj.items()):
            fh.write(f"{arm},{f},{s},{b}," + ",".join(str(int(x)) for x in v) + "\n")
    print(f"\n  wrote {p}")

    print("\n  (a real resolution effect = small-object recall up AND large-object "
          "recall flat/down;\n   if every bin moves together it is training noise, not stride)")


if __name__ == "__main__":
    main()
