"""Is macro under-prediction a MODEL failure or a fat-LABEL artefact? Read-only.

The 2026-07-17 log recorded macro under-prediction as a model finding: pred/GT area
0.45 at thr 0.5, reaching 0.98 only at thr 0.01. That reading assumes the GT is
correct. If the macro labels are systematically over-painted (annotator paints the
questionable rim as macro), part of that gap is the LABELS, not the model.

This probe tests that. It loads a checkpoint, runs the split once, then re-scores the
cached probabilities against progressively ERODED GT -- i.e. against tighter and
tighter labels -- and asks:

    does the model look correct once the labels are tightened?

The number to read is `IoU@thr*` -- IoU against the eroded GT, each row scored at its
own area-matching threshold so total predicted area is held equal to total GT area.
That isolates PLACEMENT from AMOUNT:

  IoU RISES as GT is eroded -> the rim was spurious. The model was declining to
      predict pixels that should not have been labelled: the labels are fat.
  IoU FALLS as GT is eroded -> erosion is deleting GT the model was getting RIGHT,
      while the pixels it misses stay missed: the labels are fine and the
      under-prediction is genuinely the model.

Do NOT read `thr*` itself as the signal. Eroding GT shrinks the target area, so the
area-matching threshold MUST rise for any model whatsoever -- that column moves for
arithmetic reasons and says nothing about label quality on its own.

    python label_erosion_probe.py [--ckpt best.pt]

Three tables:
  A  area matching + IoU vs erosion       -- the diagnostic
  B  coverage % vs erosion                -- the deliverable, and its label-noise floor
  C  what an INSIDE ignore band would do  -- the IoU-inflation warning

CAVEATS, both important:
  * IoU is NOT comparable across erosion levels -- each row is a different exam.
    Compare thr* across rows; do not read the IoU column as an improvement.
  * Erosion here is a MEASUREMENT of label-boundary sensitivity, not a proposal to
    erode the labels. It also erases whole thin objects (see the `erased` column),
    which is why any real inside band needs skeleton protection.

Nothing is written to config.py; no retraining; the checkpoint's own norm stats and
preprocess params are reused so inference is reproduced exactly.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint, predict_split, summarise
from dataset import load_manifest
from splits import eval_rows, set_seed

ERODE = [0, 1, 2, 3]
# Fine grid for locating the area-matching threshold; spans the useful range from
# the 2026-07-17 sweep (thr* was ~0.01 against raw GT).
GRID = np.concatenate([np.arange(0.005, 0.10, 0.005), np.arange(0.10, 0.95, 0.01)])


def erode_gt(g: torch.Tensor, r: int) -> torch.Tensor:
    """Erode each frame's binary macro GT by r px (ellipse kernel). r=0 -> unchanged.

    Applied to the RESIZED (512) GT the model actually sees, not the native-res mask,
    so the comparison is against what was scored during training.
    """
    if r <= 0:
        return g.clone()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = np.stack([cv2.erode(f.numpy().astype(np.uint8), k) for f in g])
    return torch.from_numpy(out).bool()


def count_objects(g: torch.Tensor) -> int:
    """Total connected macro components across all frames."""
    return sum(cv2.connectedComponents(f.numpy().astype(np.uint8))[0] - 1 for f in g)


def count_vanished(raw: torch.Tensor, eroded: torch.Tensor) -> int:
    """Objects in `raw` with NO surviving pixel in `eroded` -- i.e. erased outright.

    Not a net component count: erosion also SPLITS blobs, which raises the component
    total and would mask the erasures we actually care about (thin fouling deleted).
    """
    n = 0
    for f_raw, f_er in zip(raw, eroded):
        cnt, lab = cv2.connectedComponents(f_raw.numpy().astype(np.uint8))
        surviving = set(np.unique(lab[f_er.numpy()])) - {0}
        n += (cnt - 1) - len(surviving)
    return n


def area_match_threshold(prob, gt, valid):
    """Threshold whose total predicted macro area is closest to total GT area.

    Returns (thr, ratio_at_thr). This is the honest "is the model emitting the right
    AMOUNT of macro" question, decoupled from whether it is in the right PLACE.
    """
    target = gt.sum().double()
    best, best_gap = GRID[0], float("inf")
    for t in GRID:
        area = ((prob > t) & valid).sum().double()
        gap = abs(area - target).item()
        if gap < best_gap:
            best, best_gap = t, gap
    area = ((prob > best) & valid).sum().double()
    return float(best), float(area / target.clamp(min=1))


def iou_at(prob, gt, valid, thr) -> float:
    pred = (prob > thr) & valid
    inter = (pred & gt).sum().double()
    union = (pred | gt).sum().double()
    return float(inter / union.clamp(min=1))


def best_iou(prob, gt, valid):
    scores = [(iou_at(prob, gt, valid, t), t) for t in GRID]
    v, t = max(scores)
    return v, float(t)


def coverage(macro, ship) -> torch.Tensor:
    """Per-frame amodal coverage % = |macro & ship| / |ship|, as a [N] tensor."""
    num = (macro & ship).flatten(1).sum(1).double()
    den = ship.flatten(1).sum(1).double()
    return 100.0 * num / den.clamp(min=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.PROJECT_ROOT / "best.pt"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fold", type=int, default=C.FOLD)
    args = ap.parse_args()

    set_seed()
    rows = eval_rows(load_manifest(), args.split, args.fold)

    model, ck = load_checkpoint(args.ckpt)
    print(summarise(ck, args.ckpt))
    print("  (the band is OUTSIDE each blob -- macro cores are fully supervised)")
    print(f"  scoring the {args.split.upper()} split: {len(rows)} frames\n")

    pred = predict_split(model, rows)
    prob_m, v = pred["prob_macro"], pred["valid_macro"]
    g_raw = pred["gt_macro"]
    ship_gt = pred["gt_ship"]
    pred_ship = pred["prob_ship"] > C.SHIP_THRESHOLD
    n_obj_raw = count_objects(g_raw)
    has_macro = g_raw.flatten(1).sum(1) > 0
    print(f"macro-bearing frames {int(has_macro.sum())} / "
          f"zero-macro {int((~has_macro).sum())} / "
          f"GT macro px {int(g_raw.sum())} / objects {n_obj_raw}\n")

    # ---------------------------------------------------------------- table A --
    print("A. AREA MATCHING vs label erosion  (thr* = threshold where pred area == GT area)")
    hdr = (f"{'erode':>6} {'GTpx':>9} {'%kept':>7} {'erased':>9} "
           f"{'thr*':>7} {'ratio':>7} {'IoU@thr*':>9} {'bestIoU':>8} {'@thr':>6}")
    print(hdr); print("-" * len(hdr))
    rowsA = []
    for r in ERODE:
        g = erode_gt(g_raw, r) & v
        kept = 100.0 * g.sum().item() / max(g_raw.sum().item(), 1)
        erased = count_vanished(g_raw, g)
        thr, ratio = area_match_threshold(prob_m, g, v)
        biou, bthr = best_iou(prob_m, g, v)
        rowsA.append((r, g, thr))
        print(f"{r:>6} {int(g.sum()):>9} {kept:>6.1f}% {erased:>4}/{n_obj_raw:<4} "
              f"{thr:>7.3f} {ratio:>7.2f} {iou_at(prob_m, g, v, thr):>9.3f} "
              f"{biou:>8.3f} {bthr:>6.3f}")

    # ---------------------------------------------------------------- table B --
    print("\nB. COVERAGE %  (the deliverable) -- GT vs predicted, and coverage MAE")
    hdr = (f"{'erode':>6} {'GTcov%':>8} {'predcov@0.5':>12} {'MAE@0.5':>9} "
           f"{'predcov@thr*':>13} {'MAE@thr*':>9}")
    print(hdr); print("-" * len(hdr))
    cov_gt0 = None
    for r, g, thr in rowsA:
        cg = coverage(g, ship_gt)
        if cov_gt0 is None:
            cov_gt0 = cg
        c50 = coverage((prob_m > 0.5) & v, pred_ship)
        cst = coverage((prob_m > thr) & v, pred_ship)
        print(f"{r:>6} {cg.mean():>7.3f}% {c50.mean():>11.3f}% "
              f"{(c50 - cg).abs().mean():>9.3f} {cst.mean():>12.3f}% "
              f"{(cst - cg).abs().mean():>9.3f}")
    spread = abs(cov_gt0.mean().item() - coverage(erode_gt(g_raw, 1) & v, ship_gt).mean().item())
    print(f"\n  -> GT coverage moves {spread:.3f} pp between 0px and 1px labelling "
          f"convention.\n     That spread IS the annotator label-noise floor on the headline metric.")

    # ---------------------------------------------------------------- table C --
    print("\nC. WHAT AN INSIDE IGNORE BAND WOULD DO TO THE REPORTED IoU")
    print("   'scored' keeps the eroded rim in the exam; 'ignored' deletes it (an inside")
    print("   band). The gap is IoU gained for free by not grading the hard pixels.")
    hdr = f"{'erode':>6} {'IoU scored':>11} {'IoU rim-ignored':>16} {'free gain':>10}"
    print(hdr); print("-" * len(hdr))
    for r, g, thr in rowsA:
        if r == 0:
            continue
        rim = g_raw & ~g                      # the inner rim an inside band would ignore
        v_in = v & ~rim                       # ... removed from the metric as well
        scored = iou_at(prob_m, g, v, thr)
        ignored = iou_at(prob_m, g, v_in, thr)
        print(f"{r:>6} {scored:>11.3f} {ignored:>16.3f} {ignored - scored:>+10.3f}")

    print("\nREAD table A via IoU@thr* (area held equal to GT, so this is PLACEMENT):")
    print("      rising  -> the rim was spurious; labels are fat.")
    print("      falling -> erosion deletes GT the model got right; labels are fine and")
    print("                 the under-prediction is the model.")
    print("      thr* itself is NOT the signal -- it must rise as GT shrinks, for any model.")


if __name__ == "__main__":
    main()
