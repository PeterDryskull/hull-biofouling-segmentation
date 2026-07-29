"""Training loop for the 2-channel (ship, macro) multi-label segmenter.

AMP + AdamW + cosine LR. Per-channel BCE + region loss, per-channel IoU, and both
coverage metrics (naive vs amodal). Stats (NORM + POS_WEIGHT) are recomputed on
the TRAIN split only -- no leakage.

  python train.py --fold 2 --epochs 300      # one grouped fold
  python train.py --fold 2 --ungrouped       # leakage control (see splits.py)
  python train.py --overfit                  # wiring test -> macro IoU ~1.0

**Selection discipline.** The checkpoint is chosen on VAL macro IoU and TEST is
scored exactly once, at the end, from that val-selected checkpoint. Choosing the
epoch on the set you report inflated macro IoU by x5.2 (2026-07-20) -- a larger
error than the near-duplicate leak it was confused with. Never evaluate test
inside the loop.

Run every fold in 0..n_groups-1 and report mean +- sd. A single fold is not a
result: fold spread was 0.042-0.416 on 2026-07-20, and both extremes came from
test sets holding only 3-4 macro frames.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from augment import train_tf, val_tf
from checkpoint import load_checkpoint
from dataset import HullDataset, load_manifest
from losses import MultilabelLoss
from metrics import ChannelIoU, coverage_amodal, coverage_naive, probs_to_masks
from model import build_model
from preprocess import compute_norm_stats, compute_pos_weight
from splits import (
    describe, grouped_split, has_macro, lof_stratified_split,
    matched_ungrouped_split, set_seed,
)
from viz import render_panels

DEVICE = "cuda"


@torch.no_grad()
def evaluate(model, loader):
    """-> ((ship_iou, macro_iou), coverage MAE amodal, coverage MAE naive)."""
    model.eval()
    iou = ChannelIoU(DEVICE)
    amodal_err, naive_err = [], []
    for img, target, valid in loader:
        img, target, valid = img.to(DEVICE), target.to(DEVICE), valid.to(DEVICE)
        with torch.amp.autocast("cuda"):
            logits = model(img).float()
        iou.update(logits, target, valid)

        pred_ship, pred_macro = probs_to_masks(logits)
        gt_ship = target[:, C.SHIP_CH] > 0.5
        gt_macro = target[:, C.MACRO_CH] > 0.5
        for b in range(img.shape[0]):
            amodal_err.append(abs(coverage_amodal(pred_ship[b], pred_macro[b])
                                  - coverage_amodal(gt_ship[b], gt_macro[b])))
            naive_err.append(abs(coverage_naive(pred_ship[b], pred_macro[b])
                                 - coverage_naive(gt_ship[b], gt_macro[b])))
    return iou.compute(), float(np.mean(amodal_err)), float(np.mean(naive_err))


def save_checkpoint(model, path, pos_weight, **extra) -> None:
    """Weights plus everything needed to reproduce inference months later.

    checkpoint.restore_config() reads this back; keep the two in step.
    """
    torch.save(
        {
            "model_state": model.state_dict(),
            "channel_map": C.CHANNEL_MAP,
            "norm_mean": C.NORM_MEAN,
            "norm_std": C.NORM_STD,
            "pos_weight": pos_weight,
            "thresholds": {"ship": C.SHIP_THRESHOLD, "macro": C.MACRO_THRESHOLD},
            "preprocess": {
                "apply": C.PREPROCESS,
                "gauss_kernel": C.GAUSS_KERNEL,
                "flatfield_eps": C.FLATFIELD_EPS,
                "flatfield_mode": C.FLATFIELD_MODE,
                "rescale_percentile": C.RESCALE_PERCENTILE,
                "use_clahe": C.USE_CLAHE,
                "colour_space": C.COLOUR_SPACE,
                "chroma_norm": C.CHROMA_NORM,
                "ignore_band_px": C.IGNORE_BAND_PX,
            },
            "loss": {
                "dice_per_image": C.DICE_PER_IMAGE,
                "use_tversky": C.USE_TVERSKY,
                "tversky": [C.TVERSKY_ALPHA, C.TVERSKY_BETA, C.TVERSKY_GAMMA],
                "lambda_region": C.LAMBDA_REGION,
            },
            "sampling": {
                "oversample_positives": C.OVERSAMPLE_POSITIVES,
                "positive_repeat": C.POSITIVE_REPEAT,
                "macro_focus_p": C.MACRO_FOCUS_P,
            },
            "arch": {
                "crop_size": C.CROP_SIZE,
                "output_stride": C.ENCODER_OUTPUT_STRIDE,
                "atrous_rates": list(C.DECODER_ATROUS_RATES),
            },
            **extra,
        },
        path,
    )


def build_splits(rows, fold: int, overfit: bool, ungrouped: bool, n_overfit: int,
                 all_data: bool = False, stratified: bool = False, kfolds: int = 5,
                 holdout_split: bool = False):
    """-> (train, val, test) rows, with the split described on stdout."""
    if overfit:
        subset = rows[:n_overfit]
        print(f"OVERFIT wiring test on {len(subset)} image(s)\n")
        return subset, subset, subset

    if all_data:
        # Deliberately no held-out data: this checkpoint exists to PRE-ANNOTATE
        # unlabelled frames, not to be scored. Returning empty val/test makes the
        # absence structural -- run() cannot print a TEST line it does not have.
        print(f"--all: training on ALL {len(rows)} labelled frames -- NO val, NO test.")
        print("  !! LABELLING TOOL ONLY. There is no held-out score for this checkpoint;")
        print("     never quote a number from it. Use the LOGO folds to report capability.\n")
        return rows, [], []

    if stratified:
        splits = lof_stratified_split(rows, fold, k=kfolds, holdout_split=holdout_split)
        mode = "held-out fold split val/test (80/10/10)" if holdout_split else "val = next fold"
        print(f"LOF/part-stratified split, fold {fold} of {kfolds} "
              f"(near-dups pinned to train; {mode})")
        print("  !! measures generalisation to new ships WITHIN surveyed conditions --")
        print("     NOT comparable to the day-grouped numbers. Label it as its own result.")
    elif ungrouped:
        splits = matched_ungrouped_split(rows, fold)
        print(f"UNGROUPED control split, sizes matched to fold {fold}")
        print("  !! near-duplicate burst frames MAY straddle this split -- that is the point.")
    else:
        splits = grouped_split(rows, fold)
        print(f"grouped split by capture day, fold {fold}")

    for name, subset in zip(("train", "val", "test"), splits):
        print("  " + describe(name, subset))
    print("  checkpointing on VAL macro IoU; TEST is scored once at the end.\n")
    return splits


def prepare_training_stats(train_rows):
    """Norm stats + pos_weight over the TRAIN split only. Sets C.NORM_* in place."""
    mean, std = compute_norm_stats(train_rows)
    C.NORM_MEAN, C.NORM_STD = tuple(mean), tuple(std)

    pos_weight = compute_pos_weight(train_rows)
    if C.MACRO_POS_WEIGHT_MAX is not None:
        capped = min(pos_weight[C.MACRO_CH], C.MACRO_POS_WEIGHT_MAX)
        print(f"macro pos_weight capped {pos_weight[C.MACRO_CH]:.2f} -> {capped:.2f}")
        pos_weight[C.MACRO_CH] = capped

    print(f"train NORM_MEAN {tuple(round(x, 3) for x in C.NORM_MEAN)}  "
          f"pos_weight {tuple(round(x, 3) for x in pos_weight)}")
    region = "tversky" if C.USE_TVERSKY else "dice"
    a, b, g = ((C.TVERSKY_ALPHA, C.TVERSKY_BETA, C.TVERSKY_GAMMA)
               if C.USE_TVERSKY else (0.5, 0.5, 1.0))
    print(f"loss: region={region} a={a} b={b} g={g}  per_image={C.DICE_PER_IMAGE}  "
          f"macro_focus_p={C.MACRO_FOCUS_P}\n")
    return pos_weight


def run(overfit: bool, epochs: int, lr: float, n_overfit: int, fold: int = C.FOLD,
        ungrouped: bool = False, tag: str = "", all_data: bool = False,
        init_from: str | None = None, stratified: bool = False, kfolds: int = 5,
        holdout_split: bool = False, outdir: str | None = None) -> None:
    set_seed()
    # All run artifacts (best/last checkpoints, curve, panels) go under one root.
    # Default keeps the historical layout -- checkpoints in the project root, panels
    # in data/. Pass --outdir to collect everything for one run in a single folder.
    out = Path(outdir) if outdir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out if out is not None else C.PROJECT_ROOT
    viz_dir = out if out is not None else C.DATA_DIR
    rows = load_manifest()
    train_rows, val_rows, test_rows = build_splits(rows, fold, overfit, ungrouped,
                                                   n_overfit, all_data, stratified, kfolds,
                                                   holdout_split)

    # Positive oversampling: repeat macro-bearing TRAIN rows so batches actually
    # contain macro. Train split only -- never val/test.
    if C.OVERSAMPLE_POSITIVES and not overfit:
        extra = [r for r in train_rows if has_macro(r)] * (C.POSITIVE_REPEAT - 1)
        train_rows = train_rows + extra
        random.Random(C.SEED).shuffle(train_rows)
        print(f"oversampling: +{len(extra)} repeated macro rows -> {len(train_rows)} train rows")

    pos_weight = prepare_training_stats(train_rows)

    tf_train = val_tf() if overfit else train_tf()      # deterministic for overfit
    workers = 0 if overfit else 6
    bs = min(len(train_rows), C.BATCH_SIZE)
    make_loader = lambda ds, shuffle: DataLoader(
        ds, batch_size=bs, shuffle=shuffle, drop_last=shuffle,
        num_workers=workers, pin_memory=workers > 0, persistent_workers=workers > 0)

    train_dl = make_loader(HullDataset(train_rows, tf_train, preprocess=C.PREPROCESS,
                                       macro_focus_p=0.0 if overfit else C.MACRO_FOCUS_P),
                           not overfit)
    val_dl = make_loader(HullDataset(val_rows, val_tf(), preprocess=C.PREPROCESS), False) if val_rows else None
    test_dl = make_loader(HullDataset(test_rows, val_tf(), preprocess=C.PREPROCESS), False) if test_rows else None

    if init_from:
        # Warm start: weights only. restore=False is deliberate -- the norm stats
        # and pos_weight were just recomputed on THIS train split above, and
        # restoring the checkpoint's would silently reinstate the old ones.
        model, _ = load_checkpoint(C.PROJECT_ROOT / init_from, DEVICE, restore=False)
        print(f"warm start from {init_from} (weights only; stats recomputed above)")
    else:
        model = build_model().to(DEVICE)
    loss_fn = MultilabelLoss(pos_weight=pos_weight).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    # Deterministic (val_tf, no aug) TRAIN loader, reused for the every-5-epoch
    # train-fit curve AND the final best-checkpoint train metric. None in the
    # overfit / all-data paths (there is no val-selected report there).
    train_eval_dl = (make_loader(HullDataset(train_rows, val_tf(), preprocess=C.PREPROCESS), False)
                     if not overfit and not all_data else None)

    curve, train_curve = [], []
    best_macro, best_epoch = -1.0, 0
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for img, target, valid in train_dl:
            img, target, valid = img.to(DEVICE), target.to(DEVICE), valid.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = loss_fn(model(img).float(), target, valid)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
        sched.step()

        if all_data:                       # no val exists -> nothing to select on
            if ep % 5 == 0 or ep == 1 or ep == epochs:
                print(f"ep {ep:3d}  loss {running/len(train_dl):.4f}")
            continue

        # Model selection happens on VAL. TEST is never seen inside the loop.
        (ship_iou, macro_iou), amae, nmae = evaluate(model, val_dl)
        curve.append((ep, ship_iou, macro_iou))
        if macro_iou > best_macro:
            best_macro, best_epoch = macro_iou, ep
            if not overfit:
                save_checkpoint(model, ckpt_dir / f"best{tag}.pt", pos_weight,
                                epoch=ep, macro_iou=macro_iou, fold=fold,
                                ungrouped=ungrouped,
                                groups={"val": sorted({r["group"] for r in val_rows}),
                                        "test": sorted({r["group"] for r in test_rows})})

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            # Train-fit at the SAME cadence -> the train-vs-val divergence curve.
            if train_eval_dl is not None:
                (tr_ship, tr_macro), _, _ = evaluate(model, train_eval_dl)
                train_curve.append((ep, tr_ship, tr_macro))
                tr_str = f"  train_MACRO_IoU {tr_macro:.3f}  train_ship_IoU {tr_ship:.3f}"
            else:
                tr_str = ""
            print(f"ep {ep:3d}  loss {running/len(train_dl):.4f}  "
                  f"val_MACRO_IoU {macro_iou:.3f}  val_ship_IoU {ship_iou:.3f}"
                  f"{tr_str}  cov_MAE amodal {amae:.1f}  naive {nmae:.1f}")

    if all_data:
        save_checkpoint(model, ckpt_dir / f"last{tag}.pt", pos_weight,
                        epoch=epochs, fold=-1)
        # Fit-quality readout on the training data itself (deterministic transform,
        # no augmentation). This is NOT generalisation -- it only confirms the run
        # converged before the checkpoint gets used to pre-annotate.
        eval_dl = make_loader(HullDataset(train_rows, val_tf(), preprocess=C.PREPROCESS), False)
        (ship_iou, macro_iou), _, _ = evaluate(model, eval_dl)
        print(f"\nsaved last{tag}.pt -- {epochs} epochs on all {len(train_rows)} frames")
        print(f"TRAIN-SET IoU (fit quality, NOT generalisation): "
              f"ship {ship_iou:.3f}  macro {macro_iou:.3f}")
        print("!! pre-annotation tool only -- no held-out score exists for this checkpoint.")
        return

    print(f"\nbest VAL macro IoU {best_macro:.3f} at epoch {best_epoch} (of {epochs})")
    if overfit:
        return

    save_checkpoint(model, ckpt_dir / f"last{tag}.pt", pos_weight,
                    epoch=epochs, fold=fold)
    kind = "stratified" if stratified else "ungrouped" if ungrouped else "grouped"
    report_test(model, test_dl, test_rows, fold, best_epoch, kind, tag, curve,
                ckpt_dir, viz_dir, train_eval_dl, train_curve)


def report_test(model, test_dl, test_rows, fold, best_epoch, kind, tag, curve,
                ckpt_dir=C.PROJECT_ROOT, viz_dir=C.DATA_DIR, train_dl=None,
                train_curve=None) -> None:
    """Score TEST once from the val-selected checkpoint, then write curve + panels.

    If `train_dl` is given, also score the TRAIN split with that same checkpoint --
    a fit-quality readout whose gap to TEST is the overfitting signal. It is a
    DIAGNOSTIC, never a capability number; do not report train IoU as a result.
    """
    model, _ = load_checkpoint(ckpt_dir / f"best{tag}.pt", DEVICE, restore=False)
    (ship_iou, macro_iou), amae, nmae = evaluate(model, test_dl)
    print(f"\nTEST ({kind}, fold {fold}, ep {best_epoch})  MACRO_IoU {macro_iou:.3f}  "
          f"ship_IoU {ship_iou:.3f}  cov_MAE amodal {amae:.2f}  naive {nmae:.2f}")
    print("  ^ report this once, as part of a mean +- sd over all folds.")
    print("  ^ cov_MAE looks good when the model predicts almost nothing -- GT coverage")
    print("    is ~0.2%. Never quote it without macro IoU beside it.")

    if train_dl is not None:
        (tr_ship, tr_macro), _, _ = evaluate(model, train_dl)
        print(f"TRAIN (fit, {kind}, fold {fold})  MACRO_IoU {tr_macro:.3f}  "
              f"ship_IoU {tr_ship:.3f}  (train-test macro gap {tr_macro - macro_iou:+.3f})")
        print("  ^ DIAGNOSTIC only (fit quality, not generalisation) -- the gap to TEST "
              "flags overfitting; never quote train IoU as a result.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = np.array(curve)
    plt.figure(figsize=(8, 5))
    plt.plot(a[:, 0], a[:, 2], "-o", ms=3, label="val macro IoU")
    plt.plot(a[:, 0], a[:, 1], "-o", ms=3, alpha=0.6, label="val ship IoU")
    if train_curve:                                   # every-5-epoch train fit
        t = np.array(train_curve)
        plt.plot(t[:, 0], t[:, 2], "-s", ms=3, label="train macro IoU")
        plt.plot(t[:, 0], t[:, 1], "-s", ms=3, alpha=0.6, label="train ship IoU")
    plt.axvline(best_epoch, color="crimson", ls="--", alpha=0.7, label=f"best @ {best_epoch}")
    plt.axhline(macro_iou, color="seagreen", ls=":", alpha=0.8, label=f"TEST macro {macro_iou:.3f}")
    plt.xlabel("epoch"); plt.ylabel("IoU")
    plt.title(f"Train/Val IoU vs epoch ({kind}, fold {fold})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(viz_dir / f"heldout_curve{tag}.png", dpi=110)
    print(f"wrote {viz_dir / f'heldout_curve{tag}.png'}")
    render_panels(model, test_rows, viz_dir / f"test_predictions{tag}.png", device=DEVICE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--n", type=int, default=3, help="images for overfit mode")
    ap.add_argument("--fold", type=int, default=C.FOLD,
                    help="which capture-day group is TEST (val = next). Run every "
                         "fold for leave-one-group-out CV + error bars.")
    ap.add_argument("--ungrouped", action="store_true",
                    help="CONTROL: image-level split with sizes matched to --fold, so "
                         "burst frames can leak. Isolates grouping as the one variable.")
    ap.add_argument("--tag", default="", help="suffix for best/last/curve/panel filenames")
    ap.add_argument("--all", dest="all_data", action="store_true",
                    help="train on EVERY labelled frame, no val/test. For building a "
                         "pre-annotation checkpoint only -- it has no held-out score, "
                         "so no number from it is reportable. Saves last<tag>.pt.")
    ap.add_argument("--init", dest="init_from", default=None,
                    help="warm start from an existing checkpoint (weights only). Use a "
                         "LOWER --lr than from scratch; this is fine-tuning, not training.")
    ap.add_argument("--stratified", action="store_true",
                    help="LOF/part-stratified frame-level split (near-dups pinned to "
                         "train). Balanced folds; measures a DIFFERENT question than the "
                         "day-grouped split -- not comparable to those numbers.")
    ap.add_argument("--kfolds", type=int, default=5,
                    help="number of stratified bins (default 5 -> 60/20/20; "
                         "10 -> 80/10/10). --fold must be in 0..kfolds-1.")
    ap.add_argument("--holdout-split", dest="holdout_split", action="store_true",
                    help="stratified only: hold out ONE fold and split it val/test, so "
                         "train = the other k-1 folds (80/10/10 at k=5). Default is "
                         "val = the next fold (60/20/20 at k=5).")
    ap.add_argument("--colour-space", dest="colour_space", default=None,
                    choices=["LAB", "HSV", "RGB"],
                    help="ablation: model input colour space (overrides config.COLOUR_SPACE). "
                         "Correct-once-in-L, then convert to this space.")
    ap.add_argument("--raw", action="store_true",
                    help="ablation: skip illumination correction (PREPROCESS=False). The "
                         "frame is still encoded in --colour-space, giving the raw half of "
                         "the correction x space factorial. NORM stats + pos_weight recompute "
                         "on the train split to match, so inputs and stats never disagree.")
    ap.add_argument("--outdir", default=None,
                    help="collect ALL run artifacts (best/last checkpoints, curve, panels) in "
                         "this folder instead of the project root + data/. Keeps an experiment "
                         "self-contained; run_ablation.py points every run at data/ablation/.")
    ap.add_argument("--crop-size", dest="crop_size", type=int, default=None,
                    help="train crop / eval resize size (default 512). 1024 -> finer logit grid.")
    ap.add_argument("--output-stride", dest="output_stride", type=int, default=None,
                    choices=[8, 16], help="encoder output stride (default 16). 8 = finer semantic "
                         "grid (auto-doubles ASPP rates to 24/48/72); ~2-3x VRAM/time.")
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=None,
                    help="override batch size (default 6). Drop to 1-2 for 1024/os8 to fit VRAM.")
    args = ap.parse_args()

    # Architecture / resolution overrides -- set on config BEFORE run() so build_model,
    # the transforms and the saved checkpoint all agree. Persisted in the checkpoint.
    if args.crop_size:
        C.CROP_SIZE = args.crop_size
    if args.output_stride:
        C.ENCODER_OUTPUT_STRIDE = args.output_stride
        if args.output_stride == 8:
            C.DECODER_ATROUS_RATES = (24, 48, 72)   # preserve receptive field at os=8
    if args.batch_size:
        C.BATCH_SIZE = args.batch_size
    print(f"ARCH  crop={C.CROP_SIZE}  output_stride={C.ENCODER_OUTPUT_STRIDE}  "
          f"atrous={C.DECODER_ATROUS_RATES}  batch={C.BATCH_SIZE}")

    # Ablation overrides -- set on the config module BEFORE run(), so the stats
    # recompute, the dataset, the transforms and the saved checkpoint all see the
    # same arm. run() recomputes NORM + pos_weight on the train split each call, so
    # every arm gets matched normalisation automatically.
    if args.colour_space:
        C.COLOUR_SPACE = args.colour_space
    if args.raw:
        C.PREPROCESS = False
    print(f"ARM  COLOUR_SPACE={C.COLOUR_SPACE}  PREPROCESS={C.PREPROCESS}  "
          f"({'raw' if not C.PREPROCESS else 'corrected'})\n")

    if args.overfit:
        run(overfit=True, epochs=args.epochs or 80, lr=args.lr or 1e-3, n_overfit=args.n)
    else:
        run(overfit=False, epochs=args.epochs or 50, lr=args.lr or 1e-4,
            n_overfit=args.n, fold=args.fold, ungrouped=args.ungrouped, tag=args.tag,
            all_data=args.all_data, init_from=args.init_from, stratified=args.stratified,
            kfolds=args.kfolds, holdout_split=args.holdout_split, outdir=args.outdir)
