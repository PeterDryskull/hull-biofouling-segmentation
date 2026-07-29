"""Test E -- small-subset memorisation, with a random-label control.

Question: can the network fit a tiny fixed set of macro-bearing frames when every
confound is removed -- no augmentation, no weight decay, no early stopping? If it
CAN'T, capacity/optimisation are not the ceiling, and the cause is structural:
either contradictory labels or a resolution bottleneck.

The control disambiguates those two. We retrain from scratch on the SAME frames
with the macro masks rolled onto different images (a deterministic but arbitrary
image->mask map, same blob-size distribution). Reading:
  * real ~95%, control ~95%   -> nothing structural; the ~0.6 run number is
    augmentation/regularisation/generalisation, not a ceiling.
  * real caps, control ~95%   -> capacity+resolution fine; real labels are
    unfittable => CONTRADICTION (the hypothesis), quantified by the gap.
  * real caps, control caps    -> a RESOLUTION bottleneck caps both (the ~1/4-res
    logit grid can't render small/thin macro); not contradiction.

12 macro-bearing frames spanning the macro-size range. Deterministic. Uses the
canonical config (LAB + illumination correction); the ImageNet encoder is fully
trainable (no freezing). Writes a curve + log to data/diagnostics/.

    python test_e_overfit.py
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import config as C
from augment import val_tf
from dataset import HullDataset, load_manifest
from losses import MultilabelLoss
from metrics import ChannelIoU
from model import build_model
from preprocess import compute_norm_stats, compute_pos_weight
from splits import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = C.DATA_DIR / "diagnostics"


def load_cached(subset):
    """Preload the subset as fixed 512x512 tensors (val_tf, no augmentation)."""
    ds = HullDataset(subset, val_tf(), preprocess=C.PREPROCESS)
    imgs, tgts, vals = zip(*(ds[i] for i in range(len(subset))))
    return (torch.stack(imgs).to(DEVICE),
            torch.stack(tgts).to(DEVICE),
            torch.stack(vals).to(DEVICE))


@torch.no_grad()
def insample_iou(model, imgs, tgts, vals, bs=6):
    model.eval()
    m = ChannelIoU(DEVICE)
    for i in range(0, len(imgs), bs):
        with torch.amp.autocast("cuda"):
            logits = model(imgs[i:i + bs]).float()
        m.update(logits, tgts[i:i + bs], vals[i:i + bs])
    return m.compute()                                   # (ship_iou, macro_iou)


def overfit(imgs, tgts, vals, pos_weight, epochs, lr, tag, bs=6):
    model = build_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)   # WD OFF
    loss_fn = MultilabelLoss(pos_weight=pos_weight).to(DEVICE)
    scaler = torch.amp.GradScaler("cuda")
    n = len(imgs)
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        for i in range(0, n, bs):
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = loss_fn(model(imgs[i:i + bs]).float(), tgts[i:i + bs], vals[i:i + bs])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if ep % 25 == 0 or ep == 1 or ep == epochs:
            ship, macro = insample_iou(model, imgs, tgts, vals, bs)
            curve.append((ep, ship, macro))
            print(f"  [{tag}] ep {ep:4d}  loss {loss.item():.4f}  "
                  f"in-sample macro {macro:.3f}  ship {ship:.3f}", flush=True)
    return curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="macro-bearing frames to memorise")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed()

    rows = load_manifest()
    macro = sorted((r for r in rows if int(r["n_macro_px"]) > 0),
                   key=lambda r: int(r["n_macro_px"]))
    idx = np.linspace(0, len(macro) - 1, args.n).round().astype(int)
    subset = [macro[i] for i in idx]
    areas = [int(macro[i]["n_macro_px"]) for i in idx]
    print(f"Test E: memorising {len(subset)} macro-bearing frames "
          f"(macro px {areas[0]}..{areas[-1]}), {args.epochs} epochs, no aug / no WD.\n")

    # Norm stats + pos_weight on the subset so inputs and the loss match it.
    C.NORM_MEAN, C.NORM_STD = (lambda m, s: (tuple(m), tuple(s)))(*compute_norm_stats(subset))
    pos_weight = compute_pos_weight(subset)
    imgs, tgts, vals = load_cached(subset)

    print("--- REAL labels ---")
    real = overfit(imgs, tgts, vals, pos_weight, args.epochs, args.lr, "real")

    # Control: roll macro masks onto different images (arbitrary but memorisable,
    # same blob-size distribution). Ship channel untouched.
    roll = torch.tensor([(i + 1) % len(imgs) for i in range(len(imgs))])
    tgts_c, vals_c = tgts.clone(), vals.clone()
    tgts_c[:, C.MACRO_CH] = tgts[roll, C.MACRO_CH]
    vals_c[:, C.MACRO_CH] = vals[roll, C.MACRO_CH]
    print("\n--- CONTROL: macro masks rolled onto other images ---")
    ctrl = overfit(imgs, tgts_c, vals_c, pos_weight, args.epochs, args.lr, "ctrl")

    real_final = max(m for _, _, m in real)
    ctrl_final = max(m for _, _, m in ctrl)
    print(f"\n=== Test E summary ===")
    print(f"  best in-sample macro IoU  --  REAL {real_final:.3f}   CONTROL {ctrl_final:.3f}")
    print("  reading: control high & real low => contradiction; both low => resolution;")
    print("           both high => no structural ceiling (blame aug/reg/generalisation).")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    for c, lab, col in ((real, "real labels", "seagreen"), (ctrl, "control (rolled)", "crimson")):
        a = np.array(c)
        plt.plot(a[:, 0], a[:, 2], "-o", ms=3, color=col, label=f"{lab} (best {max(a[:,2]):.3f})")
    plt.axhline(0.95, color="gray", ls=":", alpha=0.7, label="0.95 memorised")
    plt.xlabel("epoch"); plt.ylabel("in-sample macro IoU")
    plt.title(f"Test E: small-subset memorisation ({len(subset)} frames)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    p = OUT / "test_e_overfit.png"
    plt.savefig(p, dpi=120)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
