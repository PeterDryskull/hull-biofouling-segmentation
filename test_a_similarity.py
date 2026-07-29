"""Label-consistency rate among superpixel pairs that LOOK alike (>= tau cosine).

Test A asks "does my nearest neighbour disagree?" -- but a nearest neighbour can
still be far away, so that rate mixes genuine lookalikes with isolated patches.
This asks the question that supports a thesis claim: among pairs of hull patches
that are >= tau similar in appearance, how often do they carry OPPOSITE labels?

  ! A raw rate is meaningless without a chance baseline. Background superpixels
    outnumber macro ~20:1, so for any fixed pair set the expected opposite-label
    rate under "labels independent of appearance" is 2*n1*n0/(n*(n-1)). Reported
    alongside every observed rate. Observed << chance means appearance predicts
    the label well and the labelling is largely self-consistent.

  ! Within-image only. Two patches in the same frame share lighting, turbidity,
    water column, vessel and camera, so a disagreement cannot be blamed on
    imaging conditions. The cross-image number is inflated by exactly that and
    is not what you want to quote.

  ! THIS IS NOT AN ERROR RATE. It conflates (a) labeller inconsistency,
    (b) genuine ambiguity in the imagery (the slime->macro continuum has no
    defensible edge), and (c) the encoder calling two things similar that a human
    reads as different. Quote it as "appearance-space label contradiction",
    an UPPER BOUND on labeller inconsistency, never as "my error rate".

Embeddings are cached, so re-runs with different tau are instant.

    python test_a_similarity.py
    python test_a_similarity.py --limit 60      # smoke test
"""
from __future__ import annotations

import argparse

import numpy as np

import config as C
from dataset import load_manifest
from splits import set_seed
from test_a_contradiction import build, load_encoder

OUT = C.DATA_DIR / "diagnostics"
CACHE = OUT / "test_a_embeddings.npz"
TAUS = [0.80, 0.90, 0.95, 0.98, 0.99]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--refresh", action="store_true", help="ignore cached embeddings")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed()

    if CACHE.exists() and not args.refresh and not args.limit:
        z = np.load(CACHE)
        vecs, labels, img_idx = z["vecs"], z["labels"], z["img_idx"]
        print(f"loaded cached embeddings: {len(vecs)} superpixels")
    else:
        rows = load_manifest()
        if args.limit:
            rows = rows[:args.limit]
        print(f"embedding {len(rows)} frames with stock ImageNet ResNet-50 ...")
        vecs, labels, img_idx, _ = build(rows, load_encoder())
        if not args.limit:
            np.savez_compressed(CACHE, vecs=vecs, labels=labels, img_idx=img_idx)

    n_macro, n_bg = int((labels == 1).sum()), int((labels == 0).sum())
    print(f"{len(vecs)} hull superpixels  (macro {n_macro}, background {n_bg}, "
          f"macro rate {n_macro/len(vecs):.1%})\n")

    # tau -> [qualifying pairs, opposite pairs, expected-opposite under chance,
    #         macro-involving pairs, macro-involving opposite]
    acc = {t: np.zeros(6) for t in TAUS}
    for im in np.unique(img_idx):
        sel = np.where(img_idx == im)[0]
        if len(sel) < 2:
            continue
        lab = labels[sel]
        n, n1 = len(sel), int((lab == 1).sum())
        n0 = n - n1
        chance = 2.0 * n1 * n0 / (n * (n - 1))          # P(opposite) for a random pair
        # P(opposite | at least one macro). Macro is ~4.6% of superpixels, so a
        # RANDOM macro-involving pair is opposite-labelled ~98% of the time --
        # without this the macro column reads as alarming when it is excellent.
        denom = n * (n - 1) - n0 * (n0 - 1)
        chance_m = (2.0 * n1 * n0 / denom) if denom else 0.0
        sim = vecs[sel] @ vecs[sel].T
        iu = np.triu_indices(n, k=1)
        s, opp = sim[iu], lab[iu[0]] != lab[iu[1]]
        involves_macro = (lab[iu[0]] == 1) | (lab[iu[1]] == 1)
        for t in TAUS:
            q = s >= t
            if not q.any():
                continue
            acc[t] += [q.sum(), (opp & q).sum(), chance * q.sum(),
                       (involves_macro & q).sum(), (involves_macro & opp & q).sum(),
                       chance_m * (involves_macro & q).sum()]

    print("WITHIN-IMAGE pairs (lighting/turbidity/vessel controlled by construction)")
    print(f"  {'tau':>5} | {'pairs':>10} {'contradict':>10} {'chance':>7} {'ratio':>6}"
          f" || {'macro pairs':>11} {'contradict':>10} {'chance':>7} {'ratio':>6}")
    for t in TAUS:
        pairs, opp, exp, mpairs, mopp, mexp = acc[t]
        if pairs == 0:
            continue
        obs, ch = opp / pairs, exp / pairs
        mobs = mopp / mpairs if mpairs else float("nan")
        mch = mexp / mpairs if mpairs else float("nan")
        print(f"  {t:>5.2f} | {int(pairs):>10,} {obs:>9.2%} {ch:>7.2%} "
              f"{obs/ch if ch else float('nan'):>6.2f} || {int(mpairs):>11,} "
              f"{mobs:>9.2%} {mch:>7.2%} {mobs/mch if mch else float('nan'):>6.2f}")

    print("\n  contradict = both patches >= tau similar but labelled differently")
    print("  chance     = same pair count, labels independent of appearance")
    print("  ratio < 1  => appearance predicts the label better than chance,")
    print("               i.e. the labelling is largely self-consistent")
    print("\n  ! upper bound on labeller inconsistency -- includes genuine ambiguity")
    print("    and encoder error. Do not report as an error rate.")


if __name__ == "__main__":
    main()
