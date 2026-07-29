"""Train/val/test splitting, grouped by capture day.

Lives apart from train.py so the read-only diagnostics can reproduce a split
without importing the trainer (and dragging in matplotlib, the loss, the loop).
Every diagnostic MUST reproduce the exact split it is scoring against, or it
silently evaluates on frames the checkpoint was trained on.

The grouping rule and why it exists are in CLAUDE.md; the short version is that
near-duplicate video-burst frames share a capture day, so grouping by day is what
keeps the same organism out of both sides of the split.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import config as C

_PART_RE = re.compile(r"LOF\d+_(.+)_P\w?\d{6,}", re.IGNORECASE)


def _stem(row) -> str:
    return Path(row["image_path"]).stem


def part_of(row) -> str:
    """Hull component parsed from the filename, case-normalised ('' if none)."""
    m = _PART_RE.search(_stem(row))
    return "_".join(t.capitalize() for t in m.group(1).split("_")) if m else ""


def load_duplicate_groups() -> set[str]:
    """Stems belonging to a multi-frame near-dup cluster (find_duplicates.py).

    These are pinned to TRAIN by lof_stratified_split so a near-identical pair
    never straddles the split. Absent file -> empty set (no pinning).
    """
    path = C.DATA_DIR / "duplicate_groups.json"
    if not path.exists():
        return set()
    return {s for cluster in json.loads(path.read_text()) for s in cluster}


def set_seed(seed: int = C.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def has_macro(row) -> bool:
    return int(row["n_macro_px"]) > 0


def describe(name: str, rows) -> str:
    n_macro = sum(1 for r in rows if has_macro(r))
    groups = ",".join(sorted({r.get("group", "") for r in rows}))
    return f"{name:5s} {len(rows):>4} frames  {n_macro:>3} macro  [{groups}]"


def stratified_split(rows, test_frac: float = 0.25, seed: int = C.SEED):
    """FALLBACK ONLY -- two-way image split stratified on macro presence.

    Used when the manifest has no usable `group` column. Near-duplicate video
    frames can straddle this split, so any number from it is optimistic. Kept so
    the pipeline still runs on ungrouped data; grouped_split is the real path.
    """
    rng = random.Random(seed)
    macro = [r for r in rows if has_macro(r)]
    plain = [r for r in rows if not has_macro(r)]
    for grp in (macro, plain):
        rng.shuffle(grp)
    n_macro, n_plain = round(len(macro) * test_frac), round(len(plain) * test_frac)
    test = macro[:n_macro] + plain[:n_plain]
    train = macro[n_macro:] + plain[n_plain:]
    rng.shuffle(train)
    return train, test


def grouped_split(rows, fold: int = C.FOLD):
    """Three-way split by capture-day group -> (train, val, test). val != test.

    Groups are sorted for determinism; `fold` selects the TEST group and VAL is
    the next group round-robin. Running every fold in 0..n_groups-1 is
    leave-one-group-out CV -- run them all and report mean +- sd, never one fold.

    Why three-way: config, thresholds and the checkpoint epoch must be chosen on
    VAL, leaving TEST untouched for a single final report. Selecting on the set
    you report inflated macro IoU by x5.2 (2026-07-20) -- a bigger error than the
    near-duplicate leak it was confused with.
    """
    groups = sorted({r.get("group", "").strip() for r in rows} - {""})
    if len(groups) < 3:
        print(f"!! only {len(groups)} group(s) in the manifest -- falling back to the "
              f"ungrouped stratified split. Numbers from it are OPTIMISTIC.\n"
              f"   Re-run export_masks.py to populate `group`.")
        train, test = stratified_split(rows)
        return train, test, test                       # val == test, flagged above

    n = len(groups)
    test_group, val_group = groups[fold % n], groups[(fold + 1) % n]
    train = [r for r in rows if r["group"] not in (test_group, val_group)]
    val = [r for r in rows if r["group"] == val_group]
    test = [r for r in rows if r["group"] == test_group]
    return train, val, test


def lof_stratified_split(rows, fold: int = C.FOLD, k: int = 5, seed: int = C.SEED,
                         holdout_split: bool = False):
    """Three-way split stratified on (LOF, part), near-dup clusters pinned to train.

    The 2026-07-24 decision: with a wide variety of vessels *within* each capture
    day, day is not a vessel proxy, so vessel/domain leakage is not the thing to
    guard against -- instance duplication is, and that is ~absent (find_duplicates
    finds ~1 pair). So we stratify at the frame level to match the LOF and part mix
    across train/val/test, and only pin the handful of true near-dups to train.

    ! This measures generalisation to new ships/organisms WITHIN the surveyed
      conditions -- a different (easier) question than the day-grouped split, which
      holds out a whole capture day. Numbers are NOT comparable across the two; keep
      them in separate rows in the writeup. grouped_split remains the conservative
      alternative.

    Mechanics: every frame in a multi-frame near-dup cluster -> train. The rest are
    bucketed by (LOF, part) and round-robin assigned to k folds (per-stratum start
    offset so tiny strata still spread), giving each fold a matched mix. TEST = fold
    `fold`, VAL = the next fold, TRAIN = the other k-2 folds + all pinned frames.

    holdout_split=True instead holds out ONE fold as the val+test pool and splits it
    in half (val/test), so TRAIN = the other k-1 folds + pinned. At k=5 that is
    80/10/10 with 5 folds -- fewer runs than k=10 for the same ratio, at the cost of
    n=5 and 50% test coverage. The two halves are stratum-balanced (sort by (LOF,
    part) then alternate), so val and test keep the matched mix.
    """
    pinned_stems = load_duplicate_groups()
    pinned = [r for r in rows if _stem(r) in pinned_stems]
    free = [r for r in rows if _stem(r) not in pinned_stems]

    strata: dict[tuple, list] = defaultdict(list)
    for r in free:
        strata[(r["lof"], part_of(r))].append(r)

    fold_of: dict[int, int] = {}
    for key, group in strata.items():
        g = sorted(group, key=_stem)                      # deterministic order
        random.Random(seed).shuffle(g)
        # stable per-stratum offset so 1-2 frame strata don't all land in fold 0
        off = int(hashlib.md5(str(key).encode()).hexdigest(), 16) % k
        for i, r in enumerate(g):
            fold_of[id(r)] = (i + off) % k

    if holdout_split:
        # Hold out ONE fold as the val+test pool and split it in half. The bin is
        # already (LOF, part)-matched; sort by stratum then alternate so both halves
        # keep that mix. train = the other k-1 folds + pinned (80/10/10 at k=5).
        f = fold % k
        held = sorted((r for r in free if fold_of[id(r)] == f),
                      key=lambda r: (r["lof"], part_of(r), _stem(r)))
        test = held[0::2]
        val = held[1::2]
        train = [r for r in free if fold_of[id(r)] != f] + pinned
        return train, val, test

    test_f, val_f = fold % k, (fold + 1) % k
    test = [r for r in free if fold_of[id(r)] == test_f]
    val = [r for r in free if fold_of[id(r)] == val_f]
    train = [r for r in free if fold_of[id(r)] not in (test_f, val_f)] + pinned
    return train, val, test


def matched_ungrouped_split(rows, fold: int = C.FOLD, seed: int = C.SEED):
    """Image-level split with the SAME split sizes and macro counts as `fold`.

    The control for "how much of the grouped-split drop is leakage?". Because the
    sizes and macro composition are copied from the grouped fold, the ONLY thing
    that differs is whether near-duplicate burst frames may straddle the split.
    Any gap in macro IoU is therefore attributable to grouping alone -- not to
    training-set size, not to macro-frame count.

    Measured 2026-07-20: 0.079 ungrouped vs 0.042 grouped, i.e. leakage is worth
    about x1.9. Expect this to score HIGHER than the grouped fold; that gap is
    the leak.
    """
    reference = grouped_split(rows, fold)
    want = [(sum(1 for r in s if has_macro(r)), sum(1 for r in s if not has_macro(r)))
            for s in reference]

    rng = random.Random(seed)
    macro = [r for r in rows if has_macro(r)]
    plain = [r for r in rows if not has_macro(r)]
    rng.shuffle(macro)
    rng.shuffle(plain)

    out, mi, pi = [], 0, 0
    for n_macro, n_plain in want:
        split = macro[mi:mi + n_macro] + plain[pi:pi + n_plain]
        mi, pi = mi + n_macro, pi + n_plain
        rng.shuffle(split)
        out.append(split)
    return tuple(out)


def eval_rows(rows, split: str = "val", fold: int = C.FOLD):
    """The rows a diagnostic should score against. `split` is 'val' or 'test'.

    Default 'val' everywhere: val is where thresholds and configs may honestly be
    chosen. Reach for 'test' only to report an already-decided number.
    """
    _, val, test = grouped_split(rows, fold)
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    return val if split == "val" else test
