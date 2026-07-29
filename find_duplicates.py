"""Detect visual near-duplicate frames and write their clusters to an artifact.

The split logic (splits.lof_stratified_split) reads data/duplicate_groups.json and
pins every multi-frame cluster to the TRAIN side, so a near-identical pair can
never straddle train/val/test. Everything else is free to be LOF/part-stratified.

Near-dup criterion (deliberately strict -- see the 2026-07-24 dedup investigation):
a pair counts only if it is BOTH visually near-identical (pHash Hamming <= --hash)
AND close in capture sequence (gap <= --seq). Visual-only matching merges structural
lookalikes (two different circular outlets, two clean-hull patches); the sequence
constraint rejects those. Comparisons are within capture day only -- a cross-day
"duplicate" is a different dive and cannot be an instance leak.

  python find_duplicates.py                 # writes data/duplicate_groups.json
  python find_duplicates.py --hash 8 --seq 4 --dry-run

Idempotent; re-run after labelling more frames. Reads the manifest (labelled
frames only -- those are the ones that get split).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

import config as C

SEQ_RE = re.compile(r"P(\w)(\d{2})(\d{4})")
OUT = C.DATA_DIR / "duplicate_groups.json"


def phash(path, hs=8, hf=4):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = cv2.resize(g, (hs * hf, hs * hf), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:hs, :hs].flatten()
    return low > np.median(low[1:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", type=int, default=10, help="max pHash Hamming distance")
    ap.add_argument("--seq", type=int, default=6, help="max capture-sequence gap")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = ap.parse_args()

    with open(C.MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))

    recs = []
    for r in rows:
        stem = Path(r["image_path"]).stem
        m = SEQ_RE.search(stem)
        if not m:
            continue
        h = phash(r["image_path"])
        if h is None:
            print(f"  ! unreadable, skipping: {stem}")
            continue
        recs.append({"stem": stem, "day": r["group"], "seq": int(m.group(3)), "hash": h})
    print(f"hashed {len(recs)} labelled frames")

    # union-find over within-day pairs meeting BOTH criteria
    parent = list(range(len(recs)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    by_day: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        by_day.setdefault(r["day"], []).append(i)

    n_pairs = 0
    for idxs in by_day.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ra, rb = recs[idxs[a]], recs[idxs[b]]
                if abs(ra["seq"] - rb["seq"]) > args.seq:
                    continue
                if int(np.count_nonzero(ra["hash"] != rb["hash"])) <= args.hash:
                    parent[find(idxs[a])] = find(idxs[b])
                    n_pairs += 1

    clusters: dict[int, list[str]] = {}
    for i in range(len(recs)):
        clusters.setdefault(find(i), []).append(recs[i]["stem"])
    multi = [sorted(v) for v in clusters.values() if len(v) > 1]

    entangled = sum(len(c) for c in multi)
    print(f"\n{n_pairs} near-dup pair(s) -> {len(multi)} multi-frame cluster(s), "
          f"{entangled} frame(s) pinned to train")
    for c in multi:
        print(f"  cluster ({len(c)}): {', '.join(s.split('-', 1)[-1] for s in c)}")

    if args.dry_run:
        print("\nDRY RUN -- nothing written")
        return
    OUT.write_text(json.dumps(multi, indent=2))
    print(f"\nwrote {OUT}  ({len(multi)} clusters)")


if __name__ == "__main__":
    main()
