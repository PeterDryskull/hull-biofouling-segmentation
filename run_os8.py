"""Overnight 512/os=8 confirmation: does os=8 beat the 512/os16 baseline, at 5-fold
means rather than the noisy single folds?

RGB-raw + LAB-raw x 5 stratified holdout-split folds = 10 runs @ 512 / os=8 / bs6 /
150 ep (~5-7 h). Paired against the 512/os16 ablation (same arms/folds) to average
out the single-fold val-selection noise that made the fold-0 proofs inconclusive.
A "resolution variant" track -- NOT new rows in the 512/os16 ablation table.

Fold-major order (complete paired arm sets per finished fold). Resumable (skips any
run whose log ends in a TEST line). Each run's best_<tag>.pt + log -> data/ablation_os8/,
summary.csv refreshes after each; redundant last_*.pt pruned.

    ./.venv/Scripts/python.exe -u run_os8.py        # leave running
    tail -f data/ablation_os8/master.log
"""
from __future__ import annotations

import csv
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "ablation_os8"
OUT.mkdir(parents=True, exist_ok=True)
MASTER = OUT / "master.log"
SUMMARY = OUT / "summary.csv"

EPOCHS = 150
KFOLDS = 5
ARMS = ["LAB", "RGB"]                                 # raw arms only (the top two)
BASELINE = {"LAB-raw": "0.633 ± .025", "RGB-raw": "0.641 ± .043"}   # 512/os16 ablation means

TEST_RE = re.compile(r"TEST \([^)]*fold (\d+), ep (\d+)\)\s+MACRO_IoU ([\d.]+)\s+ship_IoU ([\d.]+)")
TRAIN_RE = re.compile(r"TRAIN \([^)]*fold (\d+)\)\s+MACRO_IoU ([\d.]+)")


def tag_of(cs, fold):
    return f"_{cs}r_os8_512_f{fold}"


def logpath(cs, fold):
    return OUT / f"{tag_of(cs, fold).lstrip('_')}.log"


def log_master(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a") as f:
        f.write(line + "\n")


def is_done(p):
    return p.exists() and "TEST (" in p.read_text(errors="ignore")


def parse(cs, fold):
    p = logpath(cs, fold)
    if not p.exists():
        return None
    t = p.read_text(errors="ignore")
    m = TEST_RE.search(t)
    if not m:
        return None
    _, ep, macro, ship = m.groups()
    tm = TRAIN_RE.search(t)
    return {"arm": f"{cs}-raw", "fold": fold, "best_ep": int(ep), "macro_iou": float(macro),
            "ship_iou": float(ship), "train_macro_iou": float(tm.group(2)) if tm else ""}


def write_summary(total):
    rows = [r for fold in range(KFOLDS) for cs in ARMS if (r := parse(cs, fold))]
    with open(SUMMARY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "fold", "best_ep", "macro_iou",
                                          "ship_iou", "train_macro_iou"])
        w.writeheader()
        w.writerows(rows)
    log_master(f"wrote {SUMMARY.relative_to(ROOT)} ({len(rows)}/{total})")
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r["macro_iou"])
    log_master("=== os8/512 macro IoU (mean +- sd) vs 512/os16 baseline ===")
    for arm in ("LAB-raw", "RGB-raw"):
        v = by.get(arm, [])
        if v:
            sd = st.stdev(v) if len(v) > 1 else 0.0
            log_master(f"  {arm:8s}  os8 {st.mean(v):.3f} +- {sd:.3f} (n={len(v)})  "
                       f"|  os16 baseline {BASELINE[arm]}")


def main():
    runs = [(cs, fold) for fold in range(KFOLDS) for cs in ARMS]
    total = len(runs)
    log_master(f"=== os8/512 confirmation: {total} runs, {EPOCHS} ep, bs6 ===")
    t0 = time.time()
    for i, (cs, fold) in enumerate(runs, 1):
        tag = tag_of(cs, fold)
        p = logpath(cs, fold)
        if is_done(p):
            log_master(f"[{i:2d}/{total}] SKIP {tag} (already complete)")
            continue
        cmd = [sys.executable, "-u", "train.py", "--stratified", "--kfolds", str(KFOLDS),
               "--holdout-split", "--fold", str(fold), "--colour-space", cs, "--raw",
               "--output-stride", "8", "--crop-size", "512", "--batch-size", "6",
               "--epochs", str(EPOCHS), "--outdir", str(OUT), "--tag", tag]
        log_master(f"[{i:2d}/{total}] START {tag}")
        r0 = time.time()
        with open(p, "w") as lf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
        log_master(f"[{i:2d}/{total}] {status} {tag} in {(time.time()-r0)/60:.1f} min")
        if proc.returncode == 0:
            (OUT / f"last{tag}.pt").unlink(missing_ok=True)
        write_summary(total)
    log_master(f"=== done in {(time.time()-t0)/3600:.1f} h ===")


if __name__ == "__main__":
    main()
