"""Overnight ablation runner: colour space x illumination correction.

Six arms -- {LAB, HSV, RGB} x {corrected, raw} -- across a 5-fold LOF/part
stratified split with the held-out fold split val/test (80/10/10, --holdout-split),
250 epochs each = 30 runs (~11 h on the 4080). This is a SECOND stratified track
result; it is NOT comparable to the day-grouped LOGO numbers.

Each run is a fresh `train.py` subprocess: clean CUDA state, arm set purely via CLI
(--colour-space / --raw), so config.py is never edited. NORM stats + pos_weight are
recomputed on each run's train split, so inputs and stats always match the arm.

Design choices:
  * fold-major order -- an interruption still leaves COMPLETE paired arm sets for
    the folds already done (better for the paired A/B than all-folds-of-one-arm).
  * resumable -- a run whose log already ends in a TEST line is skipped, so simply
    re-launching continues where it stopped.
  * self-contained -- EVERYTHING for the ablation lands in data/ablation/: each run's
    best_<tag>.pt checkpoint + panels/curve (train.py --outdir), its <tag>.log, the
    master.log timeline, and the parsed summary.csv. The redundant last_<tag>.pt is
    pruned after each run (we report best-val->test only).

Launch (project root, venv python), leave it running:
    ./.venv/Scripts/python.exe -u run_ablation.py
Watch:
    tail -f data/ablation/master.log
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
OUT = ROOT / "data" / "ablation"
OUT.mkdir(parents=True, exist_ok=True)
MASTER = OUT / "master.log"
SUMMARY = OUT / "summary.csv"

EPOCHS = 250
KFOLDS = 5
# (colour_space, raw?) -- corrected arms first, then raw. Order within a fold only
# affects which partial results exist on interruption, not the totals.
ARMS = [
    ("LAB", False), ("HSV", False), ("RGB", False),
    ("LAB", True), ("HSV", True), ("RGB", True),
]
ARM_ORDER = [f"{cs}-{'raw' if raw else 'corr'}" for cs, raw in ARMS]

TEST_RE = re.compile(
    r"TEST \([^)]*fold (\d+), ep (\d+)\)\s+MACRO_IoU ([\d.]+)\s+ship_IoU ([\d.]+)\s+"
    r"cov_MAE amodal ([\d.]+)\s+naive ([\d.]+)"
)
TRAIN_RE = re.compile(
    r"TRAIN \([^)]*fold (\d+)\)\s+MACRO_IoU ([\d.]+)\s+ship_IoU ([\d.]+)"
)


def tag_of(cs: str, raw: bool, fold: int) -> str:
    return f"_{cs}{'r' if raw else 'c'}_f{fold}"


def logpath_of(cs: str, raw: bool, fold: int) -> Path:
    return OUT / f"{tag_of(cs, raw, fold).lstrip('_')}.log"


def log_master(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(MASTER, "a") as f:
        f.write(line + "\n")


def is_done(path: Path) -> bool:
    return path.exists() and "TEST (" in path.read_text(errors="ignore")


def parse_result(cs: str, raw: bool, fold: int) -> dict | None:
    path = logpath_of(cs, raw, fold)
    if not path.exists():
        return None
    text = path.read_text(errors="ignore")
    m = TEST_RE.search(text)
    if not m:
        return None
    _, ep, macro, ship, amodal, naive = m.groups()
    tm = TRAIN_RE.search(text)
    return {
        "arm": f"{cs}-{'raw' if raw else 'corr'}", "colour_space": cs,
        "raw": int(raw), "fold": fold, "best_ep": int(ep),
        "macro_iou": float(macro), "ship_iou": float(ship),
        "cov_amodal": float(amodal), "cov_naive": float(naive),
        "train_macro_iou": float(tm.group(2)) if tm else "",
        "train_ship_iou": float(tm.group(3)) if tm else "",
    }


def write_summary(total: int) -> None:
    rows = [r for fold in range(KFOLDS) for cs, raw in ARMS
            if (r := parse_result(cs, raw, fold))]
    with open(SUMMARY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "colour_space", "raw", "fold",
                                          "best_ep", "macro_iou", "ship_iou",
                                          "cov_amodal", "cov_naive",
                                          "train_macro_iou", "train_ship_iou"])
        w.writeheader()
        w.writerows(rows)
    log_master(f"wrote {SUMMARY.relative_to(ROOT)} ({len(rows)}/{total} runs parsed)")

    test_by_arm: dict[str, list[float]] = {}
    train_by_arm: dict[str, list[float]] = {}
    for r in rows:
        test_by_arm.setdefault(r["arm"], []).append(r["macro_iou"])
        if isinstance(r["train_macro_iou"], float):
            train_by_arm.setdefault(r["arm"], []).append(r["train_macro_iou"])
    log_master("=== per-arm macro IoU: TEST (mean +- sd) | TRAIN (mean, fit) ===")
    for arm in ARM_ORDER:
        te = test_by_arm.get(arm, [])
        tr = train_by_arm.get(arm, [])
        if te:
            sd = st.stdev(te) if len(te) > 1 else 0.0
            tr_str = f"train {st.mean(tr):.3f}" if tr else "train n/a"
            log_master(f"  {arm:9s}  test {st.mean(te):.3f} +- {sd:.3f}  |  {tr_str}  (n={len(te)})")


def main() -> None:
    runs = [(cs, raw, fold) for fold in range(KFOLDS) for cs, raw in ARMS]
    total = len(runs)
    log_master(f"=== ablation start: {total} runs, {EPOCHS} epochs, "
               f"k={KFOLDS} holdout-split ===")
    t0 = time.time()
    for i, (cs, raw, fold) in enumerate(runs, 1):
        tag = tag_of(cs, raw, fold)
        path = logpath_of(cs, raw, fold)
        if is_done(path):
            log_master(f"[{i:2d}/{total}] SKIP {tag} (already complete)")
            continue
        cmd = [sys.executable, "-u", "train.py", "--stratified",
               "--kfolds", str(KFOLDS), "--holdout-split", "--fold", str(fold),
               "--epochs", str(EPOCHS), "--colour-space", cs, "--tag", tag,
               "--outdir", str(OUT)]
        if raw:
            cmd.append("--raw")
        log_master(f"[{i:2d}/{total}] START {tag}")
        r0 = time.time()
        with open(path, "w") as lf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - r0) / 60
        status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
        log_master(f"[{i:2d}/{total}] {status} {tag} in {dt:.1f} min")
        if proc.returncode == 0:
            (OUT / f"last{tag}.pt").unlink(missing_ok=True)   # keep best only
        write_summary(total)          # refresh after every run so partials are usable

    log_master(f"=== ablation done in {(time.time() - t0) / 3600:.1f} h ===")


if __name__ == "__main__":
    main()
