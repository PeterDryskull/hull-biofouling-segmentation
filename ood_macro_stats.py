r"""Count how often each arm predicts macrofouling on an unlabelled video.

Stats only: no compositing, no video written. That is the whole point -- the
rendering and H.264 encoding are what make infer_video.py slow, and none of it
is needed to count frames.

  ! Qualitative footage. There are no labels, so a high or low count here is NOT
    an accuracy figure. What it measures is DISAGREEMENT between arms that the
    in-domain test set scores as equivalent -- which is the finding.

Two counts per arm, because they answer different questions:

  any-macro   frames with at least one macro pixel anywhere.
  on-hull     frames where |macro AND ship| > 0, i.e. coverage > 0. This is the
              definition infer_video.py's console readout used.

They differ exactly on frames where the only macro predicted is off-hull
(overhang) -- the case the amodal design exists to handle -- so a gap between
the columns is itself informative.

Arm loading and preprocessing are imported from infer_video, not reimplemented,
so these numbers describe the same models that produced the prediction videos.

    python ood_macro_stats.py                                   # GH012433, 3 raw arms
    python ood_macro_stats.py --video GH012467.MP4 --stride 5
"""
from __future__ import annotations

import os
import sys

# Must match infer_video's sentinel exactly: with the variable already set to
# this value its module-level guard is satisfied and it will not relaunch a
# second interpreter underneath us. (See the long note in infer_video.py -- the
# videoio DLL snapshots the environment at CRT init, so it cannot be set later.)
_ATTEMPTS = "1000000"
if os.environ.get("OPENCV_FFMPEG_READ_ATTEMPTS") != _ATTEMPTS:
    import subprocess
    os.environ["OPENCV_FFMPEG_READ_ATTEMPTS"] = _ATTEMPTS
    sys.exit(subprocess.run([sys.executable, "-u", *sys.argv], env=os.environ).returncode)

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import config as C
from infer_video import SKIP_FRAMES, SKIP_TRIES, SRC, load_arm, predict

OUT = C.DATA_DIR / "ood"


def run(path: Path, arms: list[dict], stride: int, batch: int, limit: int | None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"could not open {path}")
    n_all = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"{path.name}: {n_all} frames metadata, {fps:.2f} fps, "
          f"{n_all / fps / 60:.2f} min, stride {stride}")

    stats = {a["name"]: {"cov": [], "any": 0, "hull": 0} for a in arms}
    buf, done, skipped, fails, idx, t0 = [], 0, 0, 0, -1, time.time()

    def flush(frames):
        nonlocal done
        for a in arms:
            p_ship, p_macro = predict(a, frames)
            ship = p_ship > a["thr_ship"]
            macro = p_macro > a["thr_macro"]
            inter = ship & macro
            s = ship.reshape(len(frames), -1).sum(1)
            i = inter.reshape(len(frames), -1).sum(1)
            cov = np.where(s > 0, 100.0 * i / np.maximum(s, 1), 0.0)
            stats[a["name"]]["cov"].extend(cov.tolist())
            stats[a["name"]]["any"] += int((macro.reshape(len(frames), -1).sum(1) > 0).sum())
            stats[a["name"]]["hull"] += int((i > 0).sum())
        done += len(frames)

    while True:
        ok, frame = cap.read()
        if not ok:
            # Corrupt region: seek past it rather than lose the rest of the file.
            target = idx + 1 + SKIP_FRAMES
            if fails < SKIP_TRIES and target < n_all:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                idx, skipped, fails = target - 1, skipped + SKIP_FRAMES, fails + 1
                continue
            break
        fails = 0
        idx += 1
        if limit and idx >= limit:
            break
        if idx % stride:
            continue
        buf.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(buf) < batch:
            continue
        flush(buf); buf = []
        if done % (batch * 25) == 0:
            el = time.time() - t0
            n_out = (min(n_all, limit) if limit else n_all) // stride
            print(f"  {done}/{n_out}  {done / max(el, 1e-9):.1f} fps  "
                  f"eta {(n_out - done) / max(done / max(el, 1e-9), 1e-9) / 60:.1f} min",
                  flush=True)
    if buf:
        flush(buf)
    cap.release()
    return stats, done, skipped, n_all, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default="GH012433.MP4")
    ap.add_argument("--arms", nargs="+", default=["RGBr", "HSVr", "LABr"])
    ap.add_argument("--fold", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    arms = [load_arm(a, args.fold) for a in args.arms]
    print("arms: " + ", ".join(
        f"{a['name']} (fold {args.fold}, ep {a['epoch']}, {a['colour_space']}"
        f"{'' if a['preprocess'] else ' raw'}, thr_macro {a['thr_macro']})" for a in arms))

    stats, done, skipped, n_all, el = run(
        Path(args.video) if Path(args.video).is_absolute() else SRC / args.video,
        arms, args.stride, args.batch, args.limit)

    # Expected count must honour --limit, or a short test run always "fails"
    # and the warning stops meaning anything on the run that matters.
    expected = (min(n_all, args.limit) if args.limit else n_all) // args.stride
    print(f"\nframes scored {done}   (metadata {n_all}, skipped {skipped}, {el / 60:.1f} min)")
    if done < 0.95 * expected:
        print(f"! DECODE TRUNCATED -- {done} of ~{expected} expected")

    hdr = f"\n{'arm':>6}  {'any-macro':>18}  {'on-hull (cov>0)':>18}  {'median cov%':>11}  {'mean cov%':>9}"
    print(hdr + "\n" + "-" * (len(hdr) - 1))
    rows = []
    for a in arms:
        s = stats[a["name"]]
        cov = np.array(s["cov"])
        print(f"{a['name']:>6}  {s['any']:>7} / {done}  ({100 * s['any'] / done:4.1f}%)"
              f"  {s['hull']:>7} / {done}  ({100 * s['hull'] / done:4.1f}%)"
              f"  {np.median(cov):>11.2f}  {cov.mean():>9.2f}")
        rows.append({"video": Path(args.video).stem, "arm": a["name"], "fold": args.fold,
                     "frames_scored": done, "frames_any_macro": s["any"],
                     "frames_macro_on_hull": s["hull"],
                     "median_cover_pct": round(float(np.median(cov)), 3),
                     "mean_cover_pct": round(float(cov.mean()), 3),
                     "max_cover_pct": round(float(cov.max()), 3)})

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{Path(args.video).stem}_macro_frames.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
