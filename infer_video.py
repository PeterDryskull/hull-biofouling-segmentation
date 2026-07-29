"""Run two arms over a video and write an original | arm A | arm B comparison MP4.

Qualitative only -- there are no labels for this footage, so nothing here is a
measurement. It shows what the model does on unseen video, which the test-set
numbers cannot: temporal consistency, behaviour on frames unlike anything in the
496, and whether coverage% is stable enough to be read off a moving camera.

  ! Both arms are held in memory at once, so their settings CANNOT come from the
    global config -- restore_config() mutates it in place and the second load
    would silently reconfigure the first. Each arm's colour space, norm stats and
    thresholds are captured into a dict at load time and passed explicitly.

  ! The frames are drawn on the ORIGINAL BGR, not each arm's input encoding, so
    the eye compares masks rather than two differently-coloured backgrounds.

  ! 1920x1440 is 4:3, the same as the 640x480 training frames, so the 512x512
    resize applies the identical 1.33x vertical squash the models trained under.

    python infer_video.py --limit 600                     # quick look, one video
    python infer_video.py --videos GH012467.MP4
    python infer_video.py                                 # every video, every frame
"""
from __future__ import annotations

import os
import sys

# ! GoPro MP4s interleave a GPMD telemetry stream alongside video+audio, and
#   OpenCV's ffmpeg reader aborts after 4096 packet-read attempts -- decode stops
#   dead ~15 frames in. THE FAILURE IS SILENT: you get a valid 15-frame MP4 and
#   plausible-looking coverage stats, so check the frame count, not just that it
#   wrote. (run_video prints DECODE TRUNCATED as a backstop.)
#
#   Raising the limit needs the variable set BEFORE the process starts: the
#   videoio DLL reads its CRT copy of the environment, which is snapshotted at
#   CRT init, so neither os.environ nor SetEnvironmentVariableW reaches it from
#   inside a running interpreter (both were tried, both failed). Relaunch once
#   with the variable in place; its own presence is the recursion guard.
#   Relaunch, not os.execve: on Windows execve replaces the process, the parent
#   exits immediately, and the calling shell loses the child's output entirely.
_ATTEMPTS = "1000000"
if os.environ.get("OPENCV_FFMPEG_READ_ATTEMPTS") != _ATTEMPTS:
    import subprocess
    os.environ["OPENCV_FFMPEG_READ_ATTEMPTS"] = _ATTEMPTS
    sys.exit(subprocess.run([sys.executable, "-u", *sys.argv],
                            env=os.environ).returncode)

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint
from preprocess import preprocess_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ABLATION = C.DATA_DIR / "ablation"
SRC = Path(r"C:\Users\Peter\Downloads\Rec hull fouling videos")
CELL = (640, 480)          # display cell (w, h); source 1920x1440 is the same 4:3
MED_WIN = 30               # ~1 s rolling median on the coverage readout
SKIP_FRAMES = 30           # on a decode failure, jump this far and retry
SKIP_TRIES = 200           # ...at most this many times before giving up
AGREE = "agreement"        # sentinel cell: how many arms call each pixel macro
HEAT = ":prob"             # suffix on an arm name -> that arm's probability pane

# Probability bands for the heatmap pane. NOT a linear 0.2-0.5 ramp: the macro
# sigmoid is bimodal (background below ~0.0003, confident macro above ~0.94), so
# a narrow high ramp renders empty. These are the thresholds one would actually
# consider -- 0.03 is where the 2026-07-17 sweep found fringe recovery -- so the
# pane reads as "what would moving the threshold buy me".
PROB_BANDS = [(0.03, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)]
# Perceptually ordered, and legible under colour-vision deficiency -- unlike the
# red/green ramp, which also collides with lime already meaning "macro".
BAND_BGR = [tuple(int(v) for v in c) for c in
            cv2.applyColorMap(np.array([[40, 95, 150, 200, 245]], np.uint8),
                              cv2.COLORMAP_INFERNO)[0]]


def load_arm(arm: str, fold: int) -> dict:
    """Load one arm and CAPTURE its settings -- config is not trusted afterwards."""
    model, ck = load_checkpoint(ABLATION / f"best_{arm}_f{fold}.pt", DEVICE)
    return {
        "name": arm, "model": model, "epoch": ck.get("epoch"),
        "mean": np.array(C.NORM_MEAN, np.float32),
        "std": np.array(C.NORM_STD, np.float32),
        "colour_space": C.COLOUR_SPACE, "preprocess": C.PREPROCESS,
        "chroma_norm": C.CHROMA_NORM,
        "thr_ship": C.SHIP_THRESHOLD, "thr_macro": C.MACRO_THRESHOLD,
        "size": C.CROP_SIZE,
    }


@torch.no_grad()
def predict(arm: dict, frames_rgb: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """-> (prob_ship, prob_macro) float arrays [B, S, S] at the model's input size."""
    S = arm["size"]
    xs = []
    for rgb in frames_rgb:
        proc = preprocess_image(rgb, preprocess=arm["preprocess"],
                                colour_space=arm["colour_space"],
                                chroma_norm=arm["chroma_norm"])
        x = cv2.resize(proc, (S, S)).astype(np.float32) / 255.0
        xs.append((x - arm["mean"]) / arm["std"])
    t = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2)).float().to(DEVICE)
    with torch.amp.autocast(DEVICE):
        prob = torch.sigmoid(arm["model"](t).float())
    # Probabilities, not masks: the heatmap pane needs the sub-threshold mass
    # that thresholding throws away -- that mass IS the finding out-of-domain.
    return prob[:, C.SHIP_CH].cpu().numpy(), prob[:, C.MACRO_CH].cpu().numpy()


def draw(bgr: np.ndarray, ship=None, macro=None, text: str = "") -> np.ndarray:
    """Ship then macro (macro on top, so the [1,1] overlap stays visible) + caption."""
    out = bgr.copy()
    for m, key in ((ship, "ship"), (macro, "macro")):
        if m is not None and m.any():
            out[m] = (0.5 * np.array(C.VIZ_COLORS[key]) + 0.5 * out[m]).astype(np.uint8)
    return label(out, text)


def label(img: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return img
    h = max(22, img.shape[0] // 16)
    fs = img.shape[1] / 1050.0
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, text, (7, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_heatmap(bgr: np.ndarray, prob: np.ndarray, ship: np.ndarray,
                 arm_name: str, thr: float) -> np.ndarray:
    """Banded macro probability. Pixels below the lowest band stay unpainted, so
    the photograph shows through and the bands read as 'what the threshold hides'."""
    out = bgr.copy()
    for (lo, hi), col in zip(PROB_BANDS, BAND_BGR):
        m = (prob >= lo) & (prob < hi)
        if m.any():
            out[m] = (0.65 * np.array(col) + 0.35 * out[m]).astype(np.uint8)
    n_ship = max(int(ship.sum()), 1)
    hidden = 100.0 * float(((prob >= PROB_BANDS[0][0]) & (prob < thr) & ship).sum()) / n_ship
    shown = 100.0 * float(((prob >= thr) & ship).sum()) / n_ship
    return label(out, f"{arm_name} prob   kept >={thr:g}: {shown:4.1f}%   "
                      f"cut <{thr:g}: {hidden:4.1f}%")


def draw_agreement(bgr: np.ndarray, votes: np.ndarray, n: int) -> np.ndarray:
    """Vote count per pixel -> colour ramp. Disagreement between arms IS the signal:
    where the arms diverge, no single arm's IoU can be taken at face value."""
    out = bgr.copy()
    hit = votes > 0
    if hit.any():
        ramp = cv2.applyColorMap((votes * (255 // max(n, 1))).astype(np.uint8),
                                 cv2.COLORMAP_TURBO)
        out[hit] = (0.6 * ramp[hit] + 0.4 * out[hit]).astype(np.uint8)
    # Report the majority fraction too: with one dissenting arm, "unanimous 0%"
    # reads as total disagreement when the other five may agree almost exactly.
    called = max(int(hit.sum()), 1)
    maj = (n + 1) // 2
    return label(out, f"agreement   >={maj} arms {100*float((votes>=maj).sum())/called:3.0f}%"
                      f"   all {n} {100*float((votes==n).sum())/called:3.0f}%  of called px")


def legend(width: int, height: int = 52, agreement: bool = False,
           heat: bool = False) -> np.ndarray:
    """Colour key strip. Without it the overlay is unreadable to anyone but us."""
    bar = np.zeros((height, width, 3), np.uint8)
    x, y = 14, height // 2
    for key, text in (("ship", "ship-presence (hull behind pixel, incl. under fouling)"),
                      ("macro", "macrofouling")):
        cv2.rectangle(bar, (x, y - 11), (x + 26, y + 11), C.VIZ_COLORS[key], -1)
        cv2.putText(bar, text, (x + 34, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (235, 235, 235), 1, cv2.LINE_AA)
        x += 34 + int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]) + 40
    note = ("both = fouling on hull   unshaded = open water   "
            "cover % = |macro & ship| / |ship|")
    if agreement:
        note += "   |   agreement pane: blue = 1 arm .. red = all 6 agree"
    cv2.putText(bar, note, (x, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (170, 170, 170), 1, cv2.LINE_AA)
    if heat:
        x = int(cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]) + x + 46
        cv2.putText(bar, "macro prob:", (x, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (235, 235, 235), 1, cv2.LINE_AA)
        x += 92
        for (lo, _), col in zip(PROB_BANDS, BAND_BGR):
            cv2.rectangle(bar, (x, y - 11), (x + 30, y + 11), col, -1)
            cv2.putText(bar, f"{lo:g}", (x - 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (200, 200, 200), 1, cv2.LINE_AA)
            x += 30
        cv2.putText(bar, "1.0", (x - 6, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (200, 200, 200), 1, cv2.LINE_AA)
    return bar


def coverage(ship: np.ndarray, macro: np.ndarray) -> float:
    s = int(ship.sum())
    return 100.0 * float((ship & macro).sum()) / s if s else 0.0


def run_video(path: Path, arms: list[dict], out_dir: Path, stride: int,
              limit: int | None, batch: int, start: int, layout, cell,
              suffix: str = "") -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        total = max(total - start, 0)
    n_out = (min(total, limit) if limit else total) // stride
    w, h = cell
    cols, nrows = max(len(r) for r in layout), len(layout)
    out_path = out_dir / (f"{path.stem}_pred{suffix}.mp4" if not start
                          else f"{path.stem}_pred{suffix}_from{start}.mp4")
    key = legend(w * cols, agreement=any(AGREE in r for r in layout),
                 heat=any(HEAT in c for r in layout for c in r))
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                         fps / stride, (w * cols, h * nrows + key.shape[0]))
    if not vw.isOpened():
        print(f"  ! could not open writer for {out_path}"); cap.release(); return

    med = {a["name"]: deque(maxlen=MED_WIN) for a in arms}
    cov_all = {a["name"]: [] for a in arms}
    buf_rgb, buf_bgr, done, t0 = [], [], 0, time.time()
    idx = -1

    n_all, skipped, fails = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # A corrupt region used to end the video: GH012396 stopped at 566 of
            # 3839 frames. Seek past it and carry on -- losing a second of footage
            # beats losing 85% of the file. Give up only after repeated failures.
            # Seek from our OWN index, not CAP_PROP_POS_FRAMES: after a failed
            # read that property can go stale, so the bound never trips and the
            # retry loop spins uselessly (observed: 6000 "skipped" frames on a
            # 3839-frame file).
            target = idx + 1 + SKIP_FRAMES
            if fails < SKIP_TRIES and target < n_all:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                idx = target - 1
                skipped += SKIP_FRAMES
                fails += 1
                continue
            break
        fails = 0
        idx += 1
        if limit and idx >= limit:
            break
        if idx % stride:
            continue
        buf_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        buf_bgr.append(cv2.resize(frame, cell))

        if len(buf_rgb) < batch:
            continue
        done += flush(buf_rgb, buf_bgr, arms, vw, med, cov_all, key, layout, cell)
        buf_rgb, buf_bgr = [], []
        if done % (batch * 20) == 0:
            el = time.time() - t0
            print(f"    {done}/{n_out} frames  {done/max(el,1e-9):.1f} fps  "
                  f"eta {(n_out-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min", flush=True)

    if buf_rgb:
        done += flush(buf_rgb, buf_bgr, arms, vw, med, cov_all, key, layout, cell)
    cap.release(); vw.release()

    el = time.time() - t0
    print(f"  wrote {out_path.name}  ({done} frames, {el/60:.1f} min)")
    if skipped:
        print(f"    (skipped {skipped} corrupt frames to keep decoding)")
    # Count only frames actually WRITTEN. Counting skipped ones toward
    # completeness would let the skip-recovery path silence the very warning
    # that exists to catch this -- exactly the failure it was added to surface.
    if done < 0.95 * n_out:      # truncated decode is silent -- make it loud
        print(f"  ! DECODE TRUNCATED: {done} of {n_out} expected frames. "
              f"Check OPENCV_FFMPEG_READ_ATTEMPTS, or the file may be corrupt.")
    for a in arms:
        v = np.array(cov_all[a["name"]])
        print(f"    {a['name']:>5s}  coverage%  median {np.median(v):5.2f}  "
              f"mean {v.mean():5.2f}  p90 {np.percentile(v,90):5.2f}  "
              f"max {v.max():5.2f}   frames with macro: "
              f"{100*float((v>0).mean()):.0f}%")


def flush(buf_rgb, buf_bgr, arms, vw, med, cov_all, key, layout, cell) -> int:
    preds = {}
    for a in arms:
        ship, macro = predict(a, buf_rgb)
        preds[a["name"]] = (ship, macro)

    for i, bgr in enumerate(buf_bgr):
        panes = {"original": draw(bgr, text="original")}
        votes = None
        for a in arms:
            p_ship, p_macro = preds[a["name"]][0][i], preds[a["name"]][1][i]
            ship, macro = p_ship > a["thr_ship"], p_macro > a["thr_macro"]
            c = coverage(ship, macro)
            med[a["name"]].append(c)
            cov_all[a["name"]].append(c)
            s = cv2.resize(ship.astype(np.uint8), cell, interpolation=cv2.INTER_NEAREST).astype(bool)
            m = cv2.resize(macro.astype(np.uint8), cell, interpolation=cv2.INTER_NEAREST).astype(bool)
            votes = m.astype(np.uint8) if votes is None else votes + m
            panes[a["name"]] = draw(bgr, s, m,
                                    f"{a['name']}  cover {c:5.1f}%  "
                                    f"(1s med {np.median(med[a['name']]):5.1f}%)")
            hm = f"{a['name']}{HEAT}"
            if any(hm in row for row in layout):
                pr = cv2.resize(p_macro, cell, interpolation=cv2.INTER_LINEAR)
                panes[hm] = draw_heatmap(bgr, pr, s, a["name"], a["thr_macro"])
        if any(AGREE in row for row in layout):
            panes[AGREE] = draw_agreement(bgr, votes, len(arms))

        blank = np.zeros_like(bgr)
        rows = [np.hstack([panes.get(n, blank) for n in row]) for row in layout]
        vw.write(np.vstack(rows + [key]))
    return len(buf_bgr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["LABr", "RGBr"])
    ap.add_argument("--fold", type=int, default=2)
    ap.add_argument("--videos", nargs="+", default=None, help="filenames; default all")
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=None, help="default: <src>/predictions")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--limit", type=int, default=None, help="stop after N source frames")
    ap.add_argument("--start", type=int, default=0, help="skip N source frames first")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grid", action="store_true",
                    help="2x4: original + 3 corrected arms / agreement + 3 raw arms, "
                         "colour spaces aligned in columns")
    ap.add_argument("--cell-width", type=int, default=None,
                    help="display cell width (height follows 4:3); default 640, 480 in --grid")
    ap.add_argument("--heatmap", action="store_true",
                    help="add a banded macro-probability pane per arm")
    ap.add_argument("--suffix", default="", help="appended to the output filename")
    args = ap.parse_args()

    if args.grid:
        # Columns align colour space, rows align correction: the correction effect
        # reads vertically, the colour-space effect horizontally.
        args.arms = ["HSVc", "LABc", "RGBc", "HSVr", "LABr", "RGBr"]
        layout = [["original", "HSVc", "LABc", "RGBc"],
                  [AGREE, "HSVr", "LABr", "RGBr"]]
    elif args.heatmap:
        layout = [["original", *(x for a in args.arms for x in (a, a + HEAT))]]
    else:
        layout = [["original", *args.arms]]
    cw = args.cell_width or (480 if args.grid else 640)
    cell = (cw, int(round(cw * 3 / 4)))

    src = Path(args.src)
    out_dir = Path(args.out) if args.out else src / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = [load_arm(a, args.fold) for a in args.arms]
    print(f"arms: " + ", ".join(f"{a['name']} (fold {args.fold}, ep {a['epoch']}, "
                                f"{a['colour_space']}"
                                f"{'' if a['preprocess'] else '-raw'}, thr "
                                f"{a['thr_macro']})" for a in arms))
    print("! qualitative only -- this footage is unlabelled, so no number here is a score")
    print(f"  layout {[list(r) for r in layout]}  cell {cell}\n")

    vids = ([src / v for v in args.videos] if args.videos
            else sorted(src.glob("*.MP4")))
    for i, p in enumerate(vids, 1):
        print(f"[{i}/{len(vids)}] {p.name}")
        run_video(p, arms, out_dir, args.stride, args.limit, args.batch, args.start,
                  layout, cell, args.suffix)


if __name__ == "__main__":
    main()
