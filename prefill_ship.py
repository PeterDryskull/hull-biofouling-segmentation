"""Model-assisted pre-annotation: push the predicted SHIP mask into Label Studio.

Runs a checkpoint over the UNLABELLED tasks in the LS project and writes the
predicted ship silhouette back as a Label Studio **prediction** (not an
annotation), so it appears in the labelling UI as an editable starting point.

SHIP ONLY BY DEFAULT -- and that is the point. The model is trained on both
channels (it is one 2-channel multi-label network), but only the ship head is
trustworthy enough to pre-annotate with: ship IoU ~0.96 vs macro ~0.46. Ship is
also the expensive channel to paint by hand, so this is where the time is saved.
A macro pre-fill would cost more in deleting plausible-looking false positives
than it saves, and macro GT is what the headline coverage number rests on.
`--with-macro` exists for experiments; leave it off for production labelling.

WHY PREDICTIONS AND NOT ANNOTATIONS -- this is the whole safety argument:

  `export_masks.py` reads `task_completion` (submitted annotations) ONLY. A row in
  the `prediction` table is invisible to it. So nothing produced here can reach the
  training set until a human has opened the task, checked the masks and pressed
  Submit. The human-in-the-loop is structural, not a convention someone remembers.

  It also leaves an audit trail: the DB permanently records which masks originated
  from a model, so a future ship-IoU evaluation can exclude them if needed.

  ! If model output were ever accepted unreviewed, ship IoU would be scoring the
    model against its own predictions and would climb toward 1.0 while meaning
    nothing -- the same class of error as the 2026-06-15 "fake 0.44" (metric gated
    by the ignore band) and the 2026-07-20 retracted 0.313 (selection on the
    reported set). REVIEW EVERY PRE-ANNOTATION.

Precision beats recall here. A missed region is obvious and you paint it; a
plausible-looking spurious region might get accepted and quietly corrupt GT. So
the thresholds are exposed -- raise them to make the model propose less.

    python prefill_ship.py --dry-run              # counts + self-test, writes nothing
    python prefill_ship.py                        # pre-annotate ship on all unlabelled
    python prefill_ship.py --limit 20             # try a handful first
    python prefill_ship.py --ship-thr 0.6         # bias the silhouette conservative
    python prefill_ship.py --with-macro           # ALSO pre-fill macro (not advised)
    python prefill_ship.py --clear                # delete THIS script's predictions

Re-running is safe: predictions previously written by this script (identified by
model_version) are replaced, never duplicated.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import torch

import config as C
from checkpoint import load_checkpoint
from export_masks import resolve_image_path, rle_to_binary   # vendored DECODER + path helper
from preprocess import preprocess_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_VERSION = "prefill"                        # tags our rows so --clear is precise
CHANNEL_TO_LS_LABEL = {v: k for k, v in C.LS_LABEL_TO_CHANNEL.items()}

# Must match the labelling interface in the LS project:
#   <BrushLabels name="tag" toName="image">
LS_FROM_NAME = "tag"
LS_TO_NAME = "image"


# --------------------------------------------------------------------------- #
# Label Studio brush RLE encoder.
#
# Vendored from label-studio-sdk (`label_studio_sdk.converter.brush`, Apache 2.0),
# mirroring how export_masks.py vendors the matching decoder -- the SDK lives in
# the separate Label Studio venv and is not importable from the project venv.
# Correctness is not assumed: `roundtrip_ok()` re-decodes with the existing
# vendored decoder and asserts the mask survives unchanged.
# --------------------------------------------------------------------------- #
def _base_rle_encode(arr: np.ndarray):
    """Run-length encode -> (run_lengths, start_positions, values)."""
    ia = np.asarray(arr)
    n = len(ia)
    if n == 0:
        return None, None, None
    y = ia[1:] != ia[:-1]
    i = np.append(np.where(y), n - 1)
    z = np.diff(np.append(-1, i))
    return z, np.cumsum(np.append(0, z))[:-1], ia[i]


def _bits2byte(bit_str: str, n: int = 8) -> list[int]:
    return [int(bit_str[i:i + n], 2) for i in range(0, len(bit_str), n)]


def encode_rle(arr: np.ndarray, wordsize: int = 8, rle_sizes=(3, 4, 8, 16)) -> list[int]:
    """Encode a flat RGBA uint8 array to the LS brush RLE byte list."""
    header = (f"{len(arr):032b}" + f"{wordsize - 1:05b}"
              + "".join(f"{x - 1:04b}" for x in rle_sizes))

    body = []
    for run_len, _pos, value in zip(*_base_rle_encode(arr)):
        if run_len == 1:                                  # single value
            body.append("0" + "00" + "000" + f"{value:08b}")
            continue
        if run_len <= 8:                                  # rle size index 0 (3 bits)
            body.append("1" + "00" + f"{run_len - 1:03b}" + f"{value:08b}")
        elif run_len <= 16:                               # index 1 (4 bits)
            body.append("1" + "01" + f"{run_len - 1:04b}" + f"{value:08b}")
        elif run_len <= 256:                              # index 2 (8 bits)
            body.append("1" + "10" + f"{run_len - 1:08b}" + f"{value:08b}")
        else:                                             # index 3 (16 bits), chunked
            remaining = int(run_len)
            while remaining > 2 ** 16:
                body.append("1" + "11" + f"{2 ** 16 - 1:016b}" + f"{value:08b}")
                remaining -= 2 ** 16
            body.append("1" + "11" + f"{remaining - 1:016b}" + f"{value:08b}")

    total = header + "".join(body)
    total += "0" * (8 - len(total) % 8)                   # pad to whole bytes
    return _bits2byte(total)


def mask2rle(mask: np.ndarray) -> list[int]:
    """Binary/uint8 2-D mask -> LS brush RLE (value broadcast over RGBA)."""
    assert mask.ndim == 2, "mask must be 2D"
    return encode_rle(np.repeat(mask.astype(np.uint8).ravel(), 4))


def roundtrip_ok(mask: np.ndarray) -> bool:
    """Encode with the vendored encoder, decode with the vendored DECODER, compare.

    The two were vendored from opposite ends of the same format, so agreement is
    real evidence the encoder is correct -- not a tautology.
    """
    h, w = mask.shape
    return np.array_equal(rle_to_binary(mask2rle(mask * 255), h, w), mask > 0)


# --------------------------------------------------------------------------- #
# Label Studio DB
# --------------------------------------------------------------------------- #
def unlabelled_tasks(cur) -> list[tuple[int, str]]:
    """-> [(task_id, image_path)] for tasks with no submitted annotation."""
    rows = cur.execute(
        """
        SELECT t.id, t.data
        FROM task t
        WHERE t.project_id = ?
          AND t.id NOT IN (SELECT task_id FROM task_completion WHERE was_cancelled = 0)
        ORDER BY t.id
        """,
        (C.LS_PROJECT_ID,),
    ).fetchall()

    out = []
    for tid, data in rows:
        try:
            url = json.loads(data).get("image", "")
        except (json.JSONDecodeError, TypeError):
            continue
        path = resolve_image_path(url)
        if path.exists():
            out.append((tid, str(path)))
    return out


def build_result(masks: dict[int, np.ndarray], h: int, w: int) -> list[dict]:
    """-> LS `result` list: one brushlabels region per non-empty channel."""
    result = []
    for ch, mask in masks.items():
        if not mask.any():
            continue                                   # never emit an empty region
        result.append({
            "id": f"prefill_{CHANNEL_TO_LS_LABEL[ch]}",
            "type": "brushlabels",
            "from_name": LS_FROM_NAME,
            "to_name": LS_TO_NAME,
            "original_width": w,
            "original_height": h,
            "image_rotation": 0,
            "value": {"format": "rle",
                      "rle": mask2rle(mask * 255),
                      "brushlabels": [CHANNEL_TO_LS_LABEL[ch]]},
        })
    return result


def write_prediction(cur, task_id: int, result: list[dict]) -> None:
    """Replace this script's prediction for a task (idempotent re-runs)."""
    cur.execute("DELETE FROM prediction WHERE task_id = ? AND model_version = ?",
                (task_id, MODEL_VERSION))
    cur.execute(
        """
        INSERT INTO prediction (task_id, result, model_version, score, mislabeling,
                                created_at, updated_at, project_id)
        VALUES (?, ?, ?, ?, 0.0, datetime('now'), datetime('now'), ?)
        """,                                    # mislabeling is NOT NULL with no default
        (task_id, json.dumps(result), MODEL_VERSION, 1.0, C.LS_PROJECT_ID),
    )


# --------------------------------------------------------------------------- #
def predict_masks(model, image_path: str, ship_thr: float, macro_thr: float,
                  with_macro: bool) -> tuple[dict[int, np.ndarray], int, int]:
    """Full-frame inference -> {channel: uint8 mask at ORIGINAL resolution}."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    proc = preprocess_image(rgb)                              # correct -> colour space
    net_in = cv2.resize(proc, (C.CROP_SIZE, C.CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    x = (net_in.astype(np.float32) / 255.0 - np.array(C.NORM_MEAN, np.float32)) \
        / np.array(C.NORM_STD, np.float32)
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEVICE)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
        prob = torch.sigmoid(model(x).float())[0].cpu().numpy()

    masks = {}
    for ch, thr in ((C.SHIP_CH, ship_thr), (C.MACRO_CH, macro_thr)):
        if ch == C.MACRO_CH and not with_macro:      # ship-only is the default
            continue
        full = cv2.resize(prob[ch], (w, h), interpolation=cv2.INTER_LINEAR)
        masks[ch] = (full >= thr).astype(np.uint8)
    return masks, h, w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="last_prefill.pt")
    ap.add_argument("--ship-thr", type=float, default=None, help="default: checkpoint's")
    ap.add_argument("--macro-thr", type=float, default=None,
                    help="default: checkpoint's (only used with --with-macro)")
    ap.add_argument("--with-macro", action="store_true",
                    help="ALSO pre-fill the macro channel. Off by default: the macro "
                         "head (~0.46 IoU) is not reliable enough to pre-annotate with, "
                         "and its false positives would corrupt the channel the headline "
                         "coverage metric depends on.")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--clear", action="store_true",
                    help="delete predictions written by this script, then exit")
    args = ap.parse_args()

    con = sqlite3.connect(str(C.LS_DB))
    cur = con.cursor()

    if args.clear:
        cur.execute("DELETE FROM prediction WHERE model_version = ?", (MODEL_VERSION,))
        con.commit()
        print(f"deleted {cur.rowcount} '{MODEL_VERSION}' prediction(s)")
        con.close()
        return

    model, ck = load_checkpoint(C.PROJECT_ROOT / args.ckpt, DEVICE)   # restores config
    ship_thr = args.ship_thr if args.ship_thr is not None else C.SHIP_THRESHOLD
    macro_thr = args.macro_thr if args.macro_thr is not None else C.MACRO_THRESHOLD

    print(f"checkpoint {args.ckpt}  (epoch {ck.get('epoch')}, fold {ck.get('fold')})")
    print(f"thresholds  ship {ship_thr}   "
          f"macro {macro_thr if args.with_macro else '-- SHIP ONLY (macro not pre-filled)'}")

    # Encoder self-test on a synthetic mask BEFORE touching the DB.
    probe = np.zeros((64, 96), np.uint8)
    probe[10:40, 20:70] = 1
    probe[50, 5] = 1                                     # isolated pixel (run length 1)
    if not roundtrip_ok(probe):
        raise SystemExit("!! RLE round-trip FAILED -- refusing to write predictions.")
    print("RLE encoder round-trip: OK")

    tasks = unlabelled_tasks(cur)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"unlabelled tasks to pre-annotate: {len(tasks)}\n")

    written = skipped = 0
    for n, (tid, path) in enumerate(tasks, 1):
        masks, h, w = predict_masks(model, path, ship_thr, macro_thr, args.with_macro)
        result = build_result(masks, h, w)
        if not result:
            skipped += 1
            continue

        frac = {CHANNEL_TO_LS_LABEL[ch]: m.mean() for ch, m in masks.items()}
        desc = "  ".join(f"{k} {v:5.1%}" for k, v in frac.items())
        print(f"[{n:4d}/{len(tasks)}] task {tid:5d}  {Path(path).stem[:44]:<44s} {desc}")

        if not args.dry_run:
            write_prediction(cur, tid, result)
            written += 1

    if not args.dry_run:
        con.commit()
    con.close()

    print(f"\n{'DRY RUN -- nothing written' if args.dry_run else f'wrote {written} prediction(s)'}"
          f"{f', skipped {skipped} empty' if skipped else ''}")
    if not args.dry_run:
        print("Open Label Studio: masks appear as an editable starting point.\n"
              "REVIEW EVERY FRAME -- nothing enters the dataset until you press Submit.")


if __name__ == "__main__":
    main()
