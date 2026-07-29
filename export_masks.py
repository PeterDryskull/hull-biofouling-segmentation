"""Decode Label Studio brush annotations into two binary mask PNGs per frame.

Reads the LS SQLite DB directly (no manual JSON export step), decodes each brush
region's RLE, and unions the regions into TWO INDEPENDENT binary channels:

    ship  = union of all `ship` brush regions   (amodal hull silhouette)
    macro = union of all `macro` brush regions   (visible macrofouling)

The two overlap wherever macro sits on hull (that pixel is ship=1 AND macro=1).
A thin IGNORE_VALUE (255) band is added around the MACRO boundary only. Writes:

    data/masks/<stem>__ship.png      # values {0,1}
    data/masks/<stem>__macro.png     # values {0,1,255}
    data/manifest.csv                # image_path, ship/macro paths, lof, group, counts

RGB images are left untouched in the Label Studio media folder (single source of
truth). Re-run this whenever you label more images -- it is idempotent.

    python export_masks.py
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np

import config as C


# --------------------------------------------------------------------------- #
# Label Studio brush RLE decoder (vendored from label-studio-converter, Apache
# 2.0). Returns a flat uint8 array of length original_w * original_h * 4 (RGBA).
# The painted region is where the alpha channel (every 4th value) is > 0.
# --------------------------------------------------------------------------- #
class _InputStream:
    def __init__(self, data: str):
        self.data = data
        self.i = 0

    def read(self, size: int) -> int:
        out = self.data[self.i : self.i + size]
        self.i += size
        return int(out, 2)


def _access_bit(data, num: int) -> int:
    base = num // 8
    shift = 7 - (num % 8)
    return (data[base] & (1 << shift)) >> shift


def _bytes2bit(data) -> str:
    return "".join(str(_access_bit(data, i)) for i in range(len(data) * 8))


def decode_rle(rle) -> np.ndarray:
    """Decode an LS brush RLE (list of byte ints) to a flat uint8 RGBA array."""
    stream = _InputStream(_bytes2bit(rle))
    num = stream.read(32)
    word_size = stream.read(5) + 1
    rle_sizes = [stream.read(4) + 1 for _ in range(4)]
    out = np.zeros(num, dtype=np.uint8)
    i = 0
    while i < num:
        x = stream.read(1)
        j = i + 1 + stream.read(rle_sizes[stream.read(2)])
        if x:
            val = stream.read(word_size)
            out[i:j] = val
            i = j
        else:
            while i < j:
                out[i] = stream.read(word_size)
                i += 1
    return out


def rle_to_binary(rle, height: int, width: int) -> np.ndarray:
    """LS brush RLE -> bool mask (H, W), True where painted (alpha > 0)."""
    flat = decode_rle(rle)
    rgba = flat.reshape(height, width, 4)
    return rgba[:, :, 3] > 0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_LOF_RE = re.compile(r"LOF(\d+)", re.IGNORECASE)
# Camera DCF frame id: P + month char + 2-digit day + 4-digit sequence.
_GROUP_RE = re.compile(r"P(\w)(\d{2})\d{4}")


def resolve_image_path(task_data_image: str) -> Path:
    """'/data/upload/1/<file>' -> absolute path under the LS media folder."""
    rel = task_data_image.split("/data/", 1)[-1].lstrip("/")
    return C.LS_MEDIA / rel


def lof_of(name: str) -> int:
    """Extract the LOF (level-of-fouling) number from a filename, or -1."""
    m = _LOF_RE.search(name)
    return int(m.group(1)) if m else -1


def group_of(name: str) -> str:
    """Group id for grouped train/val/test splitting -- the CAPTURE DAY.

    Frame ids follow the camera DCF convention `P<month><DD><seq>`, e.g.
    `LOF2_Keel_P6150680` -> P, month 6, day 15, frame 0680. All 297 labelled
    frames parse, yielding 5 capture days, every one containing macro frames.

    Capture day is a proxy for the dive session, NOT a guaranteed vessel id --
    two vessels could be inspected the same day. It is nonetheless the key that
    matters, because near-duplicate video-burst frames necessarily share a day,
    and that leak (same organism in train and test) is what inflates results.

    NOTE: `typeofpart` (Hull/Keel/Rudder/...) is the hull COMPONENT, not the
    vessel, so it cannot serve as the group key. Returns "" if unparseable, which
    train.py treats as an error rather than silently falling back.
    """
    m = _GROUP_RE.search(name)
    return f"{m.group(1)}-{m.group(2)}" if m else ""


def macro_ignore_band(macro: np.ndarray) -> np.ndarray:
    """Return the macro mask with an IGNORE_VALUE band around its boundary.

    Excludes the thin ring just outside each macro patch from that channel's loss
    so a slightly-off boundary isn't punished. `macro` is binary {0,1}; the band
    is written onto the not-macro side of the edge. No band if IGNORE_BAND_PX<=0.
    """
    out = macro.copy()
    if C.IGNORE_BAND_PX <= 0:
        return out
    k = 2 * C.IGNORE_BAND_PX + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(macro, kernel)
    band = (dilated > 0) & (macro == 0)
    out[band] = C.IGNORE_VALUE
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    C.MASK_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(C.LS_DB))
    cur = con.cursor()

    # Skip cancelled (skipped) tasks -- only genuinely submitted annotations
    # become masks. An empty result is a deliberate "nothing here" annotation
    # (ship=0, macro=0 everywhere -> open water / background frame).
    rows = cur.execute(
        """
        SELECT t.data, tc.result
        FROM task_completion tc
        JOIN task t ON t.id = tc.task_id
        WHERE t.project_id = ? AND tc.was_cancelled = 0
        """,
        (C.LS_PROJECT_ID,),
    ).fetchall()

    manifest: list[dict] = []
    for task_data, result in rows:
        data = json.loads(task_data)
        items = json.loads(result)

        img_path = resolve_image_path(data["image"])
        if not img_path.exists():
            print(f"  ! missing image, skipping: {img_path.name}")
            continue

        # Dimensions come from the annotation regions when present; for an empty
        # (background-only) annotation there are none, so read the image itself.
        brush = [it for it in items if it.get("type") == "brushlabels"]
        if brush:
            h = brush[0]["original_height"]
            w = brush[0]["original_width"]
        else:
            h, w = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).shape[:2]

        # Union each brush label into its channel. The layers are INDEPENDENT --
        # a pixel can end up set in both (on-hull macro). No priority ordering.
        channel = {C.SHIP_CH: np.zeros((h, w), dtype=np.uint8),
                   C.MACRO_CH: np.zeros((h, w), dtype=np.uint8)}
        for it in items:
            if it.get("type") != "brushlabels":
                continue
            labels = it["value"].get("brushlabels", [])
            if not labels:
                continue
            ch = C.LS_LABEL_TO_CHANNEL.get(labels[0])
            if ch is None:
                continue
            painted = rle_to_binary(it["value"]["rle"], h, w)
            channel[ch][painted] = 1

        ship = channel[C.SHIP_CH]
        macro = macro_ignore_band(channel[C.MACRO_CH])

        n_ship = int((ship == 1).sum())
        n_macro = int((macro == 1).sum())

        stem = img_path.stem
        ship_path = C.mask_path(stem, C.SHIP_CH)
        macro_path = C.mask_path(stem, C.MACRO_CH)
        cv2.imwrite(str(ship_path), ship)
        cv2.imwrite(str(macro_path), macro)

        manifest.append(
            {
                "image_path": str(img_path),
                "ship_mask_path": str(ship_path),
                "macro_mask_path": str(macro_path),
                "lof": lof_of(stem),
                "group": group_of(stem),
                "n_ship_px": n_ship,
                "n_macro_px": n_macro,
            }
        )
        tag = "  (background-only)" if n_ship == 0 and n_macro == 0 else ""
        print(f"  ok  {stem}  ship={n_ship:>7}px  macro={n_macro:>7}px{tag}")

    con.close()

    with open(C.MANIFEST, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "ship_mask_path", "macro_mask_path",
                        "lof", "group", "n_ship_px", "n_macro_px"],
        )
        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nWrote {len(manifest)} x2 masks -> {C.MASK_DIR}")
    print(f"Manifest -> {C.MANIFEST}")


if __name__ == "__main__":
    main()
