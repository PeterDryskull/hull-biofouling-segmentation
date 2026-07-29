# CLAUDE.md — Hull biofouling segmentation

Context and build spec for the biofouling semantic-segmentation pipeline.
This file lives at the repo root so Claude Code loads it automatically.

## Working preferences

- Build **modularly** — separate files for data, model, loss, metrics, train loop. No monolithic script.
- **Explain before large changes** and pause at real decision points rather than charging ahead.
- I read every diff and cross-check, so keep changes reviewable and incremental.
- British spelling in prose/comments is fine.

## Goal

Semantic segmentation of macrofouling on underwater ship-hull imagery (Cawthron), producing a
**scale-robust, overhang-correct hull-fouling coverage %**.

Two **independent** per-pixel masks (multi-label, per-channel sigmoid — NOT one mutually-exclusive
class map):
- **ship-presence** (amodal): is there hull/ship *behind* this pixel? Includes clean hull, slime,
  ship components, **and** hull occluded by macro sitting on it. **Excludes** macro that cantilevers
  over open water. → this is the **denominator**.
- **macrofouling**: is macro visibly present here, regardless of what's behind it. → appearance-based.

**Coverage = |macro ∩ ship| / |ship|.** Overhanging macro (macro ∧ ¬ship) is excluded from both
numerator and denominator, which is correct — fouling that isn't on the hull shouldn't count as hull cover.

## Why this design (keep this reasoning — it's the thesis contribution)

- A naive `macro ÷ non-ocean` metric **breaks on overhang**: macro extending past the hull silhouette
  over open water inflates the apparent hull area (false denominator) and gets counted as cover.
- A pixel can be **both** "macro here" **and** "hull behind here" — forcing one label per pixel is the
  root cause. Decoupling into two independent masks removes the entanglement:
  - macro head stays an easy, consistent appearance task (never asked "is this on the hull?");
  - ship-presence head owns the hard "is there hull behind this?" question, resolved by **shape/context**.
- Bonus 1: fixes the **LOF-5 denominator collapse**. When the whole boat is macro, defining hull as
  "clean-hull pixels" leaves almost no denominator; the amodal ship head still predicts the silhouette
  from shape/context, so macro ÷ ship ≈ 100% correctly.
- Bonus 2: **slime** folds in cleanly — slime is ship=1, macro=0 (denominator, not numerator).
- Positioning: this directly targets the two failure modes in the CARES/UoA benchmarking paper
  (arXiv 2601.20196) — slime↔macro collapse, and close-up frames with no valid denominator.

**Scope honesty (write it this way in the report):** we automate **macrofouling coverage on the hull
stratum** — the largest-weight input to the stratified LOF workflow. Vessel-rank aggregation and niche
assessment are **future work**. Do **not** claim "automated vessel LOF."

## Research framing (background, not build steps)

- Whole-vessel LOF is an **area-weighted aggregate in cover-space**: each stratum's LOF → midpoint of
  its %-cover band → weighted by that stratum's validated share of wetted surface area → summed →
  re-binned to a 0–5 rank (Cawthron LOFeR calculator; Cawthron Institute 2024; policy paper 2025).
- Therefore a **single-image LOF is at most a section-level cover observation** and cannot equal the
  vessel rank (missing the other strata + the area weighting). This is the flaw in the image-labelling
  papers. Per-**section** scoring is legitimate; per-image = whole-vessel is not.
- Niche areas foul first and drive risk, but carry **small area weights**, so the aggregate can hide a
  fouled prop — a second, independent reason a single surface can't recover the vessel rank.
- Refs to cite: **Davidson et al. 2019** (LOF guidance & schematics); **policy paper 2025**,
  *J. Environ. Management* (LOFeR weighted-average methodology — pull the supplementary methods via UoA
  library for the exact midpoint/weight tables); **CARES/UoA** arXiv 2601.20196 (benchmarking; our baseline to beat).

## Environment

- Windows, VS Code. Project venv at `C:\Users\Peter\Documents\cv_project\.venv`.
- GPU: RTX 4080. PyTorch 2.12 + CUDA 13.0 (cu130 wheels). `torch.cuda.is_available()` is True.
- Use **mixed precision** (`torch.cuda.amp`) — the 4080 benefits and it frees VRAM for larger crops/batches.
- Core libs: `torch`, `segmentation_models_pytorch` (smp), `albumentations`, `opencv-python`,
  `numpy`, `torchmetrics`, `scikit-learn` (grouped-split helper only).

### Running things (learned the hard way — 2026-07-17)

- **ALWAYS `python -u` for training, and NEVER pipe through `tail`/`head`.**
  ```powershell
  .\.venv\Scripts\python.exe -u train.py --epochs 300      # correct
  .\.venv\Scripts\python.exe train.py | tail -80           # WRONG: silent for the whole run
  ```
  Python **buffers stdout when it isn't a terminal**, so prints sit unflushed; `tail`/`head` *additionally*
  hold everything until the process exits. Together they make a live run look completely dead — we killed a
  healthy run over this. `-u` = unbuffered; redirect to a file and `tail -f` that instead.
- **GPU at ~1% early in a run is NORMAL, not starvation.** `compute_norm_stats` reads + illumination-corrects
  every train image single-threaded on CPU (105px Gaussian ×N) before epoch 1; the GPU is legitimately idle.
  Only diagnose starvation from utilisation *during* epochs.
- **Pace reference:** ~**10 s/epoch** at 297 frames / 512 crop / bs 6 / `num_workers=6` on the 4080
  (300 epochs ≈ 50 min). Wildly slower ⇒ suspect workers.
- **Ad-hoc analysis on a trained checkpoint needs no retraining** — `best.pt` stores `norm_mean`/`norm_std`/
  thresholds/preprocess params, so sweeps and panel re-renders load it and reproduce inference exactly.
  Override `C.MACRO_THRESHOLD` **in memory** for eyeball renders; never edit `config.py` for a one-off.

## Running Label Studio

Label Studio runs from a **separate venv** (not the project venv):

```powershell
cd C:\Users\Peter\Documents\label-studio
.\.venv\Scripts\label-studio.exe start          # serves http://localhost:8080
```

The server is tied to the process that launched it — **it must be relaunched every session**; there is no
persistent service. Port 8080; check with `netstat -ano | grep ":8080"` before starting a second one.

- **Data dir:** `~/AppData/Local/label-studio/label-studio/` — SQLite DB `label_studio.sqlite3`,
  RGB images in `media/upload/1/` (left untouched — single source of truth, no processed copy).
- **Large imports (>100 files) — FIXED 2026-07-17.** Importing 762 images failed with
  `"You cannot access body after reading from request's data stream"`. Misleading message: the real cause is
  Django's **`DATA_UPLOAD_MAX_NUMBER_FILES` default of 100** being exceeded; the error handler then dies
  re-reading the request body. Fixed by adding to the LS `.env`
  (`~/AppData/Local/label-studio/label-studio/.env`):
  ```
  DATA_UPLOAD_MAX_NUMBER_FILES=5000
  DATA_UPLOAD_MAX_MEMORY_SIZE=1073741824
  ```
  Both are read straight from env by LS (`label_studio/core/settings/base.py:542-543`); **requires an LS
  restart**. Note `TASKS_MAX_FILE_SIZE = DATA_UPLOAD_MAX_MEMORY_SIZE` (base.py:545), so per-file headroom
  rises too. Alternative if it ever regresses: import in batches <100, or use Local Storage sync.
- **⚠ The same photo can be imported TWICE under different upload UUIDs.** Nine `LOF2_Hull_*` frames
  existed as both `01fadcbe-...P6040140` and `0083b415-...P6040140`; the older upload was deleted in
  LS but its mask PNGs stayed on disk (export never deletes), which looked like lost labelling work
  until the `P6xxxxxx` ids were matched up. Cleaned 2026-07-20. **The `P6xxxxxx` frame id is the real
  identity — the UUID prefix is just the upload.** If a re-import is ever needed, check that id first.
- **Brush size has no config knob.** `BrushLabels` exposes no max-size attribute; the cap is a frontend
  constant. To bulk-fill a big ship silhouette: **zoom out** (the brush is capped in *screen* px, so zooming
  out covers far more *image* area), max the brush (`]`), sweep the bulk, then zoom in and clean the outline
  with a small brush. Strokes are stored as RLE at image resolution — big fast strokes cost nothing.
- **Login:** local-only account; credentials are deliberately **not recorded in this repo**.
  If locked out, reset from the LS venv with
  `label-studio reset_password --username <email> --password <new>`.
- **Project 1 "hull-biofouling".** Labelling interface = two overlapping `BrushLabels`, named
  **exactly** `ship` and `macro` (lowercase — `export_masks.py` keys on these):

```xml
<View>
  <Image name="image" value="$image" zoom="true"/>
  <BrushLabels name="tag" toName="image">
    <Label value="ship" background="#3b82f6"/>
    <Label value="macro" background="#ef4444"/>
  </BrushLabels>
</View>
```

- **Labelling discipline:** paint `ship` over the **whole hull silhouette, through/under on-hull macro**
  (amodal — "hull is behind here"), stopping at the hull outline; do **not** paint macro overhanging
  open water. Paint `macro` on every visibly-macro pixel. Order doesn't matter; the layers are
  independent, so painting one never erases the other. Everything unpainted = background/open water.
- **Rule of thumb: if there is hull in the frame, the ship silhouette MUST be painted.** The only frames
  that stay `[0,0]`-everywhere are genuine no-hull frames. (See the §4 macro-negative fix below.)
- **Inlets / outlets / sea chests / recesses** *(recommended 2026-07-17 — confirm)*: paint **ship=1**
  straight through them; **macro=0** unless visibly fouled. They sit *within* the hull outline, so leaving
  the dark recess unpainted cuts a false **ocean island** inside the hull — the same class of error as the
  §4 bug. More importantly it would teach the appearance shortcut **"dark ⇒ ocean"**, which then misfires on
  every shadowed/murky hull; labelling them ship=1 instead reinforces the shape/context reasoning that is the
  ship head's actual job. Caveat: niche areas are a separate LOF stratum — a **scope/limitations note**, not
  a reason to change the label. **Apply consistently to every such frame** — inconsistency on a repeated
  feature is worse than either choice.
- **Above-waterline hull → leave unpainted.** It isn't submerged hull, so it's outside the coverage
  question. Don't delete the frame — the *underwater* part of it is still good data.
- **⚠ Do NOT over-label thin fouling to compensate for the model under-predicting it.** Painting tubeworms
  fatter than they are corrupts the GT, and coverage % *is* the deliverable — you'd bake an invisible,
  systematic inflation into the headline number, and destroy §6's noise floor. It also wouldn't work: the
  model misses tendrils because they're sub-resolution at DeepLabV3+'s ¼-res logits, not because the labels
  are too thin. **Label thin fouling *completely and accurately* — that's the goal — and get more frames of it.**
- **After labelling:** run `python export_masks.py` (reads the LS DB directly) to (re)generate the
  two-channel masks + manifest. It is idempotent — re-run whenever you label more.

### Frame curation — what to cull (and what NOT to)

- **Cull:** unlabelable frames (too dark/turbid/blurred that *you* can't locate hull or macro — a guessed
  label is noise); **near-duplicates from the same video burst** (leak across the split — the big one);
  true no-hull frames (deck shots, pure surface glare); wrong subject (divers, gear); corrupt files.
- **KEEP — do not cull:** **dark-but-readable** frames (that's the operating condition; the flat-fielding and
  photometric augs exist for them — culling them trains on an easy subset that faceplants in deployment);
  **slimed** hull (the #1 macro-negative); LOF 4–5; and **waterline/overhang** frames (high-value, not rejects).
- **Pure-ocean frames and no-hull frames add nothing.** The ship head learns its silhouette from **hull/ocean
  *boundary*** frames — hull on one side, water on the other. Boundary frames are the valuable ones.

## Data

- ~800 RGB underwater hull images; a labelled subset (growing) annotated in Label Studio.
- **RGB is the single source of truth.** All illumination correction / colour conversion happens
  **on the fly** in the dataset — do NOT pre-bake a processed copy on disk.
- Annotations drawn on RGB. Masks are spatial; alignment is all that matters.
- **Need more of, in BOTH train and test:** LOF 4–5 heavy-fouling frames (distribution coverage +
  macro-pixel balance for Dice; cheap to label — often one big polygon), and **waterline / mixed-with-
  ocean** macro across multiple vessels (the OOD gap from the log). Get the extreme *represented*,
  don't try to match its frequency to the mid-range.

### Labels — two independent binary layers (NOT one index map)

| channel | mask            | paint rule                                                                                  |
|---------|-----------------|---------------------------------------------------------------------------------------------|
| 0       | ship-presence   | full hull **silhouette**, painted **through** on-hull macro; **exclude** macro overhanging water |
| 1       | macrofouling    | all visibly macro pixels, wherever they appear                                               |
| ignore  | macro channel only | thin boundary band around macro, excluded from the macro channel's loss                   |

- The two layers **overlap** wherever macro sits on hull — that is the point (pixel = `[1,1]`).
- Encoding per pixel: clean/slime hull `[1,0]`, on-hull macro `[1,1]`, overhang-over-water `[0,1]`,
  open ocean `[0,0]`. **No explicit ocean class** — ocean is simply ship=0, macro=0.
- Hard case = hull **edge under cantilevered growth**. Rule: trace best-estimate hull outline from
  curvature/waterline; macro beyond that line is macro-only. Accept the thin fringe of label noise.
- **On disk:** `export_masks.py` writes TWO binary PNGs per frame — `<stem>__ship.png` (values {0,1})
  and `<stem>__macro.png` (values {0,1,255}, where 255 = the macro-edge ignore band). The dataset
  stacks them to a target tensor **`[2, H, W]` float (k-hot)** + a `[2, H, W]` valid mask.
- Ship gets **no ignore band** (its boundary is the hull silhouette, not the fiddly bit).
- Slime is **not** an output class (future work). Keep slimed-but-macro-free frames well represented as
  **macro negatives** — slime is the #1 macro false-positive.
- Background-only frames (empty submitted annotation → `[0,0]` everywhere) still suppress macro false
  positives. They're working — don't add many more.

## Preprocessing (on the fly, in the Dataset)

**Retinex / homomorphic illumination normalisation** on the **L channel only** (not "a blur" — it's an
illumination *estimate* that gets divided/subtracted out). Model: `image = illumination × reflectance`;
illumination is low-frequency; macro is high-frequency **reflectance/texture** and survives the operation.
A and B (chroma) are left untouched (unless `CHROMA_NORM` is on).

```python
def correct_illumination(rgb, gauss_kernel=105, eps=1.0, mode="log",
                         rescale_percentile=1.0, use_clahe=False, ...):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    Lf    = L.astype(np.float32)
    illum = cv2.GaussianBlur(Lf, (gauss_kernel, gauss_kernel), 0)   # low-freq illumination estimate
    if mode == "log":                                              # homomorphic (default; stay in log space)
        Lc = np.log(Lf + eps) - np.log(illum + eps)                #   do NOT exp() back
    else:                                                          # mode == "divide" (multiplicative)
        Lc = Lf / (illum + eps)
    L = _rescale_L(Lc, rescale_percentile)                         # -> uint8 0-255 (percentile-clipped)
    if use_clahe:
        L = cv2.createCLAHE(...).apply(L)
    return cv2.merge([L, A, B])   # corrected LAB; converted to the chosen input space downstream
```

Rules & rationale:
- **Correct the full frame BEFORE any crop.** The estimate is a whole-image gradient; correcting a crop
  estimates it wrong (fake neighbours at crop edges, per-crop rescale reference, kernel-scale drift from
  the resize). Order: read → correct full frame → albumentations (geometric incl. crop) → convert to
  input space → normalise → tensor.
- **Flat-field mode** (`FLATFIELD_MODE`): **`"log"` is the default** (homomorphic — compresses the
  dynamic range so bright/dark ratios don't explode → a more symmetric, stable input). `"divide"` is
  the original multiplicative form, kept as a clean ablation.
- **L rescale** (`RESCALE_PERCENTILE`, `_rescale_L`): **`1.0` by default** → anchor the 0–255 stretch on
  the 1st/99th percentiles and clip the tails, so a single glint/dead pixel can't crush the mid-tones.
  `None` = the old raw min/max. Per-image either way (keeps the adaptive contrast stretch).
- `gauss_kernel` **odd**, **much larger than fouling features, much smaller than the image**, and
  **identical at train and inference**. ~105 is safe for ~640×480 frames; err larger if unsure.
- **eps guard is mandatory** — protects both the division and `log(0) = -∞`.
- **CLAHE stays OFF.** It's a *contrast amplifier* — it stretches backscatter/turbidity into false
  edges. Kept only as an optional later aug.
- **Halo caveat:** a plain Gaussian bleeds across sharp lighting/silhouette edges → halos. If seen, swap
  the estimator for a **bilateral/guided** (edge-aware) filter. Park unless halos actually appear.
- Precision note: end-to-end **float32** is cleaner than round-tripping L through uint8, but the uint8
  path is fine for now (tangles with the cv2 LAB↔RGB/HSV range conventions); a refinement if precision bites.

### Colour-space handling & ablation (one-variable, clean)

- **Correct illumination ONCE, in L**, then convert that **single corrected image** into each arm. Do
  **not** correct separately per space — that confounds *representation* with *correction method*.
- Arms (`COLOUR_SPACE`): **LAB** (default), **HSV**, **RGB**, plus **raw-RGB with no correction**
  (`PREPROCESS=False`) as the baseline. `CHROMA_NORM` (grey-world A/B recentre) is a further flag, off
  by default.
- **Confound to state in the report:** the ImageNet-pretrained ResNet expects **RGB** statistics, so the
  RGB arm has a pretraining advantage that isn't about information content. Keep RGB in as the arm to
  beat; don't assume it away.
- Any flag that changes the input distribution (`FLATFIELD_MODE`, `RESCALE_PERCENTILE`, `COLOUR_SPACE`,
  `CHROMA_NORM`, `USE_CLAHE`) → **re-run `preprocess.py` to recompute NORM stats.**

## Augmentation (albumentations)

Pass `image=` and `mask=` together so geometric ops route to both and photometric to the image only.
**#1 bug source — verify masks track geometric transforms** (2-channel mask; check BOTH channels).

- Train geometric (image + both mask channels): HFlip, VFlip, RandomRotate90, Affine,
  RandomResizedCrop(512). **Scale jitter matters** — the random zoom-then-resize teaches multi-scale
  robustness for barnacles/tubeworms shot at varying camera distance.
- Train photometric (image only): RandomBrightnessContrast, RandomGamma, RandomShadow,
  OneOf(GaussNoise/MotionBlur/GaussianBlur). Build illumination robustness even with flat-fielding on.
- Border fill for geometric ops uses `IGNORE_VALUE` on the mask → out-of-frame pixels are ignored in
  **both** channels (we don't know what's behind them). `ToTensorV2(transpose_mask=True)` → `[2,H,W]`.
- **Val/test: Resize + Normalise only. No random augmentation.** Essential given <300 labelled.

## Normalisation

Do **not** use ImageNet stats — the corrected/LAB (or HSV) distribution differs. Compute per-channel
mean/std over the **corrected training-split** images (per input space) and store in config. Reuse the
exact values at inference. Recompute whenever the split, input space, or any preprocessing flag changes.

## Model

`smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", in_channels=3, classes=2, activation=None)`.

- **Multi-label, not multiclass.** `classes=2` (driven by the channel-map config), raw logits out
  (`activation=None`); apply **sigmoid per channel** — **no softmax, no argmax**. Threshold each channel
  independently at inference (0.5, tunable per channel via `SHIP_THRESHOLD`/`MACRO_THRESHOLD`).
- The ResNet encoder is the first stage *inside* DeepLabV3+ (not a separate step); `encoder_weights=
  "imagenet"` is just its starting point, fine-tuned on our data each forward pass.
- 3-channel input + ImageNet encoder is a deliberate pragmatic mismatch — OK with correct normalisation.
  If macro IoU underperforms, next lever is **reinitialising the first conv** while keeping the rest pretrained.
- Architecture is a commodity choice — **the contribution is the two-head amodal decoupling + metric**,
  not DeepLabV3+. Keep the backbone in "methods", not the spotlight.

## Loss

Per-channel **BCE + Dice** (multi-label), honouring a per-channel ignore/valid mask (`MultilabelLoss`).

```python
bce  = masked BCEWithLogits(pos_weight=POS_WEIGHT)   # raw logits in; per-channel pos_weight
dice = masked soft-Dice per channel, averaged        # from logits (sigmoid inside)
loss = bce_term + dice_term                          # both zero out ignored pixels via the valid mask
```

- Targets are **`[B, 2, H, W]` float**; the loss applies sigmoid internally (feed logits).
- **Macro pixels are rare** → Dice fights the imbalance; **`POS_WEIGHT`** on the macro channel up-weights
  positive macro. Computed by `preprocess.compute_pos_weight` as `(neg/pos) ** WEIGHT_POWER`;
  **`WEIGHT_POWER=0.5`** (√-inverse-freq) is the sane default (full inverse-freq floods predictions).
- If macro still lags, swap the BCE term for the **focal** variant (`use_focal=True`, identical structure).
- Ignore band applies to the **macro** channel boundary only (thin fouling → keep band 1–2 px).

## Metrics

- **Per-channel IoU** (`ChannelIoU`) — ship IoU and macro IoU, thresholded per channel, valid-aware.
  **No argmax.** Print **macro IoU** prominently — the mean hides macro stagnation.
- **Coverage %** (operational): `|macro ∩ ship| / |ship|` from thresholded masks (`coverage_amodal`).
- **HEADLINE metric = coverage error (MAE)** between predicted and GT coverage over the test set — the
  application question is "how close is predicted %-cover to true %-cover?", not just IoU.
- **KEY EXPERIMENT (the paper's core result):** compare
  - naive (old): `|macro| / |macro ∪ ship|`  ← inflated by over-water macro (`coverage_naive`)
  - amodal (ours): `|macro ∩ ship| / |ship|`  (`coverage_amodal`)
  Report coverage-error for both, and **separately on an overhang-heavy image subset**. Equal on
  non-overhang frames; amodal should win on overhang frames. This *demonstrates* the contribution.

## Training loop

- Optimiser AdamW; cosine LR; LR ~1e-4 for an smp encoder, tune. `torch.cuda.amp` autocast + GradScaler.
- **Grouped split by vessel / site / source-video — NEVER random frame.** Video frame extraction
  produces near-duplicates; random splitting leaks the same organism into train+test and inflates
  everything. `train.py` uses grouped splitting when the manifest `group` column is populated (else it
  falls back to macro-presence-stratified image split).
- Keep a **val set for ablation/config selection** separate from the **test set** (report once).
- Given <300 images, a single split is high-variance → prefer **grouped k-fold** (folds by vessel) so
  numbers are stable and you can put **error bars** on them. (k-fold is a `train.py` upgrade for later.)
- Checkpoint on best **val macro IoU** (not val loss); early-stop on the same.
- Stats (NORM + POS_WEIGHT) are recomputed on the **train split only** (no leakage).
- Save: best + last weights, normalisation stats, channel config, exact preprocessing params
  (kernel, eps, flat-field mode, rescale percentile, colour space, chroma norm, ignore band) and the
  per-channel thresholds alongside the checkpoint for reproducible inference.

## Visualisation

- Overlay colours are centralised in `config.VIZ_COLORS` (BGR) — **ship = magenta, macro = lime,
  ignore = white** — chosen to not occur in the underwater scene (magenta reads against both blue ocean
  and brown hull; lime against reddish fouling). All visualisers (train panels, infer overlays) read
  from it; change once → everything updates. Ship is painted first, macro on top, so macro stays visible
  on the overlap.

## Project structure

```
cv_project/
  config.py          # channel map, paths, hyperparams, norm stats, preprocess + input-space + viz params
  dataset.py         # HullDataset: read RGB -> correct_illumination -> to input space -> albumentations
  preprocess.py      # correct_illumination(), _rescale_L(), compute_norm_stats(), compute_pos_weight()
  splits.py          # set_seed, grouped_split (capture day), matched_ungrouped_split, eval_rows
  augment.py         # train_tf / val_tf factories (2-channel mask aware)
  model.py           # build_model()  (classes=2, activation=None)
  losses.py          # per-channel masked BCE + region term (Dice / Tversky), focal option
  metrics.py         # per-channel IoU, coverage %, coverage-error (naive vs amodal)
  checkpoint.py      # load_checkpoint() + restore_config() + predict_split()  -- ONE loader
  viz.py             # overlay/caption/render_panels, all reading config.VIZ_COLORS
  train.py           # loop, amp, val-selected checkpointing, test-once, train+val curve + panels;
                     #   --colour-space/--raw/--holdout-split/--crop-size/--output-stride/--batch-size/--outdir
  infer.py           # single-image / folder inference + coverage report (both metrics)
  export_masks.py    # LS brush RLE -> two binary mask PNGs + manifest (+ capture-day group)

  # --- read-only diagnostics (added 2026-07-17). Load a checkpoint, change nothing. ---
  threshold_sweep.py    # sweep MACRO_THRESHOLD on a ckpt: IoU, pred/GT area, per-image IoU, FP rate
  calibration_probe.py  # where the macro sigmoid actually lives: macro vs background distribution
  panels_at_threshold.py# re-render prediction panels at any threshold (in-memory override)

  # --- read-only diagnostics (added 2026-07-20) ---
  label_erosion_probe.py # are the macro labels FAT? re-score vs progressively eroded GT
  label_review_render.py # render the GT macro regions the model most confidently rejects

  # --- labelling-throughput tools (added 2026-07-23) ---
  prefill_ship.py       # model-assisted pre-annotation: predicted SHIP mask -> LS *predictions*
  macro_review_sheet.py # one PNG per frame, macro overlay only -> arrow-key triage outside LS

  # --- ablation runner (added 2026-07-25) ---
  run_ablation.py       # colour-space x correction 2x3 factorial (30 runs, resumable) -> data/ablation/summary.csv

  # --- label-contradiction / resolution diagnostics (added 2026-07-26) ---
  test_a_contradiction.py  # superpixel k-NN: appearance-space slime<->macro contradiction rate + pair montage
  test_d_boundary_sweep.py # boundary-band exclusion + size-stratified macro IoU (boundary vs resolution)
  test_e_overfit.py        # small-subset memorisation + rolled-label control (capacity vs contradiction)
  test_hires_inference.py  # 512/768/1024 inference sweep, size-stratified (the ~1/4-res ceiling)
  viz_colourspace_panels.py# 5-col panels: original | illumination-adj | in-colourspace | GT | prediction
```

### Diagnostics — how to use them

All three **load `best.pt` and retrain nothing** (the checkpoint carries its own norm stats + preprocess
params, so inference is reproduced exactly). None of them writes to `config.py`.

```powershell
.\.venv\Scripts\python.exe threshold_sweep.py                 # is macro under-predicted? what would a thr change buy?
.\.venv\Scripts\python.exe calibration_probe.py               # WHY does that threshold help? fringe vs missed objects
.\.venv\Scripts\python.exe panels_at_threshold.py --thr 0.03  # -> data/test_predictions_thr003.png (eyeball only)
```

- **`threshold_sweep.py`** is the tool to reach for whenever macro blobs look the wrong size. Its
  **`pred/GT area`** column is the honest test (1.0 = correct area, <1 = under-predicting); its
  **`perImgIoU`/`FPrate`** columns implement the addendum-§2 partition (macro-bearing frames vs zero-macro
  frames) that `ChannelIoU` does not.
- **`calibration_probe.py`** distinguishes *"the head is under-confident"* from *"the head is confidently
  wrong about whole objects"* — a distinction that changes the fix (tuning vs data). It saved us from
  recording a wrong diagnosis on 2026-07-17; read its docstring before interpreting output.
- **All of them default to `--split val`** (fixed 2026-07-20). Val is where a threshold may honestly be
  chosen; `--split test` exists only to report an already-decided number. Pass `--fold N` to match the
  checkpoint you are scoring — a checkpoint records its own fold, and `checkpoint.summarise()` prints
  it, so a mismatch is visible in the banner.
- They all go through **`checkpoint.load_checkpoint()`**, which restores the norm stats, the full
  preprocessing params *and* the thresholds. Previously each restored norm stats alone, so a checkpoint
  trained under different preprocessing would have been scored with whatever `config.py` currently said
  — silently wrong inputs with nothing odd in the output.

## Build order & status

1. ✅ `config.py` + `preprocess.py` (correction fn, norm-stat + pos-weight helpers).
2. ✅ `dataset.py` + `augment.py`. Sanity-checked via (image, ship-mask, macro-mask) overlay triples —
   BOTH channels track geometry, only the image is colour-jittered.
3. ✅ `model.py`, `losses.py`, `metrics.py`.
4. ✅ `train.py` — overfit wiring test verified: ship IoU → 1.0, macro IoU → 0.99 on a few images.
5. ✅ `infer.py` — folder inference + naive/amodal coverage report, reproducible from checkpoint.
6. ✅ **Honest evaluation protocol (2026-07-20)** — capture-day `group`, three-way grouped split,
   val-selected checkpointing, test scored once, `--fold` for leave-one-group-out CV, `--ungrouped`
   leakage control. Shared `splits.py` / `checkpoint.py` / `viz.py` so the diagnostics reproduce a
   split and a checkpoint's exact preprocessing without importing the trainer.

**Pipeline is built, verified, and honestly measured. FIRST REPORTABLE HEADLINE (2026-07-22):
5-fold LOGO macro IoU 0.462 ± 0.126, ship IoU 0.956 ± 0.027** on 403 frames / 140 macro. That is
**~4.5× the last honest baseline** (2026-07-20: 0.103 ± 0.054 on the three then-measurable folds) —
the thesis bet that the pipeline was correct but data-starved is vindicated by a clean
cross-capture-day number, val ≠ test throughout. Ship is solved. **Two caveats travel with the
number:** per-fold IoU is area-weighted so cross-fold spread partly tracks each day's macro *size*
mix (don't read a single fold as capability), and val-selection noise is still ~±0.025 (fold 3 gave
0.344 here vs 0.369 in the same-data proof run). See the 2026-07-22 log entry.

**⚠ That headline is now measured against SUPERSEDED LABELS.** On 2026-07-23 a systematic macro
mislabel (genuine macro left unpainted as "heavy slime") was found and corrected, and the set grew
(now **474 frames**). **Re-run the 5-fold LOGO before quoting 0.462 anywhere.**

**SECOND EVALUATION TRACK (2026-07-24): stratified 10-fold macro IoU 0.583 ± 0.067** on 474 frames —
a frame-level LOF/part-stratified split (near-dups pinned to train). It answers a **different,
easier question** than LOGO — generalisation to new ships *within* surveyed conditions, not to a new
dive — so 0.583 > 0.462 is by design, NOT a capability gain. Keep the two tracks in separate rows
forever. Near-dup instance leakage was shown to be ~absent (1–2 pairs/730), so the old ×1.9 was
domain leakage; Peter's call (many vessels per day) makes the stratified track legitimate. Next:
smooth the val criterion (best-epoch thrash is now the dominant residual variance), re-run LOGO on
474, per-LOF decomposition, then the naive-vs-amodal key experiment. See the 2026-07-24 log entry.

## Gotchas (don't regress these)

- **Sigmoid per channel, threshold independently — never softmax/argmax** (multi-label).
- Illumination correction on the **full frame before crop**; eps guard on divide **and** log.
- Geometric augs → image **and both mask channels**; photometric → image only; no random aug on val.
- **Dataset-specific** normalisation stats (per input space + preprocessing flags), not ImageNet.
- **Correct illumination once, then convert** to the input space — don't correct per space.
- **Ignore-band width scaled to fouling size — too wide on thin fouling starves supervision. KEEP
  `IGNORE_BAND_PX=1`.** Three things to never re-derive:
  (a) the band is written on the **not-macro side** — a ring **OUTSIDE** each blob
  (`band = dilate(macro) & ~macro`); it cannot "help the core", which is already `macro=1` and supervised;
  (b) it removes **both** the penalty for over-shooting into the ring **and** the reward for abstaining there
  → the ring gets **no gradient**, so both effects permit *larger* blobs ⇒ **`IGNORE_BAND_PX=0` makes
  predictions TIGHTER, not bigger**; it is **not** the lever for under-sized macro (that's `MACRO_THRESHOLD`);
  (c) **the band is excluded from the METRIC too**, not just the loss — `valid` gates `ChannelIoU`
  (`dataset.py:58` → `metrics.py:41`), so **widening the band inflates IoU by deleting the hard pixels from
  the exam.** That is the documented **fake 0.44** of 2026-06-15. Never widen the band to "improve" results.
- **Never over-label to compensate for model under-prediction** — coverage % is the deliverable; skewed GT
  is an invisible, systematic bias in the headline number.
- **`python -u` for training; never pipe through `tail`** — buffering makes a live run look dead.
- **Grouped split by vessel/video**, not random frame; keep val≠test.
- Checkpoint/early-stop on **val macro IoU**, not loss — and **never checkpoint on the set you
  report**. Taking the max of a noisy curve on the reported set inflated macro IoU by **×5.2**
  (2026-07-20); that was a bigger error than the near-duplicate leak (×1.9).
- **Re-run `export_masks.py` after every labelling session.** It never deletes, so a stale manifest
  silently shrinks the dataset — 9 labelled frames went unused this way.
- **micro-IoU is area-weighted: on a small test set it reports the largest-macro frame.** Never read a
  single fold as capability; report LOGO mean ± sd.
- Persist all preprocessing params + thresholds with the checkpoint.
- Ship-presence layer is **amodal** — painted through on-hull macro, not just visibly-clean hull.

---

## Empirical findings & decisions (running log)

Notes from actual runs — append as the project evolves.

> The **2026-06-15 findings predate the multi-label redesign** — they were under a 3-class softmax scheme
> (background/biofoul/ocean, coverage = biofoul ÷ non-ocean). Most transfer to the current design;
> **translations in _italic brackets_.**

**2026-06-15 — first end-to-end runs (3-class scheme).** Data: 152 labelled (18 biofoul, 10 ocean, 127 background-only; LOF1×134, LOF2×10, LOF3×8). Labels exported from Label Studio brush RLE via `export_masks.py`.

- **Pipeline verified end-to-end.** Overfit wiring test → biofoul IoU ~1.0. Ocean learns easily; the 127 background-only frames stop false positives on clean/slime hull. _[Ocean → ship=0 now; background-only frames still serve as macro-negatives.]_
- **Ignore band was inflating biofoul IoU.** At `IGNORE_BAND_PX=5` the band swallowed thin tubeworm tendrils *and* the gaps between them, so a smooth blob paid no penalty (fake 0.44). Now **`IGNORE_BAND_PX=1`** → honest labels. Keep the band small (1–2) for thin/spiky fouling. _[Applies directly to the macro channel band.]_
- **Blobby "circle" predictions** come from (1) Dice + heavy class weights rewarding *area* not *shape*, (2) DeepLabV3+ coarse ¼-res logits bilinearly upsampled (thin filaments are sub-resolution), (3) underfitting on few biofoul frames. _[Same on the macro channel; "class weights" → macro `POS_WEIGHT`.]_
- **Weight softening:** full inverse-freq (~340:1) floods predictions; **√-inverse-freq (`WEIGHT_POWER=0.5`)** is the sane default. _[`WEIGHT_POWER` now feeds `compute_pos_weight` → per-channel `POS_WEIGHT`.]_
- **A 2-image test set is noise — do NOT tune on it.** Need a proper grouped held-out set before any weight/threshold tuning is meaningful. _[Reinforces grouped split + val≠test + k-fold.]_
- **Macro context matters (OOD).** A waterline streak adjacent to ocean was missed entirely (read as ocean). Label more **varied** macro — especially **waterline / mixed-with-ocean** across multiple vessels. _[Exactly the overhang/waterline case the amodal design targets — prioritise these labels.]_
- **Data loading was GPU-starved** at `num_workers=0` + 105px blur/frame. Set DataLoader **`num_workers=6, pin_memory=True, persistent_workers=True`** → GPU well utilised.

**2026-07-14 — multi-label redesign + full refactor (this is now the current design).**
- Pivoted 3-class softmax → **2-channel multi-label** (ship-presence amodal + macrofouling), per-channel
  sigmoid, per-channel BCE+Dice, coverage = |macro ∩ ship| / |ship|. Re-labelled from scratch in Label
  Studio (brushes `ship`/`macro`); old 3-class masks/manifest discarded. Every module refactored in
  place; old `demo_run.py`/`predict_*.py` folded into `train.py`/`infer.py` and deleted.
- **Verified** on 10 re-labelled frames: export → two valid binary PNGs; dataset/aug alignment eyeballed
  (both channels track geometry); overfit wiring test **ship IoU 1.0 / macro IoU 0.99** (the earlier 0.77
  was under-training, not a resolution ceiling — capacity is fine). infer.py runs end-to-end.
- **Preprocessing upgraded:** flat-field default is now **log/homomorphic** (`FLATFIELD_MODE="log"`) with
  **percentile-clip rescale** (`RESCALE_PERCENTILE=1.0`) — more stable dynamic range, outlier-robust
  contrast stretch vs the old divide+min/max (both kept as ablations). Visibly brighter, better-balanced L.

**2026-07-17 — first training run on real labelled data (297 frames). Wiring passes; data is the ceiling.**

*Run: 300 epochs, ~10s/epoch, best **macro IoU 0.313 @ ep186**, ship IoU ~0.98. Eyeball/sanity run only —
no number here is reportable (see the val≠test flaw below).*

- **Data inventory (297 labelled):** 37 frames with macro (**12%**), **all LOF2**; macro = **0.36% of all
  ship px**. LOF0×7, LOF1×250, LOF2×40 — **no LOF 3/4/5 at all**. `group` **0/297 populated** → `train.py`
  fell back to macro-presence-stratified splitting, so near-duplicate video frames can straddle the split.
- **Ship-channel balance:** **62.6% of frames are *exactly* 100% ship** (median ship fraction 1.000), but
  **67 frames (22.6%) have a real hull/ocean boundary** (min 43.5%). Note: *frames with **any** ocean* ≠
  *frames that are **all** ocean* — the latter is 0 and is not a problem. **Pure-ocean frames are not
  needed; hull/ocean *boundary* frames are what teach the silhouette.**
- **The amodal ship head works.** Despite the 62.6% all-ship skew, predictions **stop cleanly at the hull
  outline** and leave open water unpainted (test panel row 3). 67 boundary frames were enough. `pos_weight`
  for ship comes out **0.251 (<1)** — `compute_pos_weight` correctly *down*-weights positive ship, a
  built-in counterweight to the all-ship skew. Fear of a degenerate constant-ship predictor: **not borne out.**
- **Abstention holds.** Slimed/clean hull and propeller frames correctly predict **zero macro**; FP rate
  **3.8% of zero-macro frames** (2/52) at thr 0.5. Slime→macro collapse is *not* currently a failure mode.
- **No blobby-circle pathology.** Predictions track fouling contours (`IGNORE_BAND_PX=1` + √-inverse-freq
  holding). Residual: spiky tufts render as rounder blobs — the DeepLabV3+ ¼-res logit limit, not the old
  area-not-shape failure.
- **⚠ MACRO UNDER-PREDICTION is the main model finding.** At `MACRO_THRESHOLD=0.5` the model emits only
  **45% of GT macro area**. Threshold sweep on `best.pt` (no retraining):

  | thr | macro IoU (micro) | pred/GT area | per-image IoU | FP rate |
  |-----|------|------|------|------|
  | 0.01 | 0.362 | **0.98** | 0.480 | 15.4% |
  | **0.03** | **0.365** | 0.80 | 0.475 | 5.8% |
  | 0.10 | 0.354 | 0.65 | 0.456 | 5.8% |
  | **0.50** (current) | 0.313 | **0.45** | 0.391 | 3.8% |

- **WHY thr 0.03 wins = FRINGE RECOVERY (not miscalibration — an earlier reading of this was wrong).**
  Probing the sigmoid distribution on the test split (`best.pt`):

  | pixel set | p25 | median | p75 | p90/p99 |
  |---|---|---|---|---|
  | **true macro** (n=25,885) | 0.0022 | 0.0610 | 0.9404 | 0.998 |
  | **background** (n=15.4M) | 0.0000 | 0.0000 | 0.0000 | p99 = **0.0003** |

  - **Background is superbly calibrated** — 99% of 15.4M background px below 0.0003. The head is *not*
    hedging; it is emphatic and correct about non-macro.
  - **True macro is BIMODAL** — a quarter below 0.0022 (confidently wrong), a quarter above 0.94. The
    0.061 median is the **empty trough between two modes**, not a cluster.
  - **⚠ Red herring:** the pos_weight-corrected base rate predicts `q* = w·p/(1+p(w-1)) = 0.0616` and the
    observed median is 0.0610. **Coincidence** — under a base-rate effect mass would *pile up* there; it
    doesn't. Do not resurrect the "probabilities crushed to the base rate" story.
  - **Mechanism:** **18.6% of macro px live in [0.03, 0.5]** — the tapering blob *edges* (core ≈0.99 →
    0 outside). Lowering the threshold recovers them (+4,814 TP) for only +8,953 FP, because just 0.058%
    of background occupies that band. Recomputed IoU: 0.313 @0.5, 0.364 @0.03 — **matches the sweep, so
    the mechanism is confirmed.**
  - **Why fringe is worth so much:** macro objects are small (median 4,757 px) → boundary is a large
    fraction of each object (addendum §2a: *boundary/area explodes as things thin out*). For small/thin
    fouling **most pixels *are* fringe**.
  - **Recall caps at 63% even at thr 0.01** — **37% of true macro sits below 0.01**, i.e. whole objects
    confidently missed (i.e. the waterline tuft). **No threshold fixes that; it is data.**
- **Area ≠ placement (prediction side).** At thr 0.01 predicted area is **0.98× GT** — the *right amount*
  of macro — yet IoU is only **0.362**. Thresholding recovers ~half the deficit; the rest is the model not
  knowing *where* macro is. **Data, not tuning.**
- **`IGNORE_BAND_PX` semantics (don't re-derive this):** the band is written on the **not-macro side** —
  a ring **outside** each blob (`band = dilate(macro) & ~macro`). It removes **both** the penalty for
  over-shooting into the ring **and** the reward for correctly abstaining there → the ring gets **no
  gradient**. Both effects permit *larger* blobs. So **`IGNORE_BAND_PX=0` makes predictions *tighter*, not
  bigger** — it is **not** a lever for under-sized macro (that's `MACRO_THRESHOLD`). Consistent with the
  2026-06-15 finding that a *wide* band (5px) let smooth blobs off the hook.
- **KEY EXPERIMENT support (addendum §1), observed live at ep1:** `cov_MAE amodal = 0.2` (near-perfect!)
  while `MACRO_IoU = 0.099` (model knows nothing). Because GT coverage is only ~0.4%, **predicting almost
  no macro scores a near-perfect coverage error.** Coverage has no union term. This is the §1 headline
  reversal (IoU primary, coverage gated on macro IoU) **demonstrated empirically by our own pipeline** —
  use it in the write-up.
- **⚠ STRUCTURAL FLAW — `train.py` has no val set.** It evaluates *and* checkpoints on `test_dl`, so
  `best.pt` is selected on the reported set; the threshold sweep above then double-dips the same 59 frames
  (**7 macro frames**). **0.365 is optimistic.** Violates CLAUDE.md's "val ≠ test" and addendum §1a
  ("select thresholds on **val** macro IoU"). Needs a real three-way split — but with 37 macro frames a
  3-way split leaves ~4 macro frames per set, so **fix this when macro frame count supports it.**
- **Decision: config left alone** (`MACRO_THRESHOLD` stays 0.5, `IGNORE_BAND_PX` stays 1). 0.03 is fitted
  to 7 macro frames on a double-dipped set — recorded as a finding, **not adopted**. Re-tune once a real
  val set + more macro frames exist.

**Open / next:**
- **Labelling is top priority:** more macro at **LOF 2–5**, **waterline/overhang** contexts, **multiple
  vessels**; include LOF 4–5 in the **test** set too. Populate the manifest `group` column for a real
  grouped split. **Confirmed by the 2026-07-17 run:** macro frames (37, all LOF2) and LOF-band coverage
  are the binding constraint — not epochs, not architecture. Also keep feeding **hull/ocean boundary**
  frames (67 so far) — not pure-ocean frames.
- **`train.py`: add a real val split** (val ≠ test) once macro-frame count supports it; then re-run the
  threshold sweep on **val** and adopt a `MACRO_THRESHOLD` honestly.

**Labelling priorities for the next session (ranked, from the 2026-07-17 numbers):**
1. **Macro frames at LOF 3/4/5** — currently **zero**. All 37 macro frames are LOF2. Cheap to label
   (often one big region) and they're the denominator-collapse case the design exists to prove.
2. **Thin / filamentous fouling** (tubeworms, tendrils) — **37% of true macro is confidently missed**
   (prob <0.01). Label it *accurately and completely*, never fattened.
3. **Waterline / overhang / hull-edge frames** — feeds both the ship silhouette (67 boundary frames so far)
   and the overhang subset the key experiment needs **in the test split** (§5a).
4. **Vessel/site/video IDs for the `group` column** — **0/297 populated**, so there is still no grouped
   split and near-duplicates can leak. ⚠ **`typeofpart` (Hull/Propeller/Keel/Inlets/Rudder/...) is the
   hull COMPONENT, not the vessel — it cannot serve as the group key.** Vessel/video identity has to come
   from somewhere else (folder structure, capture date, the `P6xxxxxx` frame-id prefix?) — **resolve this**,
   it blocks every honest number.
5. More macro generally — 37 macro frames (12% of the set) is the binding constraint on macro IoU.

*(Filename convention: `LOF#_typeofpart_imageid`, e.g. `LOF2_Keel_P6150680` — `export_masks.py:lof_of()`
parses the LOF band from it for free. Keep filenames intact on import; `group_of()` still returns `""`.)*
- Recompute NORM stats + macro `POS_WEIGHT` on the **training split** once a real split exists.
- Real training run; then the **key experiment** (naive vs amodal coverage-MAE, incl. an overhang subset).
- Later: grouped k-fold in `train.py` (error bars); A/B the preprocessing ablations (log vs divide,
  percentile vs min/max, LAB vs RGB vs HSV, chroma-norm on/off) once data supports it.

---

**2026-07-20 — split fixed, honest baseline established. 0.313 was measurement error, not capability.**

*Everything above from 2026-07-17 stands as a record, but **`macro IoU 0.313` is retracted** — see the
decomposition below. Six 300-epoch runs; all recall-spec levers left OFF so this is a clean baseline.*

- **⚠ The manifest was STALE — the dataset is 306 frames / 45 macro, not 297/37.** Nine labelled
  frames had never been exported (LS holds 306 submitted annotations, no duplicates, no dupes in the
  manifest). `export_masks.py` writes masks but never deletes, so the 18 "orphan" mask PNGs were the
  clue. **Re-run `export_masks.py` after every labelling session** — a stale manifest silently
  shrinks the dataset.
- **`group` is now populated: the CAPTURE DAY, parsed from the frame id.** `P6150680` is the camera
  DCF convention `P<month><DD><seq>` → day 6-15. All 306 frames parse into **5 groups**, each
  containing macro (6-03:45f/3m, 6-04:79f/16m, 6-14:100f/11m, 6-15:54f/11m, 6-16:28f/4m). It is a
  proxy for the dive session, not a guaranteed vessel id — but burst frames necessarily share a day,
  which is the leak that mattered. `typeofpart` remains unusable (component, not vessel).
- **`train.py` now does a real three-way grouped split.** `grouped_split()` → train/val/test;
  `--fold N` picks the TEST group with VAL the next round-robin, so running all 5 folds is
  leave-one-group-out CV. **Checkpointing/early-stop moved onto VAL; TEST is scored once** from the
  val-selected checkpoint. `--tag` keeps per-run checkpoints/curves/panels from clobbering.

**HONEST BASELINE — leave-one-group-out, 300 epochs, all levers off:**

  | fold | train | test day | test macro frames | macro IoU | best ep |
  |------|-------|----------|-------------------|-----------|---------|
  | 0 | 182f/26m | 6-03 | 3 | 0.043 | 63 |
  | 1 | 127f/18m | 6-04 | 16 | 0.127 | 140 |
  | 2 | 152f/23m | 6-14 | 11 | 0.042 | 154 |
  | 3 | 224f/30m | 6-15 | 11 | 0.141 | 26 |
  | 4 | 233f/38m | 6-16 | 4 | 0.416 | 296 |

  **All five: 0.154 ± 0.154** (sd as large as the mean). **Folds 1,2,3 (test has ≥11 macro frames):
  0.103 ± 0.054** — quote this one. Ship IoU 0.94–0.99 on every fold; **ship is a solved problem.**

- **WHY 0.313 was wrong — selection optimism dominated, leakage was secondary.** Two measured effects:
  - **Leakage ×1.9.** An ungrouped control with fold 2's *exact* split sizes and macro counts
    (`--ungrouped`, so grouping is the only variable) scored **0.079 vs 0.042** grouped.
  - **Selection optimism ×5.2.** Fold 2's best **val** was 0.220 while that same checkpoint scored
    **0.042** on test. The old loop took the max of a noisy 300-epoch curve *on the set it reported*.
  - Together these more than account for 0.313 (they overlap, they don't compound cleanly), plus the
    old run trained on more macro (30 vs 23) and evaluated on only **7 macro frames**.
  - **The control is NOT the old setup** — it fixed val≠test and kept only leakage. Reproducing 0.313
    would require deliberately reintroducing max-on-test.
- **⚠ micro-IoU on a small test set reports the LARGEST-macro frame.** Fold 4's headline 0.416 is one
  propeller frame holding **57%** of that split's macro pixels (IoU 0.629); the other three macro
  frames scored 0.266 / 0.090 / 0.557. `ChannelIoU` pools intersection and union across the split, so
  it is area-weighted. **Never read a single fold as capability** — that is what the per-image column
  in `threshold_sweep.py` is for.
- **Val macro IoU is NOISE at this data volume.** It oscillates 0.00–0.20 for 200 epochs with no
  trend (median 0.030, max 0.151 over logged epochs); the "best 0.220 @ ep154" is a lone spike with
  0.103 / 0.123 / 0.017 / 0.004 around it. **Selecting the max over 300 evaluations of an
  11-macro-frame val set selects an outlier.** Consider smoothing the selection criterion.
- **Severe overfitting after ~ep150.** Train loss 0.51 → 0.11 while val macro IoU → 0.02.
  300 epochs is far too many at this size; ~150 is the useful region. Exception: fold 4 (38 train
  macro frames) was **still improving at ep296** — suggestive that more macro un-saturates training,
  though confounded with its tiny test set.
- **`cov_MAE amodal 0.57` "looks excellent" and means nothing** — GT coverage is ~0.2%, so predicting
  almost no macro scores well. **Second independent sighting** of the §1 reversal. Coverage is gated
  on macro IoU; never report it alone.

**Label-quality investigation — the labels are NOT the problem (both checks agree).**

- **`label_erosion_probe.py`** re-scores a checkpoint against progressively eroded GT, each row at its
  own area-matching threshold so *amount* is held constant and only *placement* varies.
  **IoU FELL monotonically** (0.365 → 0.351 → 0.337 → 0.327 at 0/1/2/3 px). Erosion deletes GT the
  model was getting **right**; the pixels it misses stay missed. If the rim were spurious, IoU would
  have risen. ⚠ **Do not read `thr*` as the signal** — it must rise as GT shrinks, for any model.
- **`label_review_render.py`** ranks GT macro components by the model's mean predicted probability and
  renders the lowest (raw crop + outlined crop, so texture is judgeable). The confidently-rejected
  regions are overwhelmingly **real thin / small / low-contrast fouling**, not slime mislabelled as
  macro. `p_max = 0.00` on all of them: whole-object rejection, which no threshold fixes.
  **73% of rejected regions come from 3 frames** — `LOF2_Other_P6161295` (17/34 regions),
  `LOF2_Bow_Thruster_P6150615` (11/21), `LOF2_Hull_P6030083` (7/10).
- **DECISION: no inside ignore band.** Considered because some macro labels were felt to be
  questionable. Rejected for three independent reasons: (a) the mechanism is **backwards** — ignoring
  positive pixels removes the pressure to predict them, so blobs get **tighter**, not larger (mirror of
  the outside-band gotcha); (b) a band is a **boundary** tool and cannot remove a mislabelled
  **region** — eroding a slime patch by 1–2px leaves ~80% of it; (c) the evidence above says the labels
  are fine. **And it would have looked like it worked**: an inside band at 2px hands you **+0.032 IoU**
  (0.337 → 0.369) with identical weights, because `valid` gates the metric. That is the 2026-06-15
  fake-0.44 mechanism, now measured on a real checkpoint.

**Wired but OFF (from `macrofoul_recall_improvements.md`) — all default to current behaviour:**

- `USE_TVERSKY` + `TVERSKY_ALPHA/BETA/GAMMA`, `LAMBDA_REGION`. `alpha=beta=0.5, gamma=1.0` **is
  exactly Dice**, so off-state is unchanged. Asymmetry applies to the **macro channel only**.
- `MACRO_POS_WEIGHT_MAX` — macro `pos_weight` computes to **~16–17** here, well above the 3–5 the
  spec advises. `pos_weight` and Tversky `beta` push the **same** direction, so raising beta without
  capping pos_weight overshoots. **Tune one at a time.**
- `OVERSAMPLE_POSITIVES` / `POSITIVE_REPEAT`, and `MACRO_FOCUS_P` (crop window centred on a macro
  pixel). Oversampling alone is weak: macro is 0.36% of ship px, so `RandomResizedCrop` lands on a
  macro-bearing frame and still cuts an empty window. The focus crop is applied **after** illumination
  correction, so the flat-field estimate is still made on the full frame.
- **`DICE_PER_IMAGE=True` is ON by default — a bug fix, not an ablation.** The old `dims=(0,2,3)`
  summed over the batch, letting a few large-macro frames dominate the gradient. Set False to
  reproduce the old reduction.
- **⚠ None of these can be A/B'd yet.** Val is noise-dominated (±0.15 across folds), so any measured
  difference would be fitting noise. **Fix the data before tuning the loss.**

**Tversky tuning schedule** (from the now-deleted `macrofoul_recall_improvements.md`, kept here
because it is the only part of that spec that survived review):
1. Start `alpha=0.3, beta=0.7, gamma=1.0`. Retrain; check whether the usable threshold climbs off
   0.03 toward 0.5.
2. Still under-predicting → `0.25/0.75`, then `0.2/0.8`. **When FPs start climbing (macro bleeding
   onto clean hull), back off — you have gone too far.**
3. Thin structures still missed while blobs are fine → add focus: `gamma=1.33`, up toward 2.0.
4. Sequencing: Tversky first (cheap, targets the fringe) → oversampling + macro-focus crops → stop.
   **Label more positives in parallel; more negatives will not help.**

*(That file's §2 — a shape-adaptive **inside** ignore band with skeleton protection — was rejected
outright; see the decision above. Its premise, that the current band erodes into the blob, was simply
false for this codebase. §1 and §3 are the parts implemented as the toggles listed here.)*

**Open / next (superseded by the 2026-07-21 list — items 1a/1b are DONE):**
1. **Labelling is the only real blocker.** Ranked: (a) **macro on days 6-03 and 6-16** — they hold
   only 3 and 4 macro frames, which is why folds 0 and 4 are unmeasurable; (b) LOF 3/4/5, still
   **zero**; (c) thin/filamentous fouling, labelled accurately and never fattened; (d) waterline /
   overhang for the key experiment. **More macro is needed in the TEST sets as much as in train** —
   the evaluation shortage is what makes everything unreportable.
2. Re-run LOGO CV after labelling; report **mean ± sd**, never a single fold.
3. Drop epochs to ~150, and consider selecting the checkpoint on a **smoothed** val curve.
4. Only then A/B Tversky → oversampling+focus crops, one variable at a time.
5. Then the key experiment (naive vs amodal coverage-MAE, incl. an overhang subset).

---

**2026-07-21 — big labelling session. LOF3/LOF5 exist for the first time; every fold is now
measurable. First positive signal, but the comparison is confounded.**

*Labelling day, not an experiment day. One proof run only (`--fold 3 --tag _proof`); no LOGO CV yet,
so nothing here is a reportable capability number.*

- **Dataset 306 → 357 frames, 45 → 94 macro (12% → 26%).** Re-ran `export_masks.py` twice (once
  mid-session, once at the end — the second caught 5 more frames).

  | | 2026-07-20 | 2026-07-21 |
  |---|---|---|
  | frames | 306 | **357** |
  | macro-bearing | 45 | **94** |
  | LOF3 / LOF5 frames | **0 / 0** | **16 / 23** |
  | macro as % of ship px | 0.36% | **4.70%** |
  | worst day's macro count | 3 (6-03) | **14 (6-16)** |

- **Macro frames per capture day are now 18 / 22 / 18 / 22 / 14** (6-03 / 6-04 / 6-14 / 6-15 / 6-16).
  **All five LOGO folds are measurable** — the "quote folds 1,2,3 only" caveat from 2026-07-20 is
  retired. This was the #1 blocker on that day's list and it is cleared.
- **⚠ macro `pos_weight` falls ~16.6 → ~4.7** as a direct consequence of the density change — into
  the 3–5 band the recall spec advised, so **`MACRO_POS_WEIGHT_MAX` is now largely moot**. It changes
  at the same moment as the data, so it is the **first confound to check** if a result looks strange.

**PROOF RUN — grouped fold 3, 150 epochs, all levers off:**

  | | 2026-07-20 | 2026-07-21 |
  |---|---|---|
  | test macro IoU | 0.141 | **0.365** |
  | test ship IoU | ~0.97 | 0.977 |
  | best epoch | 26 | 61 (of 150) |
  | best VAL macro IoU | — | 0.633 |
  | cov_MAE amodal / naive | — | 2.09 / 1.88 |

- **⚠ THE 2.6× IS NOT A CLEAN MEASUREMENT — the test set changed too, and got EASIER.** The fold
  *definition* is identical (test = day 6-15) but its *contents* are not: 6-15 went 11 → 22 macro
  frames, and the additions include **4 LOF3 + 1 LOF5 carrying 21k–125k macro px each**, against an
  old set that was all LOF2 with median macro ~4.7k px. `ChannelIoU` pools intersection and union
  across the split, so it is **area-weighted** and those few large blobs dominate. Large contiguous
  fouling is also intrinsically easier than thin tendrils. **0.141 and 0.365 are scores on two
  different exams.** Direction is positive; magnitude is not attributable. *This is the fold-4
  lesson (one propeller frame holding 57% of macro px) in a subtler form.*
- **How to settle it:** per-LOF-band IoU on the fold-3 test set, or score only the frames present in
  both versions. If **LOF2-only** IoU also rose from ~0.14 the model genuinely improved; if LOF2 is
  flat and all the gain sits in LOF3/5, the exam got easier. **Not yet run.**
- **Val→test gap is now ×1.7** (0.633 → 0.365), down from ×5.2 but not gone. Val still swung
  0.176–0.633 across the run, so **the max is still an outlier — never quote 0.633.** Smoothing the
  selection criterion remains an open suggestion.
- **The useful epoch region moved EARLIER, not later** — best val at ep61 of 150. More data did not
  extend training; if anything it sharpened the peak. Contradicts the guess from fold 4's ep296.
- **`cov_MAE` is a meaningful quantity again.** It was 0.57 and correctly dismissed, because GT
  coverage was ~0.2% so predicting nothing scored well. At 4.70% macro the §1 degeneracy is gone and
  ~2% MAE is real. **Third sighting of the §1 reversal, now resolving itself as data improves.**
- **⚠ naive (1.88) currently BEATS amodal (2.09) on fold 3** — backwards from the thesis prediction.
  Not alarming yet: at macro IoU 0.365 both are dominated by macro segmentation error, which swamps
  the overhang effect. **But this is the contribution, and it is undemonstrated.** The spec's answer
  stands: report both **on an overhang-heavy subset**, not pooled.

**Overhang audit (`macro ∧ ¬ship`) — the LOF2 outliers are CORRECT, confirmed by the labeller.**

- Frames where most macro sits off-hull were flagged as suspected missing amodal ship paint. **Peter
  confirmed the LOF2 ones are genuine**: coral extending off the hull with barely any growth actually
  on it. **They are not errors — they are the highest-value frames in the set for the key experiment.**

  | frame | ship | macro | off-hull | naive | amodal |
  |---|---|---|---|---|---|
  | `LOF2_Keel_P6030222` | 210,568 | 7,416 | 97.4% | **3.41%** | **0.09%** |

  **A 37× overstatement by naive on a single real frame** — the clearest numeric demonstration of the
  contribution the project has produced so far. **Use it in the write-up.** Overhang inflates naive
  *twice*: off-hull macro enters the numerator, **and** adds area to the `macro ∪ ship` denominator.
- **Overhang subset for §5a** (largest off-hull fraction): `P6030222` (97.4%), `P6040059` (92.0%),
  `P6151159` (76.6%), `P6150910` (67.1%). Plus genuine heavy-fouling overhang at `P6030389` (27.6%
  off, 87.8% cover) and `P6040252` (27.3%, 82.0%) — these two look right and should **not** be "fixed".
- **⚠ STILL UNEXAMINED — four LOF5 rudders where the band and the mask disagree:** `P6040418`
  (79.6% off-hull, 17.4% cover), `P6030006` (59.8%, 28.7%), `P6150714` (51.0%, 44.8%), `P6030215`
  (27.7%, 34.7%). An LOF5 frame computing to 17–45% cover is internally inconsistent; the sane LOF5s
  on the same day/part compute to 64–88%. Task IDs 752–763 are **one consecutive labelling burst**, so
  if the amodal rule slipped it likely slipped across the run. **Check before the LOGO CV.**
- **⚠ `LOF3_Dock_Block_P6140301` has ZERO macro painted.** An LOF3 frame with no macro is internally
  inconsistent — probably an unfinished label. Check or cull.

**Clarification — slime is NOT identified by `[1,0]`.** The 2026-07-14 "bonus 2" wording is loose.
`[1,0]` is an **equivalence class of {clean hull, slimed hull}**; the model is never asked to separate
them and could not. What the design buys is that slime lands in the **denominator** without needing a
class. Two reasons this is the right call, both worth keeping:
- the slime/clean boundary is **ill-posed in the imagery** (thin biofilm, turbid water, no defensible
  edge), so a slime class would inject annotator coin-flips into a channel that currently has ~none;
- **LOF0 vs LOF1 is not a cleaning threshold**, so a system that cannot separate them loses nothing
  operationally. Coverage is macro ÷ hull; slime affects neither term.
- **State it as an explicit limitation in the report**, not as a gap: *"LOF 0 and LOF 1 are not
  separable by this method, by design."*
- Corollary worth saying out loud: the **250 LOF1 frames are the single largest block of
  macro-negative supervision** in the set — they are not filler, they are what makes the
  slime↔macro-collapse failure mode (CARES/UoA) not happen here (FP rate 3.8%, 2026-07-17).

**Open / next (superseded by the 2026-07-22 list):**
1. **Check the four LOF5 rudders + `LOF3_Dock_Block_P6140301`** before any CV run — bad GT on the
   newest, highest-value frames would poison everything downstream.
2. **Per-LOF-band IoU on fold 3** to settle whether the 0.141 → 0.365 gain is model or exam. Cheap,
   read-only, runs against `best_proof.pt` (which is a legitimate grouped-split checkpoint, **not**
   contaminated — val ≠ test throughout).
3. **Full 5-fold LOGO CV**, ~150 epochs, report **mean ± sd**. All five folds are measurable now, so
   this finally produces a reportable headline number.
4. Consider a **smoothed** val criterion for checkpoint selection (the ×1.7 gap is selection noise).
5. Only then A/B Tversky → oversampling + focus crops, one variable at a time. **Now plausibly
   measurable for the first time** — that was gated on val ceasing to be noise.
6. Then the key experiment: naive vs amodal coverage-MAE **on the overhang subset listed above**,
   which is now identified frame-by-frame.
7. Labelling still helps, but the ranking has changed: **thin/filamentous fouling** is now the
   weakest area (LOF3/5 are large-blob frames and were the easy win), plus **waterline/overhang
   across more vessels**.

---

**2026-07-22 — FIRST REPORTABLE HEADLINE NUMBER. 5-fold LOGO macro IoU 0.462 ± 0.126.**

*More labelling (357 → 403 frames), then a fold-3 proof run, then the full leave-one-group-out CV.
Every fold is populated, val ≠ test throughout, checkpoint chosen on val, test scored once. This is
the honest cross-capture-day number the project has been building toward since 2026-07-20.*

- **Dataset 357 → 403 frames, 94 → 140 macro (26% → 35%).** The session was almost all **LOF3**:
  16 → **62 frames**. macro/ship px 4.70% → **4.93%**. Per-day macro counts now 29/30/28/34/19
  (6-03/6-04/6-14/6-15/6-16) — every day well-populated for both train and test.
- ⚠ The two GT-quality items flagged on 2026-07-21 (four LOF5 rudders, `LOF3_Dock_Block_P6140301`)
  were **NOT re-examined before this CV** — the run went ahead on Peter's call. They remain open; if
  fold 0 (test = 6-03, the LOF5-heavy day) looks off on inspection, those rudders are the first suspect.

**PROOF2 — grouped fold 3, 150 epochs (403 frames), the direct A/B vs the 2026-07-21 proof:**

  | | proof (357f) | proof2 (403f) |
  |---|---|---|
  | test macro IoU | 0.365 | **0.369** |
  | test ship IoU | 0.977 | 0.980 |
  | best val macro IoU | 0.633 | 0.537 |
  | val→test gap | ×1.7 | **×1.5** |
  | best epoch | 61 | 125 |

  - **Pooled fold-3 IoU essentially FLAT (0.365 → 0.369)** despite +31 macro train frames — *but the
    fold-3 test set (day 6-15) also got harder*, gaining LOF3 (4 → 16 macro frames), which is thinner
    and harder than the LOF5 blobs. "Flat on a harder exam" is quietly a better result than the number
    shows, but the pooled IoU can't prove it — same area-weighting confound as 2026-07-21, now running
    the other way. Per-LOF-band IoU still the way to settle it.
  - **Val noise continues to quiet as data grows** — val→test ×1.7 → ×1.5, val peak 0.633 → 0.537.

**HEADLINE — 5-fold LOGO, 150 epochs, all levers off, 403 frames:**

  | fold | test day | macro IoU | ship IoU | cov_MAE amodal | cov_MAE naive | best ep |
  |------|----------|-----------|----------|----------------|---------------|---------|
  | 0 | 6-03 | 0.520 | 0.910 | 4.99 | 5.04 | 76 |
  | 1 | 6-04 | 0.557 | 0.973 | 2.26 | 2.20 | 95 |
  | 2 | 6-14 | 0.308 | 0.956 | 2.08 | 2.07 | 108 |
  | 3 | 6-15 | 0.344 | 0.975 | 2.87 | **3.40** | 80 |
  | 4 | 6-16 | 0.580 | 0.965 | 2.96 | 3.05 | 55 |

  **macro IoU 0.462 ± 0.126** (sample sd) · **ship IoU 0.956 ± 0.027** · range 0.308–0.580.
  Panels `data/test_predictions_fold{0..4}.png`, curves `data/heldout_curve_fold{0..4}.png`,
  checkpoints `best_fold{0..4}.pt`, combined log `data/logo_all.log`.

- **~4.5× over the last honest baseline** (2026-07-20: 0.103 ± 0.054 on the three measurable folds).
  Structure held; **data was the constraint, now substantially relieved.** The whole thesis bet —
  "the pipeline is right, it is starved" — is vindicated by a clean cross-day number.
- **sd is now ~27% of the mean, not 100%** (was 0.154 ± 0.154). Real spread remains (fold 2 = 0.308
  vs fold 4 = 0.580), but it is now a distribution reportable **with error bars**, not noise.
- **Ship solved on every held-out day** — 0.956 ± 0.027. Fold 0's 0.910 is the only dip, on the
  LOF5-heavy overhang day; still strong.
- **⚠ Per-fold spread partly tracks each day's macro SIZE mix, not just difficulty** — `ChannelIoU`
  is area-weighted, and the high folds (0, 4) test on days rich in large LOF5 blobs while the low fold
  (2) is more mid-range. **The mean is sound; do NOT read any single fold as "better on day X."**
- **⚠ val-selection noise, measured directly:** fold 3 scored **0.344 here vs 0.369 in proof2** on
  *identical data* — different epoch chosen (ep80 vs ep125). ±0.025 from checkpoint selection alone.
  **Smooth the val criterion before A/B-ing loss variants**, or this noise will masquerade as signal.
- **KEY EXPERIMENT flickered for the first time.** Pooled cov_MAE is ≈ amodal vs naive on most folds,
  **except fold 3 (day 6-15, the overhang-heavy day): amodal 2.87 < naive 3.40.** The thesis effect
  showing up exactly where the overhang frames live. Not proof — needs the dedicated overhang subset —
  but the first cross-validated hint in the right direction.

**Open / next (supersedes the 2026-07-21 list):**
1. **Report 0.462 ± 0.126 as the headline**, with the two ⚠ caveats above (area-weighting;
   val-selection noise). This is the number for the writeup's results section.
2. **Per-LOF-band IoU across the 5 folds** — decompose the mean into LOF2/3/5 so the "big blobs are
   easy" confound is quantified, not just flagged. Read-only against `best_fold{0..4}.pt`.
3. **Smooth the val checkpoint criterion** (e.g. moving-average or top-k mean of val macro IoU) — the
   ×1.5 gap and the 0.344/0.369 split are both selection noise. Do this **before** any loss A/B.
4. **The key experiment, properly:** naive vs amodal cover-MAE **on the overhang subset**
   (`P6030222` 97%, `P6040059` 92%, `P6151159` 77%, `P6150910` 67%, + the heavy-fouling
   `P6030389`/`P6040252`). Fold 3's flicker says it will show; isolate it.
5. Still-open GT checks: four LOF5 rudders + `LOF3_Dock_Block_P6140301`.
6. Only then A/B Tversky → oversampling + focus crops, one variable at a time.
7. Labelling: **thin/filamentous fouling** remains the weakest area (this session was LOF3 blobs).

---

**2026-07-23/24 — labelling-throughput session. ⚠ A SYSTEMATIC MACRO MISLABEL WAS FOUND AND FIXED,
which puts the 0.462 headline on labels that no longer exist.**

*No experiments. Data grew 403 → 430 frames, two labelling tools were added, and a GT error class
was discovered. Nothing here changes the pipeline.*

- **⚠ READ THIS BEFORE QUOTING 0.462 ± 0.126.** Peter found he had been **leaving genuine macro
  unpainted after reading it as heavy slime**, across an unknown number of frames, and corrected
  them this session. The 5-fold LOGO headline was measured on the **pre-correction** labels (403
  frames). It is therefore scored against GT that has since changed, in the direction of *more*
  macro. **Re-run the 5-fold LOGO before the number goes in the writeup.** Direction of change is
  genuinely unknown: more true positives to find, but also frames the old model was "correctly"
  scored on that now count against it.
- **Model-assisted triage was considered for finding the rest and REJECTED — correctly.** The idea
  was to use the fold checkpoints (each blind to its own test day) to flag frames where the model
  predicts macro but GT says none. It does not work *for this error class*: if the texture was
  never labelled macro **anywhere**, every checkpoint learned "that texture = not macro" and will
  agree with the mistake. **A model cannot find a label error that is uniform across its training
  data.** Worth remembering — the technique is sound for *inconsistent* errors, useless for
  systematic ones.
- Dataset now **430 frames** (403 → 416 → 430 across the session).

**SHIP PRE-ANNOTATION (`prefill_ship.py`) — the labelling-cost lever.**

- Ship (~0.96 IoU) is both the reliable channel and the expensive one to paint (big silhouette,
  zoom-out-and-sweep). Macro (~0.46) is neither. So the model pre-fills **ship only** and macro
  stays entirely hand-painted. `--with-macro` exists but is off by default and should stay off:
  its false positives would corrupt the channel the headline coverage metric depends on.
- **The safety property is structural, not a convention.** Masks are written to the LS
  `prediction` table; `export_masks.py` reads `task_completion` (submitted annotations) only. So
  model output **cannot enter the dataset until a human presses Submit**, and the DB permanently
  records which masks began as predictions.
  - ⚠ If model output were ever accepted unreviewed, ship IoU would be scoring the model against
    its own predictions and would climb toward 1.0 while meaning nothing — the same class of error
    as the fake 0.44 and the retracted 0.313. **REVIEW EVERY PRE-ANNOTATION.**
  - **Methods note for the report:** *"ship masks were model-pre-annotated and human-verified."*
    Standard practice, but state it — those frames are model-influenced GT even after review.
- The LS brush RLE **encoder** is vendored (mirroring the decoder already vendored in
  `export_masks.py`; the SDK lives in the separate LS venv). Correctness is not assumed — the
  script round-trips a probe mask through the *existing* decoder and refuses to write if it fails.
- Idempotent: re-running replaces its own rows. `--clear` is a clean undo.

**`train.py` gained two flags, both additive — no existing behaviour changed:**

- **`--all`** — train on every labelled frame, **no val, no test**. `build_splits` returns empty
  val/test, so the run *cannot* print a TEST line; the absence is structural. Prints a banner that
  the checkpoint is a labelling tool with no held-out score. **Never report a number from it.**
- **`--init <ckpt>`** — warm start from an existing checkpoint, **weights only** (`restore=False`).
  Deliberate: norm stats and `pos_weight` are recomputed on the current train split first, and
  restoring the checkpoint's stored stats would silently reinstate the old ones — wrong inputs with
  nothing odd in the output. Use a **lower `--lr`** (3e-5 vs 1e-4); this is fine-tuning.
- Assist checkpoints: `last_prefill.pt` (120 ep, 416 frames, train-set ship 0.987) then
  `last_prefill2.pt` (60 ep fine-tune, 430 frames, train-set ship 0.988). **Train-set IoU is fit
  quality, not capability** — ship is at ceiling on train either way, so the fine-tune's benefit
  (having seen the new frames + corrections) is an expectation, not a measurement.

**`macro_review_sheet.py` — review is not editing.** Re-checking macro across 400+ frames inside
LS costs several clicks per frame because LS is an *editor*. This renders one full-res PNG per
frame with **only** the macro overlay (ship never drawn, not merely hidden), so you arrow-key
through them in any image viewer at zero clicks and open LS only for the frames that need work.
Defaults to `--which none` (frames with zero macro painted — where the slime confusion hides).

**Architecture facts established (don't re-derive) — the model is NOT per-pixel.**
Probed directly on `build_model()`:
- encoder stride 16 (512 → 32×32); **ASPP dilations 12/24/36** plus an **`ASPPPooling`** branch.
  A 3×3 conv at dilation 36 on stride-16 features spans ~**1150 input px** — wider than the 512
  input. Every output pixel is informed by essentially the whole frame, via the pooling branch
  literally so. *This is why the amodal ship head can work at all:* "is there hull behind this
  pixel" is unanswerable from local appearance and must come from silhouette/context.
- **The decision is drawn at 128×128** and bilinearly upsampled ×4 to 512 (then again to the
  original frame size in `prefill_ship.py`). So blobby boundaries, rounded corners and vanishing
  thin protrusions are a **resolution ceiling, not a context failure** — the same limit already
  recorded for thin macro. Lever if it matters: infer at 768/1024 for a 192²/256² logit grid.
- `val_tf` is `A.Resize(512,512)`, so 640×480 is **squashed 1.33× vertically**. Applied identically
  at train and inference, so not a bug — but the model reasons about shape in a distorted space.

**Open / next (the 2026-07-22 list still stands, with one item promoted to first):**
0. **Re-run the 5-fold LOGO on the corrected labels** before quoting any headline. Everything else
   on that list is downstream of having a number that matches the current GT.

---

**2026-07-24 — SPLIT METHODOLOGY investigation + a SECOND, stratified evaluation track.**
**Stratified 10-fold macro IoU 0.583 ± 0.067 (474 frames) — answers a DIFFERENT question than LOGO.**

*A long, careful methodology session. Two evaluation protocols now coexist; keep them in separate
rows forever. Data grew to 474 labelled frames along the way.*

**The near-duplicate investigation — the leak is NOT what we thought.**
- Motivation: day-grouped LOGO gives high per-fold variance (each fold = a whole capture day, and
  days differ wildly in fouling: 6-14 is 50% LOF1, 6-16 is 57% LOF4/5). Peter wanted balanced folds
  with a matched LOF/part mix in train/val/test.
- Investigated whether we could group at a finer unit than "day" to enable stratification without
  reintroducing leak. Two probes (`dedup_prototype.py`, promoted to `find_duplicates.py`):
  - **Sequence "bursts" are NOT near-duplicate clusters** — they are continuous inspection sweeps.
    A single burst spans LOF 0–5 and up to 11 parts (e.g. an 89-frame sweep = half of day 6-14).
    So burst-grouping gives wildly uneven groups; useless for balancing.
  - **True visual near-duplicates barely exist: ~1–2 pairs in 730 frames** (pHash, within-day,
    Hamming ≤10 AND seq-gap ≤6). The closest non-dup pairs are dist ≥12 and are *structural
    lookalikes* (two different round outlets, a clean-hull patch vs another) with large seq-gaps —
    pHash-close but not the same scene. **Peter's worry that clean/LOF0 hulls would over-merge was
    empirically dead: clean pairs are p1=18, barely closer than fouled p1=20, nowhere near threshold.**
- **Therefore the old ×1.9 grouped-vs-ungrouped gap (2026-07-20) was NOT instance duplication — it
  was DOMAIN leakage** (shared water/lighting/camera/vessel look per dive). That reframed the whole
  decision: it is not "prevent frame copies," it is "do you want to generalise to a new DIVE, or to
  new ships WITHIN the surveyed conditions?"

**Peter's call (domain knowledge): many different vessels appear WITHIN a single capture day**, so
"day" was never a vessel proxy and vessel-leakage is not the thing to guard. The thing to avoid is
duplicate frames — which are ~absent. **Decision: add a frame-level stratified split as a SECOND
track, keep day-grouped LOGO as the conservative first track.** Both live in the code; neither
replaces the other.

**New code (all additive — the day-grouped path is untouched):**
- `find_duplicates.py` → `data/duplicate_groups.json` (near-dup clusters; strict hash-AND-seq
  criterion). Currently 1 cluster: `LOF5_Transducer_P6161562` + `LOF3_Transducer_P6161563` — note
  the **same transducer is labelled LOF5 in one frame and LOF3 in the other** (a capture-time LOF
  inconsistency; affects stratification only, not masks).
- `splits.lof_stratified_split(rows, fold, k)` — every multi-frame near-dup cluster **pinned to
  train**; the rest bucketed by **(LOF, part)** and round-robin assigned to k bins (stable
  per-stratum offset so tiny strata spread). test = bin `fold`, val = next bin, train = the rest +
  pinned. Verified: no overlap, no lost frames, dups in train, macro% 43–48% across every split.
- `train.py --stratified [--kfolds K]` — K=5 → 60/20/20, K=10 → 80/10/10. Banner warns the number is
  NOT comparable to the day-grouped lineage.

**⚠ TWO DIFFERENT QUESTIONS — never compare the numbers across tracks:**
- **Day-grouped LOGO** holds out a whole capture day → generalisation to a **new dive/conditions**
  (conservative; higher variance; the honest deployment estimate if a day ≈ a new vessel/site).
- **Stratified k-fold** draws every split from all days → generalisation to **new ships/organisms
  WITHIN surveyed conditions** (easier; lower variance; numbers run higher BY DESIGN).
- A stratified number sitting above a grouped one is the protocol, not a capability gain.

**STRATIFIED 10-FOLD (80/10/10), 150 epochs, 474 frames, all levers off:**

  | fold | macro IoU | ship IoU | best ep |   | fold | macro IoU | ship IoU | best ep |
  |------|-----------|----------|---------|---|------|-----------|----------|---------|
  | 0 | 0.517 | 0.966 | 62  | | 5 | 0.676 | 0.942 | 135 |
  | 1 | 0.488 | 0.975 | 128 | | 6 | 0.632 | 0.968 | 105 |
  | 2 | 0.606 | 0.978 | 146 | | 7 | 0.623 | 0.971 | 71  |
  | 3 | 0.557 | 0.951 | 33  | | 8 | 0.542 | 0.980 | 143 |
  | 4 | 0.666 | 0.966 | 116 | | 9 | 0.519 | 0.986 | 147 |

  **macro IoU 0.583 ± 0.067** (sample sd) · **ship IoU 0.968 ± 0.013** · range 0.488–0.676.
  Tags `_s10f0..9`; log `data/strat10_all.log`. (60/20/20 5-fold was started first, stopped after
  fold 0 at Peter's call to go 80/10/10 for more train data — no 5-fold numbers were recorded.)

- **Variance roughly HALVED in relative terms** — day-grouped was sd ≈27% of mean (0.462 ± 0.126);
  stratified is sd ≈11% (0.583 ± 0.067). **Confirms Peter's hypothesis** that much of the LOGO
  spread was exam-difficulty (which day), not model instability.
- **The residual ±0.067 is now TRAINING/SELECTION noise, not exam difficulty** — every fold is a
  statistically identical exam, so the leftover wobble cannot be difficulty. The **best-epoch column
  swings ep 33 → ep 147**, the fingerprint of the small (~21-macro-frame) 10-fold val being a noisy
  selector. **This is the direct evidence that smoothing the val criterion is the next real lever**
  — it is the last thing between here and a tight number. (Cost of 80/10/10: val shrank from 42 →
  ~21 macro frames. The tradeoff was taken deliberately to raise train to 80%.)
- **Ship rock-solid on the stratified track too** — 0.968 ± 0.013.
- **Split-proportion reasoning worth keeping:** in k-fold you are NOT sacrificing test — across k
  folds every frame is tested exactly once (100% coverage, pooled). The only genuine per-fold
  holdout is VAL. And a k-fold number is a *mildly pessimistic* estimate of a full-data model, since
  each fold trains on <100% — err-safe direction. The deployable model would train on all data
  (`--all`), so "only train on 80%" never applies to what you ship.

**Cosmetic bug fixed post-run:** `report_test` labelled every non-ungrouped run "grouped", so the
stratified log/panels read `TEST (grouped, …)`. Now takes an explicit `kind`
(stratified/grouped/ungrouped). The already-written `_s10f*` panels/curves still say "grouped" —
re-render if any go in the writeup.

**Open / next (supersedes the 2026-07-22 list; stratified track added):**
1. **Smooth the val checkpoint criterion** (moving-average / top-k mean of val macro IoU). Both
   tracks show best-epoch thrash; at 10-fold it is the dominant residual variance. Do this before
   any loss A/B on either track.
2. **Re-run day-grouped 5-fold LOGO on the CURRENT 474 labels** — the 0.462 is on superseded labels
   (pre macro-correction) and is the conservative headline that belongs beside the stratified one.
3. **Per-LOF-band IoU** on both tracks — decompose the means, quantify the "big blobs are easy"
   area-weighting confound rather than just flagging it.
4. **Key experiment** (naive vs amodal cover-MAE) on the overhang subset — still undemonstrated;
   flickered on day-grouped fold 3 only.
5. Only then A/B Tversky → oversampling → focus crops, one variable at a time.
6. GT: the LOF5/LOF3 transducer LOF inconsistency (`P6161562/563`); the older 4 LOF5 rudders +
   `LOF3_Dock_Block_P6140301` are still unexamined.

---

**2026-07-25 — Colour-space × illumination-correction ablation WIRED as a 2×3 factorial.
STAGED, NOT RUN. Dataset now 496 frames.**

*A setup session, no experiment yet — Peter paused before launch. Data grew 474 → 496 labelled
frames / 234 macro (47% of frames are now macro-bearing). All code below is additive; every
off-state reproduces current behaviour.*

- **The long-parked colour-space + flat-field ablation is now a clean 2×3 factorial:**
  `COLOUR_SPACE ∈ {LAB, HSV, RGB}` × correction ∈ {on (homomorphic log), off (raw)}. Two axes:
  LAB/HSV/RGB (all corrected) = the colour-space effect; **RGB-corrected vs raw-RGB = the
  illumination-correction effect isolated in one space** (cleaner than corrected-LAB vs raw-RGB,
  which confounds representation *and* correction).
- **⚠ `raw-LAB` / `raw-HSV` did not exist before today.** `PREPROCESS=False` used to short-circuit
  to raw *RGB* and ignore COLOUR_SPACE, so all three raw arms would have collapsed into one.
  `preprocess_image` now still encodes into the chosen space when correction is off. Also fixed a
  latent **default-arg binding trap**: `preprocess`/`colour_space`/`chroma_norm` resolve from config
  at call time (default `None`), so a runtime override actually reaches `compute_norm_stats` —
  previously the import-time default would have computed NORM stats under the *wrong* flag while
  training used the right one (silently mismatched inputs vs stats — the exact bug class this file
  keeps warning about).
- **⚠ `train.py` / `viz.py` / `checkpoint.py` hardcoded `preprocess=True`,** which silently defeated
  the documented `PREPROCESS=False` one-flag raw ablation. Now routed through `C.PREPROCESS`. The
  correction on/off flag is persisted in the checkpoint (`preprocess.apply`) and restored by
  `checkpoint.py`, so raw checkpoints reload with the right inputs.
- **Arms are set purely via CLI** (`--colour-space {LAB,HSV,RGB}`, `--raw`) — config.py is never
  edited, each run is a clean subprocess, and NORM stats + pos_weight recompute on that run's train
  split, so inputs and stats always match the arm. Verified: 6 distinct valid inputs, correction
  touches only L in LAB (means 132.5→111.9, A/B identical), raw arms equal a plain colour convert.
- **NEW split scheme `--holdout-split`** (`splits.lof_stratified_split(holdout_split=True)`): hold
  out ONE of k stratified bins and split it val/test → **80/10/10 at k=5**, a compute-efficient
  alternative to k=10 that keeps 80% train at the cost of **n=5 and 50% test coverage**. Peter's call
  for the ablation (over standard k=5's 60/20/20, which sacrifices train data for no gain here).
  Validated: exact partition (no lost/overlapping frames), macro balanced **44–49%** across every
  train/val/test, dups pinned to train, 50% disjoint test coverage.
- **`run_ablation.py`**: 6 arms × 5 holdout-split folds × 250 epochs = **30 runs**, fold-major order
  (an interruption leaves complete *paired* arm sets for finished folds), **resumable** (skips any run
  whose log already ends in a TEST line), writes `data/ablation/summary.csv` + a per-arm mean±sd table.
- **Measured pace this session: ~4.8 s/epoch** + ~78 s fixed overhead/run on the 4080 at 496 frames /
  512 / bs6, isolated by subtracting a 4- and 14-epoch run. → 250-epoch run ≈ **21.5 min**, the 30-run
  ablation ≈ **~11 h**. Notably ~2× faster than the old ~10 s/epoch @ 297-frame reference (likely torch
  2.12/cu130) — this is the current number.
- **⚠ NOTHING HAS RUN.** No ablation numbers exist yet. Launch = `.\.venv\Scripts\python.exe -u
  run_ablation.py` (background). This will be a **second stratified-track result** and is NOT
  comparable to the day-grouped LOGO lineage.
- **Report framing to keep:** RGB arms carry an ImageNet-pretraining advantage independent of
  information content — keep RGB as the arm to beat and *state* the confound. The photometric augs
  (brightness/contrast/gamma/shadow) are RGB-designed but applied in *every* space; that is consistent
  with the existing LAB baseline, so it is a **shared** confound across arms, not a per-arm one.
- **Housekeeping:** pruned 22 redundant checkpoints (`proof`/`proof2`, `ungrouped`, `strat0`, and the
  `last_fold*`/`last_s10f*` duplicates of reported `best_*` folds — we report best-val→test only) and 6
  stale panels (proof panels + `dedup_*` renders). Peter then **deleted the remaining `best_fold*` +
  `best_s10f*` result checkpoints and ALL `data/*.png` panels** ahead of re-running — so the 0.462 LOGO
  and 0.583 stratified numbers now survive **only as log entries**; ⚠ **any read-only re-analysis that
  needed those checkpoints (e.g. per-LOF-band IoU against `best_fold*`/`best_s10f*`) now requires
  retraining first.** On disk only `best.pt`/`last.pt` (old diagnostic defaults) + `last_prefill*` (the
  `--all` tools) remain.
- **`train.py --outdir <dir>`** (new) collects a run's best/last checkpoints + curve + panels in ONE
  folder (default keeps the old layout: checkpoints in root, panels in `data/`). `run_ablation.py` points
  every run at **`data/ablation/`**, so the whole ablation is self-contained there — `best_<arm>_f<n>.pt`,
  panels/curves, per-run `<arm>_f<n>.log`, `master.log`, `summary.csv` — with each run's redundant
  `last_*.pt` pruned. Verified: artifacts land in the folder, nothing spills into root/`data/`.

**Open / next (the 2026-07-24 list still stands; this session only added tooling):**
0. **Launch `run_ablation.py`** when ready (~11 h) → the colour-space × correction table. Then fold it
   into the writeup as its own (stratified, k=5 holdout-split) row.
1. Everything on the 2026-07-24 list (smooth val criterion; re-run day-grouped LOGO on 496 labels;
   per-LOF-band IoU; the naive-vs-amodal key experiment; loss A/B; GT checks) is unchanged.

---

**2026-07-26 — Ablation RAN; label-contradiction + resolution diagnostics; os=8/1024 tooling.**
**Headline: the macro plateau is NOT a contradiction ceiling — it's mostly RESOLUTION + a modest
~7% slime↔macro ambiguity; model capacity is fine.** Data unchanged (496 frames / 234 macro).

*A `train_MACRO_IoU` curve was added to `train.py` first (per-epoch every 5, plus an end-of-run TRAIN
fit line with the train↔test gap) — a diagnostic, never a capability number. Then the 2×3 ablation
staged on 07-25 ran to completion, followed by the full `label-contradiction-diagnostics.md` battery
and a resolution study.*

**COLOUR-SPACE × CORRECTION ABLATION — stratified k=5 holdout-split (80/10/10), 496 frames, 250 ep,
best-val→test, 30 runs / 10.7 h.** A SECOND stratified-track result; NOT comparable to day-grouped LOGO.

  | arm | test macro IoU | train (fit) | | arm | test macro IoU | train (fit) |
  |---|---|---|---|---|---|---|
  | LAB-corr | 0.594 ± .054 | 0.742 | | LAB-raw | 0.633 ± .025 | 0.738 |
  | HSV-corr | 0.593 ± .051 | 0.701 | | HSV-raw | 0.613 ± .031 | 0.713 |
  | RGB-corr | 0.608 ± .058 | 0.727 | | **RGB-raw** | **0.641 ± .043** | 0.736 |

  Ship IoU 0.96–0.98 on every arm (arm-independent, as expected).
- **Correction OFF slightly beats ON:** raw mean 0.629 vs corrected 0.598 (**+0.031**); paired per-fold
  ×space deltas agree (LAB +0.039, HSV +0.021, RGB +0.032 — raw wins in all three spaces). ⚠ **within
  noise** (fold-level paired t p≈0.11, n=5; carried by folds 0 & 4). And this WITHIN-condition test is
  where flat-fielding has least to prove (lighting ~constant across stratified folds); its OOD value
  must be judged on the day-grouped LOGO track. **Do NOT conclude correction is useless** — say
  "within surveyed conditions, neutral-to-slightly-negative."
- **Colour space weak:** RGB 0.625 ≈ LAB 0.614 > HSV 0.603 (spread < per-arm sd). RGB's edge is
  confounded by the ImageNet-pretraining match — **RGB-raw (closest to what the encoder was pretrained
  on) is the best arm**; state that confound, don't claim RGB is intrinsically more informative.
- **Train metric readout:** train ~0.72–0.75 on ALL arms (equal capacity to fit); every arm difference
  is generalisation. Corrected arms overfit slightly more (train↔test gap ~0.125 vs raw ~0.100).
- ⚠ **val-selection noise:** best_ep scattered 109–247 — smoothing the val criterion is still the
  dominant residual and remains open.
- Artifacts in `data/ablation/`. Also `viz_colourspace_panels.py` → `data/ablation/colourspace_panels/`
  (5-col original | illumination-adj | in-colourspace | GT | pred; raw arms render a black amber-labelled
  "N/A" illumination column; RGB shown naturally, LAB/HSV as false-colour raw tensors).

**LABEL-CONTRADICTION DIAGNOSTICS — is the macro plateau a contradiction ceiling? Verdict: NO.**
- **Test E — memorisation** (`test_e_overfit.py`; 12 macro frames spanning 546–281k px, LOF 2×3/3×5/4×1/
  5×3; no aug, no weight decay, 400 ep): **real 0.926 in-sample, rolled-label control 0.991.** Both high
  ⇒ capacity / optimisation / gross-contradiction are NOT the ceiling; solid macro IS fittable. The
  real-vs-control gap **~0.065** is a within-set label-hardness signal (≈ Test A's 7%). ⚠ micro
  (area-weighted) IoU ⇒ dominated by the big-macro frames, so it certifies *solid* macro fits; the tiny
  frames can still fail (that's Test D). Encoder confirmed fully trainable (no freeze).
- **Test D — boundary vs size** (`test_d_boundary_sweep.py`; LAB-corr, pooled OOF): strict micro macro
  IoU **0.595** (matches the ablation → cross-check ✓). Boundary-band exclusion barely helps
  (**+0.046 @ 5 px**) ⇒ NOT boundary precision. Size-stratified per-image IoU: **<2k px 0.017 · 2–10k
  0.321 · 10–50k 0.510 · 50k+ 0.638** ⇒ the deficit is small-object / **resolution**.
- **Test A — superpixel k-NN contradiction rate** (`test_a_contradiction.py`; SLIC ~300/frame, hull-only,
  ≥0.8 macro→macro / ≤0.2→bg / else discard; **STOCK ImageNet** resnet50 layer2+layer3 mask-avg-pooled,
  cosine k-NN; needs scikit-image). 108,458 hull superpixels (4,964 macro). **Within-image 1-NN
  macro→bg = 7.2%** — condition-controlled (same frame ⇒ lighting/turbidity/vessel fixed) = the clean
  number (low end of the "meaningful" 5–20% band). Cross-image macro→bg 45% but **inflated** by
  imaging-condition variance in the stock encoder AND the 20× bg base rate (a random macro sp would have
  a bg 1-NN ~95% of the time ⇒ 45% actually means macro clusters far better than chance). Overall 1-NN
  3.5% is the wrong lens (bg-dominated). Pair montages (`data/diagnostics/test_a_pairs/`,
  `contact_sheet.png` + `contact_sheet_large.png`): a real fraction are genuine texture-similar
  opposite-label (fine filamentous/turf = the slime↔macro continuum), some are looser lookalikes ⇒
  **curate the 3–4 clearest for the thesis; report 7.2%, NOT 45%.**
- **Synthesis (reportable):** contradiction is real but **modest, ~7%** — two independent estimates
  converge (A within-image 7.2%, E real-vs-control gap 6.5%). The DOMINANT deficit is **resolution /
  small-object**; **capacity is fine** (E 0.926). This is a stronger, honester story than "it's all
  contradiction" and it feeds the §12 "measurement is the finding" + per-image ≠ vessel-LoF argument.

**RESOLUTION STUDY — the ~¼-res logit grid is the small-object bottleneck.**
- Mechanism: resnet50 downsamples ×16 (four stride-2 steps) → ASPP at /16 (32² for 512 in); DeepLabV3+
  decoder draws logits at **/4 (128²)** then bilinear ×4 to 512. Finest *learned* decision = 4-input-px
  cells ⇒ sub-4px macro is unrenderable; IoU on small objects then collapses (boundary is most of a
  small object).
- **Higher-res inference sweep** (`test_hires_inference.py`; existing 512-trained LAB-corr weights,
  512/768/1024, size-stratified micro):

  | area@512 | @512 | @768 | @1024 |
  |---|---|---|---|
  | 0–2k | 0.053 | 0.107 | **0.139** |
  | 2–10k | 0.327 | 0.416 | 0.411 |
  | 10–50k | 0.496 | 0.510 | 0.470 |
  | 50k+ | 0.655 | 0.644 | 0.617 |
  | overall | 0.595 | 0.594 | 0.556 |

  Small bin ↑ monotonically (resolution confirmed); large bin ↓ (train/infer **scale mismatch** on
  512-trained weights — BN stats + fixed ASPP dilations). **768 = sweet spot** (small/mid up, overall
  flat); 1024 net-negative overall (area-weighted, large-dominated). Proper fix = train at the target
  res, or **output_stride=8** (finer grid learned, not extrapolated at inference).
- **Epoch budget:** val macro plateaus ~ep130–150 (fast rise <30, noisy climb 30–120, flat after);
  best_ep scatter 109–247 is noise on the plateau, not late learning; train keeps climbing = overfit.
  ⇒ ~150 ep captures the gain, and **bs2 hi-res runs plateau even earlier (~ep80–120)** (3× steps/epoch).

**os=8 / higher-res TOOLING (all additive; off-state reproduces current behaviour).**
- `config.py`: `ENCODER_OUTPUT_STRIDE=16`, `DECODER_ATROUS_RATES=(12,24,36)`, `BATCH_SIZE=6`.
- `model.py build_model` passes `encoder_output_stride` + `decoder_atrous_rates`.
- `train.py`: `--crop-size` / `--output-stride {8,16}` (auto-doubles ASPP rates to 24/48/72 at os=8) /
  `--batch-size`. Arch persisted in the checkpoint (`arch` dict) and restored by `checkpoint.py`, so a
  hi-res checkpoint rebuilds AND evaluates at its trained resolution. `augment.py` resolves crop from
  config at call time.

**HI-RES / os=8 INVESTIGATION — concluded 2026-07-28: no clean whole-model win; resolution stays a
mechanism-level finding + future work.** Tested LAB-raw fold0 at 512/768/1024 input with os=8
(`data/ablation_hires/`), size-stratified vs the 512/os16 baseline (fold0 overall **0.651**):

  | fold0 overall macro IoU | baseline 512/os16 | 512/os8 | 768/os8 | 1024/os8 |
  |---|---|---|---|---|
  |  | **0.651** | 0.619 | 0.577 | 0.573 |

- **⚠ BN-at-bs2 breaks training — the key gotcha.** 1024/os8 forces batch size 2 on the 16 GB 4080;
  BatchNorm can't estimate stats at bs2 → val thrashes, model UNDERFITS (train 0.591 vs baseline 0.738,
  ship 0.891). **Fix = bs ≥ 4:** 768/os8 bs4 and 512/os8 bs6 both trained cleanly (train ~0.72–0.73,
  ship ~0.97). Not an epoch problem — a batch/BN problem.
- **All os=8 variants land at-or-below baseline; 512/os8 (0.619) is closest = statistically TIED**
  (−0.032, inside the ±0.06 single-fold val-selection noise; the 768 run's val→test gap was 0.12).
  Per-bin size patterns are INCONSISTENT across the configs (each config's worst bin differs) ⇒ noise,
  not a resolution signal. On 496 frames at single-fold, the resolution effect is **below the noise
  floor** — sub-resolution fouling is too small a fraction of the area-weighted metric to move it.
- **Verdict:** headline stays **RGB-raw 512/os16 (0.641)**. Report resolution as a proven MECHANISM
  (Test D size-strat + the inference sweep) whose retrain remedy showed **no net win at this scale** — a
  rigorous negative result. `output_stride` = the internal semantic grid (/8 = 64² vs /16 = 32² at 512
  input) via dilated convs; the output logit grid stays /4 (128²) unless the INPUT is raised (768→192²,
  1024→256²).
- **RUNNING (overnight, 2026-07-28) to settle it with paired 5-fold means instead of single folds:**
  RGB-raw + LAB-raw × 5 folds @ **512/os8/bs6/150 ep** (`run_os8.py` → `data/ablation_os8/`, ~5–7 h).
  Compare against the 512/os16 ablation means (LAB-raw 0.633 ± .025, RGB-raw 0.641 ± .043).

**Open / next (supersedes the 2026-07-25 list):**
1. **Score the `run_os8.py` 512/os8 5-fold overnight** (paired vs os16 baseline means). The single-fold
   hi-res investigation concluded ~tied; the 5-fold means will confirm/deny at lower variance. If also
   tied, close resolution as future work and keep the 512/os16 headline.
2. **Smooth the val checkpoint criterion** — dominant residual variance on every track (best_ep scatter).
3. Re-run day-grouped LOGO on the 496 labels (the 0.462 is on superseded pre-correction labels).
4. Key experiment (naive vs amodal cover-MAE) on the overhang subset — still undemonstrated.
5. Thesis write-up: report contradiction ~7% + the resolution decomposition + the ablation table
   (separate stratified row) + the hi-res variant; frame per §12 (characterising the data IS a result).

---

**2026-07-28 — os8 5-fold CLOSED (tied); object-size decomposition; label-consistency stat;
first OUT-OF-DOMAIN evidence (unlabelled GoPro video) — and the in-domain ranking does NOT survive it.**

*Data unchanged (496 frames / 234 macro). No retraining except the overnight os8 run staged on 07-26.*

**1. os=8 five-fold — TIED with os16. Resolution closes as future work.**

  | arm | 512/os8 (new) | 512/os16 (07-26) | paired delta |
  |---|---|---|---|
  | LAB-raw | 0.626 ± 0.022 | 0.633 ± 0.025 | −0.007 (t = −0.47) |
  | RGB-raw | 0.632 ± 0.050 | 0.641 ± 0.043 | −0.008 (t = −0.65) |

  Pooled n=10: **−0.008 ± 0.030, t = −0.83, p ≈ 0.43**, sign split 4:6. Train macro IoU 0.69–0.76 and
  ship 0.964–0.981 on every os8 run ⇒ these trained cleanly at bs6, which retroactively confirms the
  07-26 1024/os8 failure was **BN-at-bs2**, not os=8. **HEADLINE STAYS RGB-raw 512/os16 = 0.641.**

**2. Object-size decomposition (`compare_stride_size.py`) — os8 DOES trade small for large, and that
trade quantitatively explains the tie.** Per-object recall (paired per fold, 2 arms × 5 folds):

  | object area | distinct objs | share of macro px | os16 → os8 | Δ |
  |---|---|---|---|---|
  | <0.5k px | 871 | 3.0% | 0.343 → 0.365 | **+0.023** |
  | 0.5–2k | 285 | 5.8% | 0.573 → 0.594 | **+0.021** |
  | 2–10k | 145 | 13.1% | 0.737 → 0.740 | +0.005 |
  | 10–50k | 52 | 23.1% | 0.766 → 0.760 | +0.001 |
  | 50k+ | **26** | **55.1%** | 0.843 → 0.825 | **−0.021** |

  Area-weighted contributions sum to **−0.0091** against an observed pooled recall change of −0.009 —
  the decomposition closes exactly. **26 objects hold 55% of all macro pixels; 871 hold 3%.**
  Size-profile contrast (difference-in-differences per fold, which cancels each run's global
  val-selection offset): **+0.041 ± 0.061, t = +2.12, 8/10 positive** — suggestive, NOT established
  (units are 2 arms over the same 5 folds, so effective n ≈ 5; per-arm t ≈ 1.5). ⚠ Pooled object
  counts in the tool's output **double-count** (each GT object scored under both arms).
  Controls: pred/GT area 1.00 vs 1.01 and *fewer* false small components (632 vs 791) ⇒ the
  small-object gain is real, not a bias shift.

**3. ⚠⚠ `checkpoint.restore_config()` ARCHITECTURE INHERITANCE BUG — still unfixed in `checkpoint.py`.**
  It falls back to *whatever config currently holds* for any key a checkpoint lacks. The 07-26 ablation
  checkpoints predate the `arch` key (`arch = None`), so loading an os16 checkpoint **after** an os8 one
  inherits `output_stride=8` and atrous `(24,48,72)`. **Dilation is not a weight SHAPE, so
  `load_state_dict` succeeds silently** and os16 weights run through an os8 schedule.
  **Measured cost: −0.077 pooled macro IoU (0.635 → 0.560), with nothing odd in the output.**
  Worked around locally in `compare_stride_size.py` (pristine-config snapshot + reset before every load
  + an assert on the rebuilt stride). **The durable fix is to make `arch = None` mean the pre-`arch`
  defaults (512 / 16 / 12-24-36), NOT "keep the last checkpoint's".** Any diagnostic looping over
  checkpoints of mixed vintage is exposed until then.

**4. FIRST OUT-OF-DOMAIN EVIDENCE — 8 unlabelled GoPro videos** (`C:\Users\Peter\Downloads\Rec hull
fouling videos`, Aug 2025, 1920×1440, 34,324 frames). Different camera and campaign from the June
`P6xxxxxx` training frames ⇒ genuinely unseen. **Qualitative only — no labels, so no number here is a
score.** New tool `infer_video.py` (multi-arm panes, legend, agreement map, banded probability heatmap).

- **⚠ THE IN-DOMAIN RANKING DOES NOT SURVIVE A CAMERA CHANGE.** The six ablation arms span just
  **0.047** of test macro IoU (0.594–0.641, "within noise"). On one 3.2-min video they report mean
  coverage from **0.15% to 17.84%** — a ~100× spread in the deliverable quantity — and on sampled
  frames **no pixel is called macro by all six**.

  | arm | in-domain IoU | OOD median cover % | frames with macro |
  |---|---|---|---|
  | HSV-corr | 0.593 | 12.60 | 94% |
  | LAB-corr | 0.594 | 0.00 | 47% |
  | RGB-corr | 0.608 | **0.00** | **3%** |
  | HSV-raw | 0.613 | 13.65 | 96% |
  | LAB-raw | 0.633 | 2.63 | 62% |
  | RGB-raw | **0.641 (best)** | 0.00 | 47% |

- By eye: **HSV over-calls** (fires on turbidity/backscatter — paints ~6–9% cover on visibly clean
  hull), **RGB-corr is near-inert**, **LAB-raw looks most plausible**. ⚠ **That is eyeball judgement on
  unlabelled footage, and it INVERTS the in-domain ranking.** Do not promote it to a claim.
- **RGB's OOD failure is UNDER-CONFIDENCE, not confident error.** All 5 RGB folds sit below all 5 LAB
  folds (perfect separation ⇒ arm-level, not a fold outlier). RGB p99 0.839–0.972 vs LAB 0.993–0.998;
  **RGB at thr 0.03 recovers the same 15–34% band LAB reaches at 0.5** — the 2026-07-17 fringe
  mechanism, far more severe OOD. ⚠ Do NOT retune the threshold against unlabelled eyeballs.
- **⚠ HYPOTHESIS TESTED AND REFUTED: there is no colour cast.** Per-channel means in units of each arm's
  own training σ: LAB ‖shift‖ **0.14** (its own in-domain test set: 0.12); RGB **0.08** (in-domain
  **0.16**). RGB is *closer* to its training distribution than its own test split. The "GoPro processing
  shifts RGB off-distribution" story is dead — do not resurrect it.
- **Live hypothesis (UNTESTED): normalisation gain.** Stored σ — LAB `[0.176, 0.041, 0.076]` ⇒ a/b
  amplified **13–24×** vs L at 5.7×; RGB `[0.198, 0.174, 0.209]` ⇒ all ~5× uniform. The spaces are an
  invertible transform (identical information) but **after normalisation they weight it differently**;
  LAB hands the net a chroma-amplified signal. Test: replace a/b with training means and see whether
  LAB collapses to RGB-like output.
- **⚠ The failing arm CHANGED between videos** (RGB-raw hedged on GH012467; RGB-corr collapsed on
  GH012433) ⇒ **per-checkpoint OOD brittleness, not a clean "colour space X is robust" story.**
- **⚠ Coverage maxima of 94–99% alongside medians near 0** in several videos — either genuine full-cover
  close-ups or **amodal denominator collapse** when predicted ship area goes small. Unresolved; it would
  undermine coverage independently of the macro head. Worth checking.
- **Actionable:** labelling **20–30 frames** of this footage converts all of the above into a real OOD
  number with the existing metrics unchanged. Highest-value next data task.

**5. LABEL CONSISTENCY — new, thesis-ready (`test_a_similarity.py`).** Test A asked "does my nearest
neighbour disagree?"; this asks the defensible version: among within-image hull-superpixel pairs that
are **≥τ similar in appearance**, how often do they carry opposite labels — against the chance rate for
the same pair set (`2·n1·n0/(n(n−1))`, computed per image).

  | τ | macro-involving pairs | contradictory | chance | ratio |
  |---|---|---|---|---|
  | ≥0.80 | 23,740 | **19.6%** | 57.1% | 0.34 |
  | ≥0.90 | 498 | **4.0%** | 64.0% | **0.06** |
  | ≥0.95 | 6 | 0.0% | 66.2% | — |

  **16× more consistent than chance at τ≥0.90.** Converges with the two existing estimates (within-image
  1-NN **7.2%**, Test E real-vs-control gap **6.5%**) ⇒ **contradiction ~4–8%**, low end of the 5–20%
  "meaningful noise floor" band. ⚠ **It is an UPPER BOUND on annotator inconsistency, not an error
  rate** — it also absorbs genuine ambiguity (the slime↔macro continuum has no defensible edge) and
  encoder error. Embeddings cached at `data/diagnostics/test_a_embeddings.npz` ⇒ re-runs are instant.

**6. GoPro decode gotcha (cost an hour).** OpenCV's ffmpeg reader aborts on GoPro's GPMD telemetry
stream after 4096 packet attempts and **stops dead ~15 frames in, SILENTLY** — a valid short MP4 with
plausible coverage stats and no error. `OPENCV_FFMPEG_READ_ATTEMPTS` must be set **before the
interpreter starts**: neither `os.environ` nor `SetEnvironmentVariableW` reaches the DLL's CRT copy from
inside a running process (both tried, both failed). `infer_video.py` relaunches itself once, and prints
`DECODE TRUNCATED` as a backstop. **`GH012396.MP4` is corrupt past frame 566/3839** — seeking past it
recovers nothing; a remux needs ffmpeg/PyAV/imageio-ffmpeg, none of which are installed.

**New tooling:** `compare_stride_size.py` (paired stride×object-size), `compare_arms_panel.py`
(two arms, same frames, rule-based frame choice), `infer_video.py`, `test_a_similarity.py`.

**Open / next (supersedes the 2026-07-26 list):**
1. **Fix `checkpoint.restore_config()`** (item 3) — silent, measured at −0.077, affects every diagnostic.
2. **Smooth the val checkpoint criterion** — still the dominant residual variance on every track.
3. Re-run day-grouped LOGO on the 496 labels (0.462 is on superseded pre-correction labels).
4. Key experiment (naive vs amodal cover-MAE) on the overhang subset — still undemonstrated.
5. Label 20–30 OOD frames → turn §4 from observation into measurement.
6. Check the 94–99% coverage maxima for denominator collapse.
