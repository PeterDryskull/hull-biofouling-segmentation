# Hull biofouling segmentation

Semantic segmentation of macrofouling on underwater ship-hull imagery, producing a
scale-robust, overhang-correct estimate of **hull-fouling coverage**.

Supporting code for a Masters of Robotics and Automation Engineering thesis,
University of Auckland. Imagery supplied by the Cawthron Institute.

## The idea

Coverage is usually computed as `macrofouling ÷ non-ocean`, which breaks whenever
fouling cantilevers out over open water: the overhang inflates the apparent hull
area *and* is counted as cover. The root cause is forcing one label per pixel —
a pixel can genuinely be both "macrofouling is visible here" and "hull is behind
here".

This project predicts **two independent binary masks** (per-channel sigmoid, no
softmax or argmax):

| channel | meaning | role |
|---|---|---|
| `ship` | amodal hull presence — is there hull *behind* this pixel, including hull occluded by fouling growing on it | denominator |
| `macro` | is macrofouling visibly present here, whatever is behind it | numerator |

```
coverage = |macro ∩ ship| / |ship|
```

Macrofouling overhanging open water is `macro ∧ ¬ship`, so it falls out of both
terms — correct, since fouling that is not on the hull is not hull cover. The
decoupling also fixes the denominator collapse at LOF 4–5, where a
clean-hull-pixel denominator nearly vanishes, and lets slime fold in as
`ship=1, macro=0` without needing a slime class.

## Evaluation

Two protocols that answer **different questions**; their numbers are not
comparable and are always reported separately.

- **Day-grouped leave-one-out** — holds out an entire capture day, so it measures
  generalisation to a new dive and new conditions. Conservative, higher variance.
- **LOF/part-stratified k-fold** — every split draws from all days, measuring
  generalisation to new vessels *within* surveyed conditions. Easier by design.

Checkpoint selection and thresholds are chosen on a validation split; the test
split is scored once. Ship IoU is ~0.96–0.98 throughout; macrofouling is the hard
channel and the one to read.

## Layout

```
config.py         channel map, paths, preprocessing + input-space params
dataset.py        HullDataset: read -> illumination-correct -> augment -> tensor
preprocess.py     homomorphic flat-field, norm stats, positive-class weights
augment.py        albumentations factories (2-channel mask aware)
model.py          DeepLabV3+ / ResNet-50, classes=2, raw logits
losses.py         per-channel masked BCE + Dice/Tversky
metrics.py        per-channel IoU, amodal vs naive coverage
splits.py         grouped and stratified splitting
train.py          training loop, AMP, val-selected checkpointing
infer.py          single-image / folder inference + coverage report
export_masks.py   Label Studio brush RLE -> binary mask PNGs + manifest
```

Plus read-only diagnostics (threshold sweeps, calibration probes, label-contradiction
and resolution studies) and figure/panel renderers. `CLAUDE.md` carries the full
build specification and a dated log of every experiment, including the negative
results.

## Reproducing

Requires Python 3.13, PyTorch with CUDA, `segmentation_models_pytorch`,
`albumentations`, `opencv-python`, `torchmetrics`, `scikit-learn`, `scikit-image`.

```powershell
python export_masks.py                    # annotations -> masks + manifest
python preprocess.py                      # dataset normalisation statistics
python -u train.py --stratified --kfolds 5
```

## What is not here

- **Imagery and annotations.** The photographs are Cawthron's and the masks are
  derived from them, so neither is redistributed. `data/manifest.csv` is built
  locally by `export_masks.py`.
- **Model weights.** Roughly 50 checkpoints at ~107 MB each; regenerated from the
  code and the logged configuration.
- Retained under `data/` are the plain-text **run logs and result summaries**,
  which record the configuration and score of every run.
