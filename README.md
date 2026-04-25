# OLIVES ViT Calibration and OOD Shift Analysis

This repository contains post-training evaluation utilities for an OLIVES disease-classification Vision Transformer (ViT). The workflow answers two related questions:

1. **Is the trained model calibrated on clean OLIVES validation/test data?**
2. **After calibration, does the model still make high-confidence predictions on degraded or out-of-distribution-looking inputs?**

The recommended flow is:

```text
trained OLIVES ViT checkpoint
        │
        ▼
temperature calibration
        │
        ▼
calibrated inference checkpoint
        │
        ▼
OOD / synthetic shift analysis
        │
        ▼
metrics, plots, score tables, and suspicious high-confidence examples
```

## Repository contents

```text
.
├── calibrate_olives_vit_temperature.py   # Fits/evaluates temperature scaling
├── olives_vit_ood_shift_analysis.py      # Scores synthetic shifts with OOD signals
├── README_temperature_calibration.md      # Original calibration-specific notes
├── README_ood_shift_analysis.md           # Original OOD-specific notes
└── olives_hf_disease_wandb/               # Existing project/output folder
```

## Prerequisites

The scripts assume you already have:

- a trained OLIVES disease-classification ViT checkpoint, typically produced by `train_olives_hf_disease_vit.py`
- the environment/dependencies needed by the OLIVES ViT training code
- access to the OLIVES Hugging Face dataset configuration `gOLIVES/OLIVES_Dataset`, `disease_classification`
- a path to the original OLIVES disease-classification repo/code via `--repo-dir`

Throughout the examples below, replace the placeholder paths with paths on your machine or cluster.

## 1. Temperature calibration

Use temperature calibration first to evaluate whether the checkpoint is already well calibrated and, when needed, save an inference checkpoint with temperature scaling folded into the model head.

### Run calibration

```bash
python calibrate_olives_vit_temperature.py \
  --checkpoint /path/to/outputs/olives_hf_vit/checkpoint_best.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/olives_hf_vit/calibration
```

### What the calibration script does

- reconstructs the same ViT architecture from the checkpoint arguments
- rebuilds the OLIVES eye-level validation/test splits
- computes calibration and classification metrics before calibration
- fits a scalar temperature on the validation split by minimizing negative log-likelihood (NLL)
- reevaluates validation and test splits after scaling
- saves a folded checkpoint with temperature baked into the final head, when saving is triggered

### Calibration outputs

The calibration output directory may include:

```text
temperature_calibration_report.json
reliability_val_before.png
reliability_val_after.png
reliability_test_before.png
reliability_test_after.png
checkpoint_best_temp_scaled.pt
```

Notes:

- `checkpoint_best_temp_scaled.pt` is intended for inference.
- The script clears optimizer/scheduler state in the saved calibrated checkpoint.
- By default, the script treats the model as already well calibrated if both top-label ECE and positive-class ECE are at most `0.02` on the chosen calibration split.
- Use `--force` if you want to save a temperature-scaled checkpoint even when the model already meets that calibration threshold.

## 2. OOD and synthetic shift analysis

After calibration, run the OOD shift analysis with the calibrated checkpoint. This tests whether corrupted OLIVES test images can still produce high-confidence predictions while being flagged as unlike the clean training distribution.

### Run full OOD shift analysis

```bash
python olives_vit_ood_shift_analysis.py \
  --checkpoint /path/to/checkpoint_best_temp_scaled.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/ood_shift_eval \
  --save-plots
```

### Quick smoke test

For a faster first run, limit the number of reference, validation, and test samples:

```bash
python olives_vit_ood_shift_analysis.py \
  --checkpoint /path/to/checkpoint_best_temp_scaled.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/ood_shift_eval_smoke \
  --max-reference-samples 4096 \
  --max-val-samples 1024 \
  --max-test-samples 1024 \
  --save-top-k 25 \
  --save-plots
```

### What the OOD script does

1. Loads `gOLIVES/OLIVES_Dataset` with config `disease_classification`.
2. Rebuilds the same eye-level train/validation/test split used by the OLIVES ViT code.
3. Builds a clean feature reference bank from the training split.
4. Scores clean validation, clean test, and corrupted test examples.
5. Applies synthetic acquisition/image-quality degradations at inference time.
6. Saves summary metrics, per-example score tables, plots, and high-confidence suspicious examples.

### OOD signals

The script computes two post-hoc OOD signals:

- **Energy score** from classifier logits, where higher values indicate more OOD-like behavior.
- **Feature-space cosine distance** to the clean training distribution, where higher values indicate more OOD-like features.

### Supported corruptions

The default synthetic shift types are:

```text
blur
noise
contrast
slice_corruption
```

Use `--corruptions ...` and `--severity-levels ...` to choose which shifts and severities to run.

### Important OOD options

```text
--cosine-reference knn_bank        # default; nearest-neighbor cosine distance to the feature bank
--cosine-reference class_centroid  # cheaper but usually weaker alternative
--ood-percentile 0.95              # flags scores above the 95th percentile of the clean threshold split
--confidence-threshold 0.90        # only saves examples that remain high-confidence
--save-top-k 25                    # controls how many suspicious examples are saved
--save-plots                       # writes optional histograms/scatter plots
```

### OOD outputs

The OOD output directory may include:

```text
ood_shift_summary.json
per_corruption_ood_metrics.csv
clean_test_scores.csv.gz
corrupted_test_scores.csv.gz
high_confidence_high_ood_examples.csv
high_confidence_high_ood_examples/
```

When `--save-plots` is used, the script also saves optional histograms and scatter plots. The `high_confidence_high_ood_examples/` folder contains side-by-side PNG panels for the top suspicious corrupted examples.

## Recommended analysis for the project argument

To support the argument that **calibration is helpful but not sufficient**, use the temperature-scaled checkpoint from the calibration step as the input to the OOD shift analysis:

```bash
python olives_vit_ood_shift_analysis.py \
  --checkpoint /path/to/outputs/olives_hf_vit/calibration/checkpoint_best_temp_scaled.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/ood_shift_eval \
  --save-plots
```

Then inspect:

- whether corrupted images still have `confidence >= 0.90`
- how many high-confidence corrupted images are flagged by `energy` or `cosine_distance`
- the saved side-by-side PNGs in `high_confidence_high_ood_examples/`
- `per_corruption_ood_metrics.csv` to compare degradation types and severities
- `ood_shift_summary.json` for an overall run summary

The strongest qualitative examples are corrupted images that remain high-confidence but are also flagged as high-OOD by energy score, feature-space cosine distance, or both.

## Interpreting the results

Temperature calibration should mainly be interpreted through the reliability plots and `temperature_calibration_report.json`. A successful calibration run can reduce overconfidence on clean validation/test splits, but it does not guarantee robustness to degraded acquisition conditions.

The OOD shift analysis focuses on that second question. If the calibrated model still assigns high confidence to corrupted examples that are far from the clean training feature distribution, those examples are useful evidence that calibration alone does not fully solve distribution shift or image-quality shift.

## Suggested end-to-end run

```bash
# 1. Calibrate the trained checkpoint
python calibrate_olives_vit_temperature.py \
  --checkpoint /path/to/outputs/olives_hf_vit/checkpoint_best.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/olives_hf_vit/calibration \
  --force

# 2. Run OOD shift analysis with the calibrated checkpoint
python olives_vit_ood_shift_analysis.py \
  --checkpoint /path/to/outputs/olives_hf_vit/calibration/checkpoint_best_temp_scaled.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/ood_shift_eval \
  --save-plots
```

## Troubleshooting

### No calibrated checkpoint was saved

If `checkpoint_best_temp_scaled.pt` was not saved, the model may have already met the default calibration threshold. Rerun calibration with `--force` if you still want a folded temperature-scaled inference checkpoint.

### OOD analysis is slow

Start with the smoke-test command above. After confirming the pipeline works, remove the sample limits for the full run.

### Too few suspicious examples are saved

Try lowering the confidence threshold or changing the OOD percentile, for example:

```bash
--confidence-threshold 0.80 --ood-percentile 0.90
```

### Cosine reference bank is too expensive

Use class centroids instead of the k-nearest-neighbor feature bank:

```bash
--cosine-reference class_centroid
```
