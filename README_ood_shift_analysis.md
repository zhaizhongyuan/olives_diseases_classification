# OLIVES ViT shift-analysis script

This script loads a trained OLIVES disease-classification ViT checkpoint, builds a feature reference bank from the clean training split, applies synthetic image-quality shift to the clean OLIVES test split, and then scores the corrupted images with two post-hoc OOD signals:

- **Energy score** from the classifier logits (`higher = more OOD`)
- **Feature-space cosine distance** to the clean training distribution (`higher = more OOD`)

It also saves the **corrupted images that are still high-confidence but are flagged as high-OOD** by either energy or cosine distance.

## Files

- `olives_vit_ood_shift_analysis.py`
- outputs written under your chosen `--output-dir`

## What it does

1. Loads `gOLIVES/OLIVES_Dataset`, config `disease_classification`
2. Rebuilds the same eye-level train/val/test split used by the OLIVES ViT repo
3. Builds a clean feature bank from the **training** split
4. Scores:
   - clean **validation** split (for OOD thresholds by default)
   - clean **test** split
   - corrupted **test** split
5. Applies the following synthetic acquisition degradations during inference:
   - `blur`
   - `noise`
   - `contrast`
   - `slice_corruption`
6. Saves:
   - `ood_shift_summary.json`
   - `per_corruption_ood_metrics.csv`
   - `clean_test_scores.csv.gz`
   - `corrupted_test_scores.csv.gz`
   - `high_confidence_high_ood_examples.csv`
   - side-by-side PNG panels for the top suspicious examples
   - optional histograms/scatter plots if `--save-plots` is used

## Example usage

From your machine / cluster:

```bash
python olives_vit_ood_shift_analysis.py \
  --checkpoint /path/to/checkpoint_best_temp_scaled.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/ood_shift_eval \
  --save-plots
```

If you want a quicker smoke test first:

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

## Important knobs

- `--cosine-reference knn_bank` (default): nearest-neighbor cosine distance to the training feature bank
- `--cosine-reference class_centroid`: cheaper but weaker alternative
- `--ood-percentile 0.95`: flags energy / cosine values above the 95th percentile of the clean threshold split
- `--confidence-threshold 0.90`: only save cases that are still high-confidence
- `--corruptions ...` and `--severity-levels ...`: choose which synthetic shifts to run

## Suggested run for your argument

To support the claim that calibration is not enough, use your **temperature-scaled checkpoint** from the earlier step as the input checkpoint. Then inspect:

- whether many corrupted images still have `confidence >= 0.90`
- how many of those are nevertheless flagged by `energy` or `cosine_distance`
- the side-by-side saved PNGs in `high_confidence_high_ood_examples/`

That gives you concrete examples of **high-confidence predictions on degraded inputs** that look unlike the training distribution.
