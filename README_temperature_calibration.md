# OLIVES ViT temperature calibration

Use the script below against a checkpoint produced by `train_olives_hf_disease_vit.py`.

## Example

```bash
python calibrate_olives_vit_temperature.py \
  --checkpoint /path/to/outputs/olives_hf_vit/checkpoint_best.pt \
  --repo-dir /path/to/olives_diseases_classification \
  --output-dir /path/to/outputs/olives_hf_vit/calibration
```

## What it does

- reconstructs the same ViT architecture from the checkpoint args
- rebuilds the OLIVES eye-level validation/test splits
- computes calibration and classification metrics before calibration
- fits a scalar temperature on the validation split by minimizing NLL
- reevaluates the validation and test splits after scaling
- saves a folded checkpoint with temperature baked into the final head

## Main outputs

- `temperature_calibration_report.json`
- `reliability_val_before.png`
- `reliability_val_after.png`
- `reliability_test_before.png`
- `reliability_test_after.png`
- `checkpoint_best_temp_scaled.pt` (only when saved)

## Notes

- The folded checkpoint is for inference. The script clears optimizer/scheduler state in the saved calibrated checkpoint.
- By default, the script treats the model as already well calibrated if both top-label ECE and positive-class ECE are at most `0.02` on the chosen calibration split.
- Add `--force` to save a temperature-scaled checkpoint even if the model already meets that threshold.
