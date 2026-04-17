# OLIVES Hugging Face disease-classification ViT trainer with W&B logging

This bundle contains only the Hugging Face OCT disease-classification training path.

Files:
- `train_olives_hf_disease_vit.py`: H100-oriented ViT trainer for `gOLIVES/OLIVES_Dataset`, `disease_classification`
- `common_vit.py`: custom ViT backbone using PyTorch SDPA and fused optimizers when available

## What gets logged to Weights & Biases

When you pass `--wandb`, the trainer logs:
- step-level training loss: `train/step_loss`
- running training loss: `train/running_loss`
- learning rate: `train/lr`
- epoch-level train loss: `train/loss`
- epoch-level validation metrics: `val/loss`, `val/accuracy`, `val/balanced_accuracy`, `val/f1`, `val/auroc`
- epoch-level test metrics: `test/loss`, `test/accuracy`, `test/balanced_accuracy`, `test/f1`, `test/auroc`
- throughput and memory: `system/epoch_seconds`, `system/train_samples_per_second`, `system/max_memory_allocated_gb`

The best checkpoint metrics are also written into the W&B run summary.

## Install

```bash
pip install -U torch torchvision datasets pandas scikit-learn pillow tqdm wandb
```

If you want online W&B logging:

```bash
wandb login
```

## Example run

```bash
python train_olives_hf_disease_vit.py \
  --output-dir outputs/olives_hf_vit \
  --img-size 224 \
  --patch-size 32 \
  --embed-dim 768 \
  --depth 16 \
  --num-heads 16 \
  --epochs 50 \
  --batch-size 128 \
  --optimizer adamw \
  --lr 3e-4 \
  --weight-decay 0.05 \
  --warmup-epochs 5 \
  --use-bf16 \
  --compile \
  --class-weighted-loss \
  --wandb \
  --wandb-project olives-hf-disease-vit \
  --wandb-run-name h100-vit-b32-e768
```

## Offline W&B mode

```bash
python train_olives_hf_disease_vit.py \
  --output-dir outputs/olives_hf_vit \
  --wandb \
  --wandb-mode offline
```

## Notes

- The script expects a CUDA GPU and is tuned for a single H100.
- It uses grouped eye-level splits with the paper-style `66 / 10 / 20` eye partition counts.
- The default model matches the paper's published ViT outer shape: patch size 32, depth 16, heads 16.
- The script saves `checkpoint_last.pt`, `checkpoint_best.pt`, periodic epoch checkpoints, `metrics.json`, and `best_metrics.json`.
- The trainer automatically clamps `--num-workers` to the CPU affinity visible to your job, which avoids PyTorch worker-count warnings on cluster allocations.
- Validation/test probability tensors are cast to float32 before NumPy conversion, so BF16 evaluation works correctly.
