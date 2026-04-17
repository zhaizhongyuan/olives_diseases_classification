#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2 as T
from tqdm.auto import tqdm

from olives_hf_disease_wandb.common_vit import OlivesViT, OptimizerConfig, WarmupCosineScheduler, build_optimizer, count_parameters

try:
    import wandb
except ImportError:
    wandb = None


def available_cpu_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


def suggested_num_workers() -> int:
    return min(8, available_cpu_workers())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a ViT on the Hugging Face OLIVES disease_classification subset with optional W&B logging."
    )
    parser.add_argument("--dataset-name", default="gOLIVES/OLIVES_Dataset")
    parser.add_argument("--dataset-config", default="disease_classification")
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/olives_hf_disease_vit"))

    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--in-chans", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attn-dropout", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.1)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=suggested_num_workers())
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=float, default=5.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--mean", type=float, default=0.482)
    parser.add_argument("--std", type=float, default=0.037)
    parser.add_argument("--train-eyes", type=int, default=66)
    parser.add_argument("--val-eyes", type=int, default=10)
    parser.add_argument("--test-eyes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--use-bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="use_bf16", action="store_false")
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--channels-last", action="store_true", default=False)
    parser.add_argument("--class-weighted-loss", action="store_true", default=False)

    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", default="olives-hf-disease-vit")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-tags", nargs="*", default=None)
    parser.add_argument("--wandb-log-interval", type=int, default=10)
    parser.add_argument("--wandb-watch", action="store_true", default=False)
    args = parser.parse_args()
    max_workers = available_cpu_workers()
    if args.num_workers > max_workers:
        print(
            f"Requested --num-workers={args.num_workers}, but only {max_workers} CPU worker slots are available; clamping to {max_workers}."
        )
        args.num_workers = max_workers
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class HFOLIVESDiseaseDataset(Dataset):
    def __init__(
        self,
        hf_dataset: Any,
        indices: np.ndarray,
        transform: T.Compose,
    ) -> None:
        self.hf_dataset = hf_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.hf_dataset[int(self.indices[idx])]
        image = example["Image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("L")
        pixel_values = self.transform(image)
        label = int(round(float(example["Disease Label"])))
        eye_id = int(round(float(example["Eye_ID"])))
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(label, dtype=torch.long),
            "eye_id": torch.tensor(eye_id, dtype=torch.long),
        }


class MetricTracker:
    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.count = 0

    def update(self, loss_value: float, batch_size: int) -> None:
        self.loss_sum += float(loss_value) * int(batch_size)
        self.count += int(batch_size)

    @property
    def average(self) -> float:
        if self.count == 0:
            return 0.0
        return self.loss_sum / self.count


class JsonLogger:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.records: list[dict[str, Any]] = []

    def log(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)


class WandbLogger:
    def __init__(self, args: argparse.Namespace, output_dir: Path) -> None:
        self.enabled = bool(args.wandb)
        self.args = args
        self.output_dir = output_dir
        self.run = None

    def init(self) -> None:
        if not self.enabled:
            return
        if wandb is None:
            raise ImportError("wandb is not installed. Run `pip install wandb` or omit `--wandb`.")
        config = {k: self._jsonable(v) for k, v in vars(self.args).items()}
        os.environ.setdefault("WANDB_DIR", str(self.output_dir))
        self.run = wandb.init(
            project=self.args.wandb_project,
            entity=self.args.wandb_entity,
            name=self.args.wandb_run_name,
            mode=self.args.wandb_mode,
            dir=str(self.output_dir),
            config=config,
            tags=self.args.wandb_tags or None,
        )
        wandb.define_metric("optimizer_step")
        wandb.define_metric("train/step_loss", step_metric="optimizer_step")
        wandb.define_metric("train/running_loss", step_metric="optimizer_step")
        wandb.define_metric("train/lr", step_metric="optimizer_step")
        wandb.define_metric("epoch")
        for split in ("train", "val", "test"):
            for metric in ("loss", "accuracy", "balanced_accuracy", "f1", "auroc"):
                wandb.define_metric(f"{split}/{metric}", step_metric="epoch")
        wandb.define_metric("system/epoch_seconds", step_metric="epoch")
        wandb.define_metric("system/train_samples_per_second", step_metric="epoch")
        wandb.define_metric("system/max_memory_allocated_gb", step_metric="epoch")

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (list, tuple)):
            return [WandbLogger._jsonable(v) for v in value]
        if isinstance(value, dict):
            return {str(k): WandbLogger._jsonable(v) for k, v in value.items()}
        return value

    def watch(self, model: nn.Module) -> None:
        if self.run is not None and self.args.wandb_watch:
            self.run.watch(model, log="gradients", log_freq=max(50, self.args.wandb_log_interval))

    def log(self, payload: dict[str, Any], *, step: Optional[int] = None) -> None:
        if self.run is None:
            return
        clean_payload = {k: self._jsonable(v) for k, v in payload.items()}
        self.run.log(clean_payload, step=step)

    def set_summary(self, key: str, value: Any) -> None:
        if self.run is not None:
            self.run.summary[key] = self._jsonable(value)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def build_transforms(img_size: int, mean: float, std: float, train: bool) -> T.Compose:
    if train:
        return T.Compose(
            [
                T.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomResizedCrop(
                    size=(img_size, img_size),
                    scale=(0.85, 1.0),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(mean=[mean], std=[std]),
            ]
        )
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=[mean], std=[std]),
        ]
    )


def build_eye_splits(hf_dataset: Any, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye_ids = np.asarray(hf_dataset["Eye_ID"], dtype=np.float64)
    labels = np.asarray(hf_dataset["Disease Label"], dtype=np.float64)
    meta = pd.DataFrame({"row_idx": np.arange(len(eye_ids)), "eye_id": eye_ids, "label": labels})
    meta = meta.dropna(subset=["eye_id", "label"]).copy()
    meta["eye_id"] = meta["eye_id"].round().astype(int)
    meta["label"] = meta["label"].round().astype(int)

    eye_level = meta.groupby("eye_id", as_index=False).agg({"label": lambda s: int(s.mode().iloc[0])})
    unique_eyes = eye_level["eye_id"].to_numpy()
    unique_labels = eye_level["label"].to_numpy()

    expected_total = args.train_eyes + args.val_eyes + args.test_eyes
    if len(unique_eyes) != expected_total:
        raise ValueError(
            f"Expected {expected_total} unique eyes from the paper split, but found {len(unique_eyes)}. "
            "Adjust --train-eyes/--val-eyes/--test-eyes if the mirror changes."
        )

    test_ratio = args.test_eyes / expected_total
    train_val_eyes, test_eyes = train_test_split(
        unique_eyes,
        test_size=test_ratio,
        random_state=args.seed,
        stratify=unique_labels,
    )
    train_val_labels = eye_level.set_index("eye_id").loc[train_val_eyes, "label"].to_numpy()
    val_ratio_within_train_val = args.val_eyes / (args.train_eyes + args.val_eyes)
    train_eyes, val_eyes = train_test_split(
        train_val_eyes,
        test_size=val_ratio_within_train_val,
        random_state=args.seed,
        stratify=train_val_labels,
    )

    train_eye_set = set(int(x) for x in train_eyes)
    val_eye_set = set(int(x) for x in val_eyes)
    test_eye_set = set(int(x) for x in test_eyes)

    train_idx, val_idx, test_idx = [], [], []
    for row_idx, eye in zip(meta["row_idx"].to_numpy(), meta["eye_id"].to_numpy()):
        if eye in train_eye_set:
            train_idx.append(int(row_idx))
        elif eye in val_eye_set:
            val_idx.append(int(row_idx))
        elif eye in test_eye_set:
            test_idx.append(int(row_idx))

    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def maybe_limit_indices(indices: np.ndarray, limit: Optional[int]) -> np.ndarray:
    if limit is None or limit <= 0 or limit >= len(indices):
        return indices
    return indices[:limit]


def compute_class_weights(hf_dataset: Any, indices: np.ndarray) -> torch.Tensor:
    labels_all = np.asarray(hf_dataset["Disease Label"], dtype=np.float64)
    labels = np.rint(labels_all[indices]).astype(np.int64)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(hf_dataset: Any, args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_idx, val_idx, test_idx = build_eye_splits(hf_dataset, args)
    train_idx = maybe_limit_indices(train_idx, args.max_train_samples)
    val_idx = maybe_limit_indices(val_idx, args.max_val_samples)
    test_idx = maybe_limit_indices(test_idx, args.max_test_samples)

    train_dataset = HFOLIVESDiseaseDataset(
        hf_dataset,
        train_idx,
        build_transforms(args.img_size, args.mean, args.std, train=True),
    )
    val_dataset = HFOLIVESDiseaseDataset(
        hf_dataset,
        val_idx,
        build_transforms(args.img_size, args.mean, args.std, train=False),
    )
    test_dataset = HFOLIVESDiseaseDataset(
        hf_dataset,
        test_idx,
        build_transforms(args.img_size, args.mean, args.std, train=False),
    )

    common_loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        common_loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        **common_loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    return train_loader, val_loader, test_loader


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_bf16: bool,
    channels_last: bool,
) -> dict[str, float]:
    model.eval()
    tracker = MetricTracker()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    with torch.no_grad():
        for batch in data_loader:
            images = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            probs = logits.float().softmax(dim=-1)[:, 1]
            preds = logits.argmax(dim=-1)

            tracker.update(loss.item(), labels.size(0))
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.detach().float().cpu().numpy())
            all_preds.append(preds.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)

    metrics = {
        "loss": tracker.average,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    best_metric: float,
    args: argparse.Namespace,
) -> None:
    save_model = getattr(model, "_orig_mod", model)
    state = {
        "epoch": epoch,
        "model": save_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": best_metric,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    torch.save(state, path)


def dataset_counts(loader: DataLoader) -> dict[str, int]:
    dataset = loader.dataset
    if not isinstance(dataset, HFOLIVESDiseaseDataset):
        return {"samples": len(dataset)}
    eye_ids = np.asarray(loader.dataset.hf_dataset["Eye_ID"], dtype=np.float64)
    eye_ids = np.rint(eye_ids[dataset.indices]).astype(np.int64)
    return {
        "samples": len(dataset),
        "unique_eyes": int(np.unique(eye_ids).shape[0]),
        "batches": len(loader),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("This script expects a CUDA GPU. The user asked for single-H100 training.")

    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    logger = JsonLogger(args.output_dir / "metrics.json")
    wb = WandbLogger(args, args.output_dir)
    wb.init()

    print("Loading Hugging Face dataset...")
    hf_dataset = load_dataset(
        args.dataset_name,
        args.dataset_config,
        split=args.split,
        cache_dir=args.cache_dir,
    )

    train_loader, val_loader, test_loader = create_dataloaders(hf_dataset, args)
    train_counts = dataset_counts(train_loader)
    val_counts = dataset_counts(val_loader)
    test_counts = dataset_counts(test_loader)

    print(
        f"Train/val/test batches: {len(train_loader)}/{len(val_loader)}/{len(test_loader)} | "
        f"batch_size={args.batch_size}"
    )

    model = OlivesViT(
        img_size=args.img_size,
        patch_size=args.patch_size,
        in_chans=args.in_chans,
        num_classes=2,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path_rate=args.drop_path,
    ).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    param_count = count_parameters(model)

    if args.compile:
        model = torch.compile(model)

    optimizer = build_optimizer(
        model=getattr(model, "_orig_mod", model),
        config=OptimizerConfig(
            name=args.optimizer,
            lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
            fused=True,
        ),
    )

    total_optimizer_steps = math.ceil(len(train_loader) / args.accum_steps) * args.epochs
    warmup_steps = int(total_optimizer_steps * (args.warmup_epochs / max(1, args.epochs)))
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        total_steps=total_optimizer_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    if args.class_weighted_loss:
        class_weights = compute_class_weights(hf_dataset, train_loader.dataset.indices).to(device)
    else:
        class_weights = None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing).to(device)

    best_metric = -float("inf")
    start_epoch = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu")
        getattr(model, "_orig_mod", model).load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", best_metric))
        print(f"Resumed from epoch {start_epoch} with best balanced accuracy {best_metric:.4f}")

    print(f"Trainable parameters: {param_count:,}")
    print(f"Using bf16={args.use_bf16}, compile={args.compile}, optimizer={args.optimizer}")

    wb.set_summary("model/num_parameters", param_count)
    wb.set_summary("data/train_samples", train_counts.get("samples"))
    wb.set_summary("data/val_samples", val_counts.get("samples"))
    wb.set_summary("data/test_samples", test_counts.get("samples"))
    wb.set_summary("data/train_unique_eyes", train_counts.get("unique_eyes"))
    wb.set_summary("data/val_unique_eyes", val_counts.get("unique_eyes"))
    wb.set_summary("data/test_unique_eyes", test_counts.get("unique_eyes"))
    wb.watch(getattr(model, "_orig_mod", model))

    autocast_dtype = torch.bfloat16 if args.use_bf16 else torch.float16
    global_step = 0

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tracker = MetricTracker()
        optimizer.zero_grad(set_to_none=True)
        epoch_start = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)

        for step, batch in enumerate(progress):
            images = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if args.channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            with torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
                loss = loss / args.accum_steps

            loss.backward()
            batch_loss = loss.item() * args.accum_steps
            tracker.update(batch_loss, labels.size(0))

            if ((step + 1) % args.accum_steps == 0) or (step + 1 == len(train_loader)):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if args.wandb and args.wandb_log_interval > 0 and (
                    global_step == 1 or global_step % args.wandb_log_interval == 0
                ):
                    wb.log(
                        {
                            "optimizer_step": global_step,
                            "epoch": epoch + 1,
                            "train/step_loss": batch_loss,
                            "train/running_loss": tracker.average,
                            "train/lr": optimizer.param_groups[0]["lr"],
                        },
                        step=global_step,
                    )

            progress.set_postfix(loss=f"{tracker.average:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        val_metrics = evaluate(model, val_loader, criterion, device, args.use_bf16, args.channels_last)
        test_metrics = evaluate(model, test_loader, criterion, device, args.use_bf16, args.channels_last)
        epoch_time = time.time() - epoch_start
        max_memory_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        train_samples_per_second = len(train_loader.dataset) / max(epoch_time, 1e-8)

        record = {
            "epoch": epoch + 1,
            "train_loss": tracker.average,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_f1": val_metrics["f1"],
            "val_auroc": val_metrics["auroc"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_f1": test_metrics["f1"],
            "test_auroc": test_metrics["auroc"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_time,
            "max_memory_allocated_gb": max_memory_gb,
            "train_samples_per_second": train_samples_per_second,
        }
        logger.log(record)
        wb.log(
            {
                "epoch": epoch + 1,
                "train/loss": tracker.average,
                "val/loss": val_metrics["loss"],
                "val/accuracy": val_metrics["accuracy"],
                "val/balanced_accuracy": val_metrics["balanced_accuracy"],
                "val/f1": val_metrics["f1"],
                "val/auroc": val_metrics["auroc"],
                "test/loss": test_metrics["loss"],
                "test/accuracy": test_metrics["accuracy"],
                "test/balanced_accuracy": test_metrics["balanced_accuracy"],
                "test/f1": test_metrics["f1"],
                "test/auroc": test_metrics["auroc"],
                "system/epoch_seconds": epoch_time,
                "system/max_memory_allocated_gb": max_memory_gb,
                "system/train_samples_per_second": train_samples_per_second,
                "train/lr_epoch_end": optimizer.param_groups[0]["lr"],
            },
            step=global_step if global_step > 0 else None,
        )

        print(
            f"Epoch {epoch + 1:03d} | train_loss={tracker.average:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"test_bal_acc={test_metrics['balanced_accuracy']:.4f} | time={epoch_time:.1f}s"
        )

        last_ckpt = args.output_dir / "checkpoint_last.pt"
        save_checkpoint(last_ckpt, model, optimizer, scheduler, epoch, best_metric, args)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"checkpoint_epoch_{epoch + 1:03d}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_metric,
                args,
            )

        if val_metrics["balanced_accuracy"] > best_metric:
            best_metric = val_metrics["balanced_accuracy"]
            save_checkpoint(args.output_dir / "checkpoint_best.pt", model, optimizer, scheduler, epoch, best_metric, args)
            best_payload = {
                "best_epoch": epoch + 1,
                "best_val_balanced_accuracy": best_metric,
                "test_metrics": test_metrics,
            }
            with (args.output_dir / "best_metrics.json").open("w", encoding="utf-8") as f:
                json.dump(best_payload, f, indent=2)
            wb.set_summary("best/epoch", epoch + 1)
            wb.set_summary("best/val_balanced_accuracy", best_metric)
            wb.set_summary("best/test_loss", test_metrics["loss"])
            wb.set_summary("best/test_accuracy", test_metrics["accuracy"])
            wb.set_summary("best/test_balanced_accuracy", test_metrics["balanced_accuracy"])
            wb.set_summary("best/test_f1", test_metrics["f1"])
            wb.set_summary("best/test_auroc", test_metrics["auroc"])

    print("Training complete.")
    print(f"Best validation balanced accuracy: {best_metric:.4f}")
    best_path = args.output_dir / "checkpoint_best.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location="cpu")
        getattr(model, "_orig_mod", model).load_state_dict(checkpoint["model"])
        final_test_metrics = evaluate(model, test_loader, criterion, device, args.use_bf16, args.channels_last)
        print("Best-checkpoint test metrics:", json.dumps(final_test_metrics, indent=2))
        wb.set_summary("final/test_loss", final_test_metrics["loss"])
        wb.set_summary("final/test_accuracy", final_test_metrics["accuracy"])
        wb.set_summary("final/test_balanced_accuracy", final_test_metrics["balanced_accuracy"])
        wb.set_summary("final/test_f1", final_test_metrics["f1"])
        wb.set_summary("final/test_auroc", final_test_metrics["auroc"])

    wb.finish()


if __name__ == "__main__":
    main()
