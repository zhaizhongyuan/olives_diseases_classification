#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None
from PIL import Image
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
try:
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import v2 as T
except Exception:
    InterpolationMode = None
    T = None
from tqdm.auto import tqdm


def available_cpu_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


class HFOLIVESDiseaseDataset(Dataset):
    def __init__(self, hf_dataset: Any, indices: np.ndarray, transform: T.Compose) -> None:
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


def build_transforms(img_size: int, mean: float, std: float) -> T.Compose:
    if T is None or InterpolationMode is None:
        raise RuntimeError(
            "torchvision is not available or is misconfigured. Install a matching torch/torchvision pair before running calibration."
        )
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=[mean], std=[std]),
        ]
    )


class AttrDict:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.__dict__.update(payload)


def build_eye_splits(hf_dataset: Any, cfg: AttrDict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye_ids = np.asarray(hf_dataset["Eye_ID"], dtype=np.float64)
    labels = np.asarray(hf_dataset["Disease Label"], dtype=np.float64)
    meta = pd.DataFrame({"row_idx": np.arange(len(eye_ids)), "eye_id": eye_ids, "label": labels})
    meta = meta.dropna(subset=["eye_id", "label"]).copy()
    meta["eye_id"] = meta["eye_id"].round().astype(int)
    meta["label"] = meta["label"].round().astype(int)

    eye_level = meta.groupby("eye_id", as_index=False).agg({"label": lambda s: int(s.mode().iloc[0])})
    unique_eyes = eye_level["eye_id"].to_numpy()
    unique_labels = eye_level["label"].to_numpy()

    expected_total = int(cfg.train_eyes) + int(cfg.val_eyes) + int(cfg.test_eyes)
    if len(unique_eyes) != expected_total:
        raise ValueError(
            f"Expected {expected_total} unique eyes, but found {len(unique_eyes)}. "
            "Adjust --train-eyes/--val-eyes/--test-eyes if your dataset mirror changed."
        )

    test_ratio = float(cfg.test_eyes) / float(expected_total)
    train_val_eyes, test_eyes = train_test_split(
        unique_eyes,
        test_size=test_ratio,
        random_state=int(cfg.seed),
        stratify=unique_labels,
    )
    train_val_labels = eye_level.set_index("eye_id").loc[train_val_eyes, "label"].to_numpy()
    val_ratio_within_train_val = float(cfg.val_eyes) / float(int(cfg.train_eyes) + int(cfg.val_eyes))
    train_eyes, val_eyes = train_test_split(
        train_val_eyes,
        test_size=val_ratio_within_train_val,
        random_state=int(cfg.seed),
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


def maybe_limit_indices(indices: np.ndarray, limit: int | None) -> np.ndarray:
    if limit is None or limit <= 0 or limit >= len(indices):
        return indices
    return indices[:limit]


def build_loaders(hf_dataset: Any, cfg: AttrDict, batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader]:
    _, val_idx, test_idx = build_eye_splits(hf_dataset, cfg)
    val_idx = maybe_limit_indices(val_idx, getattr(cfg, "max_val_samples", None))
    test_idx = maybe_limit_indices(test_idx, getattr(cfg, "max_test_samples", None))

    transform = build_transforms(int(cfg.img_size), float(cfg.mean), float(cfg.std))
    val_dataset = HFOLIVESDiseaseDataset(hf_dataset, val_idx, transform)
    test_dataset = HFOLIVESDiseaseDataset(hf_dataset, test_idx, transform)

    common_loader_kwargs = {
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": int(num_workers) > 0,
    }
    if int(num_workers) > 0:
        common_loader_kwargs["prefetch_factor"] = 4

    val_loader = DataLoader(
        val_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )
    return val_loader, test_loader


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def import_olives_vit(repo_dir: Path):
    repo_dir = repo_dir.resolve()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    try:
        from common_vit import OlivesViT  # type: ignore
    except ImportError as exc:
        raise ImportError(
            f"Could not import common_vit.py from {repo_dir}. Pass --repo-dir pointing at the cloned repo root."
        ) from exc
    return OlivesViT


DEFAULT_CFG = {
    "dataset_name": "gOLIVES/OLIVES_Dataset",
    "dataset_config": "disease_classification",
    "split": "train",
    "img_size": 224,
    "patch_size": 32,
    "in_chans": 1,
    "embed_dim": 768,
    "depth": 16,
    "num_heads": 16,
    "mlp_ratio": 4.0,
    "dropout": 0.0,
    "attn_dropout": 0.0,
    "drop_path": 0.1,
    "mean": 0.482,
    "std": 0.037,
    "train_eyes": 66,
    "val_eyes": 10,
    "test_eyes": 20,
    "seed": 1337,
    "channels_last": False,
    "batch_size": 128,
}


def load_checkpoint_config(checkpoint: dict[str, Any], cli_args: argparse.Namespace) -> AttrDict:
    raw = dict(DEFAULT_CFG)
    raw.update(checkpoint.get("args", {}))

    if cli_args.dataset_name is not None:
        raw["dataset_name"] = cli_args.dataset_name
    if cli_args.dataset_config is not None:
        raw["dataset_config"] = cli_args.dataset_config
    if cli_args.split is not None:
        raw["split"] = cli_args.split
    if cli_args.cache_dir is not None:
        raw["cache_dir"] = cli_args.cache_dir
    if cli_args.batch_size is not None:
        raw["batch_size"] = cli_args.batch_size
    if cli_args.max_val_samples is not None:
        raw["max_val_samples"] = cli_args.max_val_samples
    if cli_args.max_test_samples is not None:
        raw["max_test_samples"] = cli_args.max_test_samples

    return AttrDict(raw)


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    autocast_dtype = torch.bfloat16
    for batch in tqdm(loader, desc="Collecting logits", leave=False):
        images = batch["pixel_values"].to(device, non_blocking=(device.type == "cuda"))
        labels = batch["labels"].to(device, non_blocking=(device.type == "cuda"))
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp and device.type == "cuda"):
            logits = model(images)

        all_logits.append(logits.float().cpu())
        all_labels.append(labels.long().cpu())

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def compute_toplabel_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(num_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences > left) & (confidences <= right)
        if not np.any(mask):
            continue
        bin_acc = correctness[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.mean()) * abs(bin_acc - bin_conf)
    return float(ece)



def compute_binary_ece(pos_probs: np.ndarray, labels: np.ndarray, num_bins: int) -> float:
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == 0:
            mask = (pos_probs >= left) & (pos_probs <= right)
        else:
            mask = (pos_probs > left) & (pos_probs <= right)
        if not np.any(mask):
            continue
        empirical = labels[mask].mean()
        confidence = pos_probs[mask].mean()
        ece += (mask.mean()) * abs(empirical - confidence)
    return float(ece)



def compute_metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor, num_bins: int) -> dict[str, float]:
    probs = torch.softmax(logits, dim=-1).numpy()
    pos_probs = probs[:, 1]
    labels_np = labels.numpy().astype(np.int64)
    preds_np = probs.argmax(axis=1).astype(np.int64)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_np, preds_np)),
        "f1": float(f1_score(labels_np, preds_np, zero_division=0)),
        "nll": float(nn.functional.cross_entropy(logits, labels).item()),
        "brier": float(np.mean((pos_probs - labels_np.astype(np.float64)) ** 2)),
        "ece_toplabel": compute_toplabel_ece(probs, labels_np, num_bins=num_bins),
        "ece_positive": compute_binary_ece(pos_probs, labels_np, num_bins=num_bins),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "positive_rate": float(labels_np.mean()),
        "mean_positive_probability": float(pos_probs.mean()),
    }
    try:
        metrics["auroc"] = float(roc_auc_score(labels_np, pos_probs))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics



def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
    logits64 = logits.double()
    labels64 = labels.long()
    log_temperature = nn.Parameter(torch.zeros((), dtype=torch.float64))
    nll = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.25,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = log_temperature.exp().clamp(1e-3, 1e3)
        loss = nll(logits64 / temperature, labels64)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.exp().clamp(1e-3, 1e3).item())
    return temperature



def fold_temperature_into_checkpoint(checkpoint: dict[str, Any], temperature: float) -> dict[str, Any]:
    folded = copy.deepcopy(checkpoint)
    state_dict = folded["model"]

    head_weight_key = None
    head_bias_key = None
    candidate_pairs = [
        ("head.weight", "head.bias"),
        ("module.head.weight", "module.head.bias"),
        ("_orig_mod.head.weight", "_orig_mod.head.bias"),
    ]
    for weight_key, bias_key in candidate_pairs:
        if weight_key in state_dict and bias_key in state_dict:
            head_weight_key = weight_key
            head_bias_key = bias_key
            break
    if head_weight_key is None or head_bias_key is None:
        raise KeyError("Could not find final head.weight/head.bias in the checkpoint state_dict.")

    state_dict[head_weight_key] = state_dict[head_weight_key] / float(temperature)
    state_dict[head_bias_key] = state_dict[head_bias_key] / float(temperature)

    folded["optimizer"] = None
    folded["scheduler"] = None
    folded["temperature_scaling"] = {
        "temperature": float(temperature),
        "folded_into_head": True,
        "resume_training_supported": False,
    }
    return folded



def maybe_make_reliability_plot(labels: torch.Tensor, logits: torch.Tensor, path: Path, title: str, num_bins: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    probs = torch.softmax(logits, dim=-1).numpy()[:, 1]
    labels_np = labels.numpy().astype(np.int64)
    frac_pos, mean_pred = calibration_curve(labels_np, probs, n_bins=num_bins, strategy="uniform")

    plt.figure(figsize=(5.5, 5.5))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(mean_pred, frac_pos, marker="o")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(title)
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()



def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value



def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and temperature-calibrate an OLIVES ViT checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint_best.pt or checkpoint_last.pt")
    parser.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to the repo root containing common_vit.py")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for reports and calibrated checkpoint")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=min(8, available_cpu_workers()))
    parser.add_argument("--calibration-split", choices=["val", "test"], default="val")
    parser.add_argument("--num-bins", type=int, default=15)
    parser.add_argument("--ece-threshold", type=float, default=0.02)
    parser.add_argument("--force", action="store_true", help="Fit and save temperature scaling even if ECE is already below threshold")
    parser.add_argument("--save-even-if-no-improvement", action="store_true")
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--save-logits", action="store_true", help="Save raw logits/labels as .npz files")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent / f"{args.checkpoint.stem}_temperature_calibration"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = load_checkpoint_config(checkpoint, args)

    OlivesViT = import_olives_vit(args.repo_dir)
    model = OlivesViT(
        img_size=int(cfg.img_size),
        patch_size=int(cfg.patch_size),
        in_chans=int(cfg.in_chans),
        num_classes=2,
        embed_dim=int(cfg.embed_dim),
        depth=int(cfg.depth),
        num_heads=int(cfg.num_heads),
        mlp_ratio=float(cfg.mlp_ratio),
        dropout=float(cfg.dropout),
        attn_dropout=float(cfg.attn_dropout),
        drop_path_rate=float(cfg.drop_path),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    if load_dataset is None:
        raise ImportError(
            "Missing the `datasets` package. Install the repo dependencies first, e.g. `pip install -U torch torchvision datasets pandas scikit-learn pillow tqdm`."
        )

    print(f"Loading dataset {cfg.dataset_name}/{cfg.dataset_config} split={cfg.split}...")
    hf_dataset = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config,
        split=cfg.split,
        cache_dir=getattr(cfg, "cache_dir", None),
    )

    batch_size = int(getattr(cfg, "batch_size", 128))
    val_loader, test_loader = build_loaders(hf_dataset, cfg, batch_size=batch_size, num_workers=int(args.num_workers))

    use_amp = device.type == "cuda"
    channels_last = bool(getattr(cfg, "channels_last", False))

    print("Collecting validation logits...")
    val_logits, val_labels = collect_logits(model, val_loader, device=device, use_amp=use_amp, channels_last=channels_last)
    print("Collecting test logits...")
    test_logits, test_labels = collect_logits(model, test_loader, device=device, use_amp=use_amp, channels_last=channels_last)

    original_metrics = {
        "val": compute_metrics_from_logits(val_logits, val_labels, num_bins=args.num_bins),
        "test": compute_metrics_from_logits(test_logits, test_labels, num_bins=args.num_bins),
    }

    calibration_logits = val_logits if args.calibration_split == "val" else test_logits
    calibration_labels = val_labels if args.calibration_split == "val" else test_labels
    pre_calibration_metrics = compute_metrics_from_logits(calibration_logits, calibration_labels, num_bins=args.num_bins)

    well_calibrated = (
        pre_calibration_metrics["ece_toplabel"] <= args.ece_threshold
        and pre_calibration_metrics["ece_positive"] <= args.ece_threshold
    )

    save_checkpoint = (not well_calibrated) or args.force
    decision_reason = (
        "ECE above threshold; fitting temperature scaling."
        if not well_calibrated
        else "ECE already below threshold; skipping temperature scaling unless --force is set."
    )

    temperature = 1.0
    calibrated_metrics: dict[str, dict[str, float]] | None = None
    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "calibration_split": args.calibration_split,
        "ece_threshold": float(args.ece_threshold),
        "num_bins": int(args.num_bins),
        "decision": {
            "well_calibrated": bool(well_calibrated),
            "save_calibrated_checkpoint": bool(save_checkpoint),
            "reason": decision_reason,
        },
        "original_metrics": original_metrics,
        "temperature": None,
        "calibrated_metrics": None,
    }

    maybe_make_reliability_plot(val_labels, val_logits, args.output_dir / "reliability_val_before.png", "Validation reliability (before)", args.num_bins)
    maybe_make_reliability_plot(test_labels, test_logits, args.output_dir / "reliability_test_before.png", "Test reliability (before)", args.num_bins)

    if args.save_logits:
        np.savez_compressed(args.output_dir / "val_logits_labels_before.npz", logits=val_logits.numpy(), labels=val_labels.numpy())
        np.savez_compressed(args.output_dir / "test_logits_labels_before.npz", logits=test_logits.numpy(), labels=test_labels.numpy())

    if save_checkpoint:
        print("Fitting temperature scaling...")
        temperature = fit_temperature(calibration_logits, calibration_labels)
        print(f"Learned temperature: {temperature:.6f}")

        calibrated_val_logits = val_logits / temperature
        calibrated_test_logits = test_logits / temperature
        calibrated_metrics = {
            "val": compute_metrics_from_logits(calibrated_val_logits, val_labels, num_bins=args.num_bins),
            "test": compute_metrics_from_logits(calibrated_test_logits, test_labels, num_bins=args.num_bins),
        }
        report["temperature"] = float(temperature)
        report["calibrated_metrics"] = calibrated_metrics

        maybe_make_reliability_plot(
            val_labels,
            calibrated_val_logits,
            args.output_dir / "reliability_val_after.png",
            f"Validation reliability (after, T={temperature:.3f})",
            args.num_bins,
        )
        maybe_make_reliability_plot(
            test_labels,
            calibrated_test_logits,
            args.output_dir / "reliability_test_after.png",
            f"Test reliability (after, T={temperature:.3f})",
            args.num_bins,
        )

        if args.save_logits:
            np.savez_compressed(args.output_dir / "val_logits_labels_after.npz", logits=calibrated_val_logits.numpy(), labels=val_labels.numpy())
            np.savez_compressed(args.output_dir / "test_logits_labels_after.npz", logits=calibrated_test_logits.numpy(), labels=test_labels.numpy())

        improvement = calibrated_metrics[args.calibration_split]["nll"] <= original_metrics[args.calibration_split]["nll"] + 1e-12
        if improvement or args.save_even_if_no_improvement:
            folded_checkpoint = fold_temperature_into_checkpoint(checkpoint, temperature)
            calibrated_checkpoint_path = args.output_dir / f"{args.checkpoint.stem}_temp_scaled.pt"
            torch.save(folded_checkpoint, calibrated_checkpoint_path)
            report["decision"]["calibrated_checkpoint_path"] = str(calibrated_checkpoint_path)
            report["decision"]["saved"] = True
        else:
            report["decision"]["saved"] = False
            report["decision"]["reason"] = (
                report["decision"]["reason"]
                + " Learned temperature did not improve calibration-split NLL, so no checkpoint was saved. "
                "Pass --save-even-if-no-improvement to override."
            )
    else:
        report["decision"]["saved"] = False

    with (args.output_dir / "temperature_calibration_report.json").open("w", encoding="utf-8") as f:
        json.dump(json_ready(report), f, indent=2)

    print(json.dumps(json_ready(report), indent=2))


if __name__ == "__main__":
    main()
