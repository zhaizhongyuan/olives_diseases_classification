#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import average_precision_score, roc_auc_score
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


CORRUPTION_IDS = {
    "clean": 0,
    "blur": 1,
    "noise": 2,
    "contrast": 3,
    "slice_corruption": 4,
}

BLUR_RADII = {1: 0.8, 2: 1.6, 3: 2.4}
NOISE_SIGMAS = {1: 0.04, 2: 0.08, 3: 0.12}
CONTRAST_FACTORS = {1: 0.65, 2: 0.40, 3: 0.20}
SLICE_WIDTH_FRACS = {1: 0.08, 2: 0.16, 3: 0.24}
SLICE_COUNTS = {1: 1, 2: 2, 3: 3}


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


@dataclass(frozen=True)
class CorruptionSpec:
    name: str
    severity: int


class AttrDict:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.__dict__.update(payload)


class HFOLIVESDiseaseDataset(Dataset):
    def __init__(
        self,
        hf_dataset: Any,
        indices: np.ndarray,
        transform: T.Compose,
        corruption_specs: list[CorruptionSpec] | None = None,
        base_seed: int = 1337,
    ) -> None:
        self.hf_dataset = hf_dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform
        self.corruption_specs = list(corruption_specs or [CorruptionSpec("clean", 0)])
        self.base_seed = int(base_seed)
        self.num_base = int(self.indices.shape[0])

    def __len__(self) -> int:
        return self.num_base * len(self.corruption_specs)

    def _index_to_spec(self, idx: int) -> tuple[int, CorruptionSpec]:
        base_pos = idx % self.num_base
        spec_pos = idx // self.num_base
        return int(base_pos), self.corruption_specs[int(spec_pos)]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        base_pos, spec = self._index_to_spec(idx)
        row_idx = int(self.indices[base_pos])
        example = self.hf_dataset[row_idx]
        image = example["Image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("L")
        image = apply_corruption(
            image=image,
            corruption_name=spec.name,
            severity=spec.severity,
            row_idx=row_idx,
            base_seed=self.base_seed,
        )
        pixel_values = self.transform(image)
        label = int(round(float(example["Disease Label"])))
        eye_id = int(round(float(example["Eye_ID"])))
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(label, dtype=torch.long),
            "eye_id": torch.tensor(eye_id, dtype=torch.long),
            "row_idx": torch.tensor(row_idx, dtype=torch.long),
            "corruption_name": spec.name,
            "severity": torch.tensor(spec.severity, dtype=torch.long),
        }


class FeatureBank:
    def __init__(
        self,
        bank: torch.Tensor,
        mode: str,
        bank_device: torch.device,
        on_device: bool,
        bank_chunk_size: int,
    ) -> None:
        self.bank = bank
        self.mode = mode
        self.bank_device = bank_device
        self.on_device = on_device
        self.bank_chunk_size = int(bank_chunk_size)


class ScoreAccumulator:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def extend(self, payload: dict[str, Any]) -> None:
        n = len(payload["row_idx"])
        for i in range(n):
            row = {k: payload[k][i] for k in payload.keys()}
            self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)



def available_cpu_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)



def build_transforms(img_size: int, mean: float, std: float) -> T.Compose:
    if T is None or InterpolationMode is None:
        raise RuntimeError(
            "torchvision is not available or misconfigured. Install a matching torch/torchvision pair before running this script."
        )
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=[mean], std=[std]),
        ]
    )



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



def load_checkpoint_config(checkpoint: dict[str, Any], cli_args: argparse.Namespace) -> AttrDict:
    raw = dict(DEFAULT_CFG)
    raw.update(checkpoint.get("args", {}))

    overrides = {
        "dataset_name": cli_args.dataset_name,
        "dataset_config": cli_args.dataset_config,
        "split": cli_args.split,
        "cache_dir": cli_args.cache_dir,
        "batch_size": cli_args.batch_size,
        "max_reference_samples": cli_args.max_reference_samples,
        "max_val_samples": cli_args.max_val_samples,
        "max_test_samples": cli_args.max_test_samples,
    }
    for key, value in overrides.items():
        if value is not None:
            raw[key] = value
    return AttrDict(raw)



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



def maybe_subsample_indices(indices: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit <= 0 or limit >= len(indices):
        return indices
    rng = np.random.default_rng(int(seed))
    take = np.sort(rng.choice(indices, size=int(limit), replace=False))
    return take.astype(np.int64)



def make_loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    common_loader_kwargs: dict[str, Any] = {
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": int(num_workers) > 0,
    }
    if int(num_workers) > 0:
        common_loader_kwargs["prefetch_factor"] = 4
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
        **common_loader_kwargs,
    )



def stable_corruption_seed(base_seed: int, row_idx: int, corruption_name: str, severity: int) -> int:
    cid = CORRUPTION_IDS[corruption_name]
    seed = (int(base_seed) * 1000003 + int(row_idx) * 9176 + int(cid) * 131071 + int(severity) * 4099) & 0xFFFFFFFF
    return int(seed)



def pil_to_float_array(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a grayscale OCT image, got shape {arr.shape}")
    return arr / 255.0



def float_array_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")



def apply_blur(image: Image.Image, severity: int) -> Image.Image:
    radius = BLUR_RADII[int(severity)]
    return image.filter(ImageFilter.GaussianBlur(radius=radius))



def apply_noise(image: Image.Image, severity: int, seed: int) -> Image.Image:
    sigma = NOISE_SIGMAS[int(severity)]
    rng = np.random.default_rng(seed)
    arr = pil_to_float_array(image)
    arr = np.clip(arr + rng.normal(loc=0.0, scale=sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return float_array_to_pil(arr)



def apply_contrast(image: Image.Image, severity: int) -> Image.Image:
    factor = CONTRAST_FACTORS[int(severity)]
    return ImageEnhance.Contrast(image).enhance(factor)



def apply_slice_corruption(image: Image.Image, severity: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = pil_to_float_array(image)
    height, width = arr.shape
    num_stripes = SLICE_COUNTS[int(severity)]
    stripe_width = max(1, int(round(width * SLICE_WIDTH_FRACS[int(severity)] / max(1, num_stripes))))

    for _ in range(num_stripes):
        x0 = int(rng.integers(low=0, high=max(1, width - stripe_width + 1)))
        x1 = min(width, x0 + stripe_width)
        replacement = rng.normal(loc=float(arr.mean()), scale=0.03 + 0.03 * int(severity), size=(height, x1 - x0)).astype(np.float32)
        arr[:, x0:x1] = np.clip(replacement, 0.0, 1.0)

    return float_array_to_pil(arr)



def apply_corruption(
    image: Image.Image,
    corruption_name: str,
    severity: int,
    row_idx: int,
    base_seed: int,
) -> Image.Image:
    if corruption_name == "clean" or severity <= 0:
        return image
    seed = stable_corruption_seed(base_seed=base_seed, row_idx=row_idx, corruption_name=corruption_name, severity=severity)
    if corruption_name == "blur":
        return apply_blur(image, severity)
    if corruption_name == "noise":
        return apply_noise(image, severity, seed)
    if corruption_name == "contrast":
        return apply_contrast(image, severity)
    if corruption_name == "slice_corruption":
        return apply_slice_corruption(image, severity, seed)
    raise ValueError(f"Unknown corruption name: {corruption_name}")



def unwrap_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "module"):
        return model.module  # type: ignore[return-value]
    return model



def forward_logits_and_features(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    base_model = unwrap_model(model)
    if not hasattr(base_model, "forward_features"):
        raise AttributeError(
            "The loaded model does not expose forward_features(). This script expects the OLIVES ViT implementation from common_vit.py."
        )
    features = base_model.forward_features(images)
    logits = base_model.head(features)
    return logits, features



def energy_score_from_logits(logits: torch.Tensor, energy_temperature: float = 1.0) -> torch.Tensor:
    t = float(energy_temperature)
    return -t * torch.logsumexp(logits / t, dim=-1)



def prepare_reference_bank(
    features: torch.Tensor,
    labels: torch.Tensor,
    mode: str,
    bank_dtype: str,
    score_device: torch.device,
    bank_chunk_size: int,
    bank_max_device_mb: int,
) -> FeatureBank:
    feat = F.normalize(features.float(), dim=-1)
    labels = labels.long()

    if mode == "class_centroid":
        centroids: list[torch.Tensor] = []
        for cls in sorted(labels.unique().tolist()):
            cls_feats = feat[labels == int(cls)]
            cls_centroid = F.normalize(cls_feats.mean(dim=0, keepdim=True), dim=-1)
            centroids.append(cls_centroid)
        bank = torch.cat(centroids, dim=0).contiguous()
    elif mode == "knn_bank":
        bank = feat.contiguous()
    else:
        raise ValueError(f"Unsupported cosine reference mode: {mode}")

    if bank_dtype == "float16" and score_device.type == "cuda":
        bank = bank.half()
    else:
        bank = bank.float()

    bytes_needed = int(bank.numel() * bank.element_size())
    max_bytes = int(bank_max_device_mb) * 1024 * 1024
    move_to_device = score_device.type == "cuda" and bytes_needed <= max_bytes
    if move_to_device:
        bank = bank.to(score_device, non_blocking=True)
        return FeatureBank(bank=bank, mode=mode, bank_device=score_device, on_device=True, bank_chunk_size=bank_chunk_size)
    return FeatureBank(bank=bank.cpu(), mode=mode, bank_device=torch.device("cpu"), on_device=False, bank_chunk_size=bank_chunk_size)

def cosine_distance_to_bank(
    query_features: torch.Tensor,
    feature_bank: FeatureBank,
    score_device: torch.device,
) -> torch.Tensor:
    query = F.normalize(query_features.float(), dim=-1)

    def _matmul_dtype(bank_dtype: torch.dtype, device: torch.device) -> torch.dtype:
        if device.type != "cuda":
            return torch.float32
        return bank_dtype if bank_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

    if feature_bank.on_device:
        matmul_dtype = _matmul_dtype(feature_bank.bank.dtype, feature_bank.bank_device)
        query_device = query.to(feature_bank.bank_device, dtype=matmul_dtype, non_blocking=True)
        max_sim = torch.max(query_device @ feature_bank.bank.T, dim=1).values
        return (1.0 - max_sim).float().cpu()

    matmul_dtype = _matmul_dtype(feature_bank.bank.dtype, score_device)
    query_device = query.to(score_device, dtype=matmul_dtype, non_blocking=(score_device.type == "cuda"))
    max_sim: torch.Tensor | None = None
    bank = feature_bank.bank
    for start in range(0, bank.shape[0], feature_bank.bank_chunk_size):
        chunk = bank[start : start + feature_bank.bank_chunk_size].to(
            score_device,
            dtype=matmul_dtype,
            non_blocking=(score_device.type == "cuda"),
        )
        sims = query_device @ chunk.T
        chunk_max = torch.max(sims, dim=1).values
        if max_sim is None:
            max_sim = chunk_max
        else:
            max_sim = torch.maximum(max_sim, chunk_max)

    if max_sim is None:
        raise RuntimeError("Empty feature bank.")

    return (1.0 - max_sim).float().cpu()


@torch.no_grad()
def collect_reference_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    autocast_dtype = torch.bfloat16

    for batch in tqdm(loader, desc="Collecting reference features", leave=False):
        images = batch["pixel_values"].to(device, non_blocking=(device.type == "cuda"))
        target = batch["labels"].to(device, non_blocking=(device.type == "cuda"))
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp and device.type == "cuda"):
            _, features = forward_logits_and_features(model, images)
        feats.append(features.float().cpu())
        labels.append(target.long().cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def score_loader(
    model: nn.Module,
    loader: DataLoader,
    feature_bank: FeatureBank,
    device: torch.device,
    score_device: torch.device,
    use_amp: bool,
    channels_last: bool,
    energy_temperature: float,
) -> pd.DataFrame:
    model.eval()
    autocast_dtype = torch.bfloat16
    acc = ScoreAccumulator()

    for batch in tqdm(loader, desc="Scoring dataset", leave=False):
        images = batch["pixel_values"].to(device, non_blocking=(device.type == "cuda"))
        labels = batch["labels"].to(device, non_blocking=(device.type == "cuda"))
        row_idx = batch["row_idx"].numpy().astype(np.int64)
        eye_id = batch["eye_id"].numpy().astype(np.int64)
        severity = batch["severity"].numpy().astype(np.int64)
        corruption_names = list(batch["corruption_name"])

        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp and device.type == "cuda"):
            logits, features = forward_logits_and_features(model, images)

        probs = torch.softmax(logits.float(), dim=-1)
        confidence = probs.max(dim=1).values.float().cpu().numpy()
        pos_prob = probs[:, 1].float().cpu().numpy()
        pred = probs.argmax(dim=1).long().cpu().numpy()
        energy = energy_score_from_logits(logits.float(), energy_temperature=energy_temperature).float().cpu().numpy()
        cosine_distance = cosine_distance_to_bank(features, feature_bank, score_device=score_device).numpy()
        labels_np = labels.long().cpu().numpy()

        acc.extend(
            {
                "row_idx": row_idx.tolist(),
                "eye_id": eye_id.tolist(),
                "label": labels_np.tolist(),
                "pred": pred.tolist(),
                "correct": (pred == labels_np).astype(np.int64).tolist(),
                "confidence": confidence.tolist(),
                "positive_probability": pos_prob.tolist(),
                "energy": energy.tolist(),
                "cosine_distance": cosine_distance.tolist(),
                "severity": severity.tolist(),
                "corruption_name": corruption_names,
            }
        )
    frame = acc.to_frame()
    frame["ood_confidence_score"] = 1.0 - frame["confidence"].astype(float)
    return frame



def score_threshold_from_id(values: Iterable[float], percentile: float) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    return float(np.quantile(arr, percentile))



def safe_std(values: Iterable[float]) -> float:
    x = float(np.std(np.asarray(list(values), dtype=np.float64)))
    return x if x > 1e-12 else 1.0



def fpr95_from_scores(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    threshold = float(np.quantile(ood_scores, 0.05))
    return float(np.mean(id_scores >= threshold))



def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    y_true = np.concatenate([np.zeros_like(id_scores, dtype=np.int64), np.ones_like(ood_scores, dtype=np.int64)])
    y_score = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    metrics: dict[str, float] = {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "aupr_ood": float(average_precision_score(y_true, y_score)),
        "fpr95": fpr95_from_scores(id_scores, ood_scores),
        "id_mean": float(np.mean(id_scores)),
        "ood_mean": float(np.mean(ood_scores)),
    }
    return metrics



def compute_group_metrics(clean_df: pd.DataFrame, corrupted_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    clean_energy = clean_df["energy"].to_numpy(dtype=np.float64)
    clean_cos = clean_df["cosine_distance"].to_numpy(dtype=np.float64)
    clean_conf_ood = clean_df["ood_confidence_score"].to_numpy(dtype=np.float64)

    groups = corrupted_df.groupby(["corruption_name", "severity"], sort=True)
    for (corruption_name, severity), group in groups:
        energy = group["energy"].to_numpy(dtype=np.float64)
        cos = group["cosine_distance"].to_numpy(dtype=np.float64)
        conf_ood = group["ood_confidence_score"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "corruption_name": corruption_name,
                "severity": int(severity),
                "num_samples": int(len(group)),
                "energy_auroc": compute_ood_metrics(clean_energy, energy)["auroc"],
                "energy_fpr95": compute_ood_metrics(clean_energy, energy)["fpr95"],
                "cosine_auroc": compute_ood_metrics(clean_cos, cos)["auroc"],
                "cosine_fpr95": compute_ood_metrics(clean_cos, cos)["fpr95"],
                "confidence_auroc": compute_ood_metrics(clean_conf_ood, conf_ood)["auroc"],
                "confidence_fpr95": compute_ood_metrics(clean_conf_ood, conf_ood)["fpr95"],
                "mean_confidence": float(group["confidence"].mean()),
                "mean_energy": float(group["energy"].mean()),
                "mean_cosine_distance": float(group["cosine_distance"].mean()),
            }
        )
    return pd.DataFrame(rows)



def annotate_and_save_example(
    hf_dataset: Any,
    row: pd.Series,
    output_dir: Path,
    base_seed: int,
) -> None:
    row_idx = int(row["row_idx"])
    example = hf_dataset[row_idx]
    image = example["Image"]
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    clean = image.convert("L")
    corruption_name = str(row["corruption_name"])
    severity = int(row["severity"])
    corrupted = apply_corruption(clean, corruption_name, severity, row_idx=row_idx, base_seed=base_seed)

    panel = Image.new("L", (clean.width * 2, clean.height + 42), color=0)
    panel.paste(clean, (0, 42))
    panel.paste(corrupted, (clean.width, 42))
    draw = ImageDraw.Draw(panel)
    header = (
        f"rank={int(row['rank'])} row={row_idx} eye={int(row['eye_id'])} {corruption_name} s={severity} | "
        f"conf={float(row['confidence']):.3f} energy={float(row['energy']):.3f} cos={float(row['cosine_distance']):.3f}"
    )
    draw.text((4, 4), header, fill=255)
    draw.text((4, 20), f"pred={int(row['pred'])} label={int(row['label'])} correct={int(row['correct'])}", fill=255)

    stem = (
        f"rank_{int(row['rank']):04d}_row_{row_idx}_eye_{int(row['eye_id'])}_"
        f"{corruption_name}_s{severity}_conf_{float(row['confidence']):.3f}"
    )
    clean.save(output_dir / f"{stem}_clean.png")
    corrupted.save(output_dir / f"{stem}_corrupted.png")
    panel.save(output_dir / f"{stem}_panel.png")



def maybe_make_plots(clean_df: pd.DataFrame, corrupted_df: pd.DataFrame, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    def hist_plot(column: str, filename: str, xlabel: str) -> None:
        plt.figure(figsize=(7, 4.5))
        plt.hist(clean_df[column].astype(float), bins=60, alpha=0.6, label="clean test")
        plt.hist(corrupted_df[column].astype(float), bins=60, alpha=0.6, label="corrupted test")
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=180)
        plt.close()

    def scatter_plot(x: str, y: str, filename: str) -> None:
        sample = corrupted_df
        if len(sample) > 30000:
            sample = sample.sample(n=30000, random_state=1337)
        plt.figure(figsize=(6, 5))
        plt.scatter(sample[x].astype(float), sample[y].astype(float), s=6, alpha=0.25)
        plt.xlabel(x)
        plt.ylabel(y)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=180)
        plt.close()

    hist_plot("energy", "energy_hist_clean_vs_corrupted.png", "Energy score (higher = more OOD)")
    hist_plot("cosine_distance", "cosine_hist_clean_vs_corrupted.png", "Cosine distance to training bank (higher = more OOD)")
    hist_plot("confidence", "confidence_hist_clean_vs_corrupted.png", "Max softmax confidence")
    scatter_plot("confidence", "energy", "confidence_vs_energy_corrupted.png")
    scatter_plot("confidence", "cosine_distance", "confidence_vs_cosine_corrupted.png")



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
    if pd.isna(value):
        return None
    return value



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply synthetic acquisition-quality shifts to OLIVES OCT disease-classification images, score them "
            "with a frozen ViT checkpoint, and surface high-confidence but high-OOD examples."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a trained OLIVES ViT checkpoint (.pt)")
    parser.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to the repo root containing common_vit.py")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for reports, scores, and saved examples")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=min(8, available_cpu_workers()))
    parser.add_argument("--score-device", default="auto", help="Device used for cosine-bank scoring. Defaults to model device.")
    parser.add_argument("--energy-temperature", type=float, default=1.0, help="Temperature used inside the energy score definition.")
    parser.add_argument("--cosine-reference", choices=["knn_bank", "class_centroid"], default="knn_bank")
    parser.add_argument("--bank-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--bank-chunk-size", type=int, default=16384)
    parser.add_argument("--bank-max-device-mb", type=int, default=1024)
    parser.add_argument("--threshold-split", choices=["val", "test"], default="val")
    parser.add_argument("--ood-percentile", type=float, default=0.95, help="ID percentile used as the OOD threshold for energy and cosine distance.")
    parser.add_argument("--confidence-threshold", type=float, default=0.90, help="Minimum softmax confidence required before an OOD sample is marked suspicious.")
    parser.add_argument("--save-top-k", type=int, default=100, help="Number of suspicious corrupted examples to save as images.")
    parser.add_argument("--corruptions", nargs="+", default=["blur", "noise", "contrast", "slice_corruption"], choices=["blur", "noise", "contrast", "slice_corruption"])
    parser.add_argument("--severity-levels", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--max-reference-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--save-plots", action="store_true")
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent / f"{args.checkpoint.stem}_ood_shift_analysis"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = args.output_dir / "high_confidence_high_ood_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)

    if load_dataset is None:
        raise ImportError(
            "Missing the `datasets` package. Install the repo dependencies first, e.g. `pip install -U torch torchvision datasets pandas scikit-learn pillow tqdm matplotlib`."
        )

    device = resolve_device(args.device)
    score_device = device if args.score_device == "auto" else resolve_device(args.score_device)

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

    print(f"Loading dataset {cfg.dataset_name}/{cfg.dataset_config} split={cfg.split}...")
    hf_dataset = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config,
        split=cfg.split,
        cache_dir=getattr(cfg, "cache_dir", None),
    )

    train_idx, val_idx, test_idx = build_eye_splits(hf_dataset, cfg)
    train_idx = maybe_subsample_indices(train_idx, getattr(cfg, "max_reference_samples", None), seed=int(args.seed) + 1)
    val_idx = maybe_subsample_indices(val_idx, getattr(cfg, "max_val_samples", None), seed=int(args.seed) + 2)
    test_idx = maybe_subsample_indices(test_idx, getattr(cfg, "max_test_samples", None), seed=int(args.seed) + 3)

    transform = build_transforms(int(cfg.img_size), float(cfg.mean), float(cfg.std))
    batch_size = int(getattr(cfg, "batch_size", 128))
    use_amp = device.type == "cuda"
    channels_last = bool(getattr(cfg, "channels_last", False))

    corruption_specs = [CorruptionSpec(name=name, severity=int(severity)) for name in args.corruptions for severity in args.severity_levels]

    train_loader = make_loader(
        HFOLIVESDiseaseDataset(hf_dataset, train_idx, transform, corruption_specs=[CorruptionSpec("clean", 0)], base_seed=int(args.seed)),
        batch_size=batch_size,
        num_workers=int(args.num_workers),
    )
    val_loader = make_loader(
        HFOLIVESDiseaseDataset(hf_dataset, val_idx, transform, corruption_specs=[CorruptionSpec("clean", 0)], base_seed=int(args.seed)),
        batch_size=batch_size,
        num_workers=int(args.num_workers),
    )
    test_clean_loader = make_loader(
        HFOLIVESDiseaseDataset(hf_dataset, test_idx, transform, corruption_specs=[CorruptionSpec("clean", 0)], base_seed=int(args.seed)),
        batch_size=batch_size,
        num_workers=int(args.num_workers),
    )
    test_corrupted_loader = make_loader(
        HFOLIVESDiseaseDataset(hf_dataset, test_idx, transform, corruption_specs=corruption_specs, base_seed=int(args.seed)),
        batch_size=batch_size,
        num_workers=int(args.num_workers),
    )

    print("Building training feature reference bank...")
    ref_features, ref_labels = collect_reference_features(model, train_loader, device=device, use_amp=use_amp, channels_last=channels_last)
    feature_bank = prepare_reference_bank(
        features=ref_features,
        labels=ref_labels,
        mode=args.cosine_reference,
        bank_dtype=args.bank_dtype,
        score_device=score_device,
        bank_chunk_size=int(args.bank_chunk_size),
        bank_max_device_mb=int(args.bank_max_device_mb),
    )

    print("Scoring clean validation split...")
    val_df = score_loader(
        model,
        val_loader,
        feature_bank=feature_bank,
        device=device,
        score_device=score_device,
        use_amp=use_amp,
        channels_last=channels_last,
        energy_temperature=float(args.energy_temperature),
    )
    print("Scoring clean test split...")
    test_clean_df = score_loader(
        model,
        test_clean_loader,
        feature_bank=feature_bank,
        device=device,
        score_device=score_device,
        use_amp=use_amp,
        channels_last=channels_last,
        energy_temperature=float(args.energy_temperature),
    )
    print("Scoring corrupted test split...")
    corrupted_df = score_loader(
        model,
        test_corrupted_loader,
        feature_bank=feature_bank,
        device=device,
        score_device=score_device,
        use_amp=use_amp,
        channels_last=channels_last,
        energy_temperature=float(args.energy_temperature),
    )

    threshold_df = val_df if args.threshold_split == "val" else test_clean_df
    energy_threshold = score_threshold_from_id(threshold_df["energy"], percentile=float(args.ood_percentile))
    cosine_threshold = score_threshold_from_id(threshold_df["cosine_distance"], percentile=float(args.ood_percentile))
    conf_threshold = float(args.confidence_threshold)

    energy_mu = float(np.mean(threshold_df["energy"].astype(float)))
    energy_sd = safe_std(threshold_df["energy"].astype(float))
    cosine_mu = float(np.mean(threshold_df["cosine_distance"].astype(float)))
    cosine_sd = safe_std(threshold_df["cosine_distance"].astype(float))

    corrupted_df = corrupted_df.copy()
    corrupted_df["flag_energy_ood"] = corrupted_df["energy"].astype(float) >= energy_threshold
    corrupted_df["flag_cosine_ood"] = corrupted_df["cosine_distance"].astype(float) >= cosine_threshold
    corrupted_df["flag_high_confidence"] = corrupted_df["confidence"].astype(float) >= conf_threshold
    corrupted_df["flag_suspicious"] = corrupted_df["flag_high_confidence"] & (
        corrupted_df["flag_energy_ood"] | corrupted_df["flag_cosine_ood"]
    )
    corrupted_df["energy_z"] = (corrupted_df["energy"].astype(float) - energy_mu) / energy_sd
    corrupted_df["cosine_z"] = (corrupted_df["cosine_distance"].astype(float) - cosine_mu) / cosine_sd
    corrupted_df["combined_ood_z"] = np.maximum(corrupted_df["energy_z"], corrupted_df["cosine_z"])

    suspicious_df = corrupted_df[corrupted_df["flag_suspicious"]].copy()
    suspicious_df = suspicious_df.sort_values(["combined_ood_z", "confidence"], ascending=[False, False]).reset_index(drop=True)
    suspicious_df["rank"] = np.arange(1, len(suspicious_df) + 1)

    print(f"Found {len(suspicious_df)} corrupted samples that are high-confidence and high-OOD by at least one post-hoc score.")

    aggregate_metrics = {
        "energy": compute_ood_metrics(
            test_clean_df["energy"].to_numpy(dtype=np.float64),
            corrupted_df["energy"].to_numpy(dtype=np.float64),
        ),
        "cosine_distance": compute_ood_metrics(
            test_clean_df["cosine_distance"].to_numpy(dtype=np.float64),
            corrupted_df["cosine_distance"].to_numpy(dtype=np.float64),
        ),
        "confidence_baseline": compute_ood_metrics(
            test_clean_df["ood_confidence_score"].to_numpy(dtype=np.float64),
            corrupted_df["ood_confidence_score"].to_numpy(dtype=np.float64),
        ),
    }
    per_corruption_metrics = compute_group_metrics(test_clean_df, corrupted_df)

    test_clean_df.to_csv(args.output_dir / "clean_test_scores.csv.gz", index=False)
    corrupted_df.to_csv(args.output_dir / "corrupted_test_scores.csv.gz", index=False)
    suspicious_df.to_csv(args.output_dir / "high_confidence_high_ood_examples.csv", index=False)
    per_corruption_metrics.to_csv(args.output_dir / "per_corruption_ood_metrics.csv", index=False)

    top_to_save = suspicious_df.head(int(args.save_top_k)).copy()
    for _, row in tqdm(top_to_save.iterrows(), total=len(top_to_save), desc="Saving examples", leave=False):
        annotate_and_save_example(hf_dataset, row, examples_dir, base_seed=int(args.seed))

    if args.save_plots:
        maybe_make_plots(test_clean_df, corrupted_df, args.output_dir)

    summary = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "dataset": {
            "name": str(cfg.dataset_name),
            "config": str(cfg.dataset_config),
            "split": str(cfg.split),
        },
        "sizes": {
            "reference_train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_clean_samples": int(len(test_idx)),
            "test_corrupted_samples": int(len(corrupted_df)),
        },
        "corruptions": [{"name": spec.name, "severity": int(spec.severity)} for spec in corruption_specs],
        "scoring": {
            "cosine_reference": str(args.cosine_reference),
            "bank_dtype": str(args.bank_dtype),
            "bank_on_device": bool(feature_bank.on_device),
            "bank_device": str(feature_bank.bank_device),
            "energy_temperature": float(args.energy_temperature),
        },
        "thresholds": {
            "threshold_split": str(args.threshold_split),
            "ood_percentile": float(args.ood_percentile),
            "energy_threshold": float(energy_threshold),
            "cosine_threshold": float(cosine_threshold),
            "confidence_threshold": float(conf_threshold),
        },
        "aggregate_ood_metrics": aggregate_metrics,
        "suspicious_examples": {
            "count": int(len(suspicious_df)),
            "saved_top_k": int(min(len(suspicious_df), int(args.save_top_k))),
            "mean_confidence": float(suspicious_df["confidence"].mean()) if len(suspicious_df) > 0 else None,
            "mean_energy": float(suspicious_df["energy"].mean()) if len(suspicious_df) > 0 else None,
            "mean_cosine_distance": float(suspicious_df["cosine_distance"].mean()) if len(suspicious_df) > 0 else None,
            "by_corruption": suspicious_df.groupby(["corruption_name", "severity"]).size().reset_index(name="count").to_dict(orient="records") if len(suspicious_df) > 0 else [],
        },
    }
    with (args.output_dir / "ood_shift_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_ready(summary), f, indent=2)

    print(json.dumps(json_ready(summary), indent=2))


if __name__ == "__main__":
    main()
