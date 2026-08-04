"""Literature-aligned dense, instance-level PathoCell phenotyping.

This module deliberately keeps the course patch-classification pipeline intact.
It reproduces the official benchmark's full-resolution training target, class-aware
tile sampling, background-excluded weighted loss, and per-instance evaluation.
"""
from __future__ import annotations

import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import ElasticTransform, InterpolationMode
from torchvision.transforms import functional as TF

from .data import load_datasets

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

N_CLASSES = 15
BIOLOGICAL_LABELS = list(range(1, N_CLASSES))
IMAGE_SIZE = 224


def _as_image(item):
    image = np.asarray(item["image"], dtype=np.float32)
    if image.max() > 1:
        image = image / image.max()
    return torch.from_numpy(np.ascontiguousarray(image))


RGB_FROM_HED = torch.tensor(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]],
    dtype=torch.float32,
)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)


def hed_augment(image, sigma=.025, bias=.05):
    """Apply the benchmark's multiplicative/additive HED color perturbation."""
    epsilon = torch.tensor(1e-6, dtype=image.dtype, device=image.device)
    rgb_to_hed = HED_FROM_RGB.to(image.device, image.dtype)
    hed_to_rgb = RGB_FROM_HED.to(image.device, image.dtype)
    channels_last = image.movedim(0, -1).clamp_min(epsilon)
    hed = (torch.log(channels_last) / torch.log(epsilon)) @ rgb_to_hed
    scale = 1 + torch.empty(3, device=image.device, dtype=image.dtype).uniform_(-sigma, sigma)
    shift = torch.empty(3, device=image.device, dtype=image.dtype).uniform_(-bias, bias)
    hed = hed * scale + shift
    rgb = torch.exp(-(hed * -torch.log(epsilon)) @ hed_to_rgb).clamp(0, 1)
    return rgb.movedim(-1, 0)


def literature_joint_augment(image, semantic_mask, instance_mask, elastic=True):
    """Transform image and both masks with identical spatial parameters."""
    if torch.rand(()) < .5:
        image, semantic_mask, instance_mask = [torch.flip(x, (-1,)) for x in (image, semantic_mask, instance_mask)]
    if torch.rand(()) < .5:
        image, semantic_mask, instance_mask = [torch.flip(x, (-2,)) for x in (image, semantic_mask, instance_mask)]

    angle = float(torch.empty(()).uniform_(0, 360))
    translate = [int(torch.empty(()).uniform_(-.1, .1) * IMAGE_SIZE) for _ in range(2)]
    scale = float(torch.empty(()).uniform_(.8, 1.2))
    image = TF.affine(image, angle, translate, scale, [0.0, 0.0], InterpolationMode.BILINEAR, fill=0)
    semantic_mask = TF.affine(
        semantic_mask[None].float(), angle, translate, scale, [0.0, 0.0],
        InterpolationMode.NEAREST, fill=0,
    )[0].long()
    instance_mask = TF.affine(
        instance_mask[None].float(), angle, translate, scale, [0.0, 0.0],
        InterpolationMode.NEAREST, fill=0,
    )[0].long()

    if elastic and torch.rand(()) < .5:
        displacement = ElasticTransform.get_params([1.0, 1.0], [32.0, 32.0], [IMAGE_SIZE, IMAGE_SIZE])
        image = TF.elastic_transform(image, displacement, InterpolationMode.BILINEAR, fill=0)
        semantic_mask = TF.elastic_transform(
            semantic_mask[None].float(), displacement, InterpolationMode.NEAREST, fill=0,
        )[0].long()
        instance_mask = TF.elastic_transform(
            instance_mask[None].float(), displacement, InterpolationMode.NEAREST, fill=0,
        )[0].long()
    return hed_augment(image), semantic_mask, instance_mask


class DenseTileDataset(Dataset):
    """Return all full-resolution tiles and masks from an official split."""

    def __init__(self, source, augment=False, elastic=True):
        self.source = source
        self.augment = augment
        self.elastic = elastic

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        image = _as_image(item)
        semantic = torch.from_numpy(np.asarray(item["semantic_mask"], dtype=np.int64).copy())
        instance = torch.from_numpy(np.asarray(item["instance_mask"], dtype=np.int64).copy())
        if self.augment:
            image, semantic, instance = literature_joint_augment(image, semantic, instance, self.elastic)
        return {
            "image": image,
            "semantic_mask": semantic,
            "instance_mask": instance,
            "sample_name": str(item["sample_name"]),
            "tile_name": str(item["tile_name"]),
        }


def literature_sampling_weights(dataset, n_classes=N_CLASSES):
    """Reproduce the official sampler: sum tile/class pixels over global class pixels."""
    counts = np.zeros((len(dataset), n_classes), dtype=np.float64)
    source = dataset.source if isinstance(dataset, DenseTileDataset) else dataset
    for index in range(len(source)):
        mask = np.asarray(source[index]["semantic_mask"], dtype=np.int64)
        counts[index] = np.bincount(mask.ravel(), minlength=n_classes)[:n_classes]
    totals = counts.sum(0, keepdims=True)
    normalized = np.divide(counts, totals, out=np.zeros_like(counts), where=totals != 0)
    weights = normalized.sum(1)
    if not np.all(weights > 0):
        raise ValueError("Every training tile must receive a positive sampling weight")
    return torch.as_tensor(weights, dtype=torch.double), counts.sum(0)


def pool_instance_probabilities(probabilities, semantic_mask, instance_mask):
    """Pool dense probabilities within each ground-truth cell instance."""
    probabilities = np.asarray(probabilities)
    semantic_mask = np.asarray(semantic_mask)
    instance_mask = np.asarray(instance_mask)
    instance_ids = np.unique(instance_mask)
    instance_ids = instance_ids[instance_ids > 0]
    if len(instance_ids) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    truth = np.rint(ndimage.mean(semantic_mask, labels=instance_mask, index=instance_ids)).astype(np.int64)
    mean_probabilities = np.stack([
        ndimage.mean(probabilities[class_id], labels=instance_mask, index=instance_ids)
        for class_id in range(probabilities.shape[0])
    ], axis=1)
    prediction = mean_probabilities.argmax(1).astype(np.int64)
    keep = np.isin(truth, BIOLOGICAL_LABELS)
    return truth[keep], prediction[keep]


def instance_scores(y_true, y_pred):
    return {
        "accuracy_micro": accuracy_score(y_true, y_pred),
        "accuracy_macro": recall_score(
            y_true, y_pred, labels=BIOLOGICAL_LABELS, average="macro", zero_division=0
        ),
        "macro_f1_biological": f1_score(
            y_true, y_pred, labels=BIOLOGICAL_LABELS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=BIOLOGICAL_LABELS, average="weighted", zero_division=0
        ),
    }

class PhikonBackbone(nn.Module):
    name = "phikon_v2"
    feature_channels = 1024
    grid_size = 14

    def __init__(self):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
        self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor.image_std).view(1, 3, 1, 1))
        self.model = AutoModel.from_pretrained(
            "owkin/phikon-v2", torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    def _grid(self, sequence):
        sequence = sequence[:, 1:, :]
        side = int(math.sqrt(sequence.shape[1]))
        return sequence.transpose(1, 2).reshape(sequence.shape[0], sequence.shape[2], side, side)

    def forward(self, images, intermediate=False):
        normalized = ((images - self.mean) / self.std).to(next(self.model.parameters()).dtype)
        with torch.no_grad():
            output = self.model(pixel_values=normalized, output_hidden_states=intermediate)
        if intermediate:
            features = [self._grid(value) for value in output.hidden_states[-4:]]
        else:
            features = [self._grid(output.last_hidden_state)]
        return normalized, features


class Virchow2Backbone(nn.Module):
    name = "virchow2"
    feature_channels = 1280
    grid_size = 16

    def __init__(self):
        super().__init__()
        import timm
        from timm.data import resolve_data_config
        from timm.layers import SwiGLUPacked

        self.model = timm.create_model(
            "hf-hub:paige-ai/Virchow2", pretrained=True,
            mlp_layer=SwiGLUPacked, act_layer=nn.SiLU,
        ).to(dtype=torch.float16)
        config = resolve_data_config(self.model.pretrained_cfg, model=self.model)
        self.register_buffer("mean", torch.tensor(config["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config["std"]).view(1, 3, 1, 1))
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    def forward(self, images, intermediate=False):
        normalized = ((images - self.mean) / self.std).to(next(self.model.parameters()).dtype)
        with torch.no_grad():
            if intermediate:
                features = list(self.model.get_intermediate_layers(
                    normalized, n=4, reshape=True, return_prefix_tokens=False, norm=True
                ))
            else:
                sequence = self.model.forward_features(normalized)
                tokens = sequence[:, 5:, :]
                side = int(math.sqrt(tokens.shape[1]))
                features = [tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side)]
        return normalized, features


def build_backbone(name):
    if name == "phikon_v2":
        return PhikonBackbone()
    if name == "virchow2":
        return Virchow2Backbone()
    raise ValueError(f"Unknown dense backbone: {name}")


class SimpleSegHead(nn.Module):
    """Official linear token projection followed by bilinear upsampling."""

    def __init__(self, channels, n_classes=N_CLASSES):
        super().__init__()
        self.projection = nn.Conv2d(channels, n_classes, 1)

    def forward(self, raw_image, features):
        logits = self.projection(features[-1])
        return F.interpolate(logits, size=raw_image.shape[-2:], mode="bilinear", align_corners=False)


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels, output_channels, dropout=0.0):
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )


class DeconvBlock(nn.Sequential):
    def __init__(self, input_channels, output_channels, dropout=0.0):
        super().__init__(
            nn.ConvTranspose2d(input_channels, output_channels, 2, stride=2),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )


class UNetRHead(nn.Module):
    """UNetR decoder using four frozen transformer layers and an RGB skip path."""

    def __init__(self, embed_dim, n_classes=N_CLASSES, dropout=0.0):
        super().__init__()
        if embed_dim >= 512:
            skip11, skip12, bottleneck = 512, 256, 512
        else:
            skip11, skip12, bottleneck = 128, 64, 128
        self.decoder0 = nn.Sequential(ConvBlock(3, 32, dropout), ConvBlock(32, 64, dropout))
        self.decoder1 = nn.Sequential(
            DeconvBlock(embed_dim, skip11, dropout),
            DeconvBlock(skip11, skip12, dropout),
            DeconvBlock(skip12, 128, dropout),
        )
        self.decoder2 = nn.Sequential(
            DeconvBlock(embed_dim, skip11, dropout), DeconvBlock(skip11, 256, dropout)
        )
        self.decoder3 = DeconvBlock(embed_dim, bottleneck, dropout)
        self.bottleneck_upsampler = nn.ConvTranspose2d(embed_dim, bottleneck, 2, stride=2)
        self.decoder3_upsampler = nn.Sequential(
            ConvBlock(bottleneck * 2, bottleneck, dropout),
            ConvBlock(bottleneck, bottleneck, dropout),
            ConvBlock(bottleneck, bottleneck, dropout),
            nn.ConvTranspose2d(bottleneck, 256, 2, stride=2),
        )
        self.decoder2_upsampler = nn.Sequential(
            ConvBlock(512, 256, dropout), ConvBlock(256, 256, dropout),
            nn.ConvTranspose2d(256, 128, 2, stride=2),
        )
        self.decoder1_upsampler = nn.Sequential(
            ConvBlock(256, 128, dropout), ConvBlock(128, 128, dropout),
            nn.ConvTranspose2d(128, 64, 2, stride=2),
        )
        self.header = nn.Sequential(
            ConvBlock(128, 64, dropout), ConvBlock(64, 64, dropout), nn.Conv2d(64, n_classes, 1)
        )

    def forward(self, raw_image, features):
        if len(features) != 4:
            raise ValueError("UNetR requires the final four encoder layers")
        z1, z2, z3, z4 = features
        b4 = self.bottleneck_upsampler(z4)
        b3 = self.decoder3_upsampler(torch.cat([self.decoder3(z3), b4], dim=1))
        b2 = self.decoder2_upsampler(torch.cat([self.decoder2(z2), b3], dim=1))
        b1 = self.decoder1_upsampler(torch.cat([self.decoder1(z1), b2], dim=1))
        b0 = self.decoder0(raw_image.float())
        if b1.shape[-2:] != b0.shape[-2:]:
            b1 = F.interpolate(b1, size=b0.shape[-2:], mode="bilinear", align_corners=False)
        return self.header(torch.cat([b0, b1], dim=1))


class DensePhenotypingModel(nn.Module):
    def __init__(self, backbone, head_name):
        super().__init__()
        self.backbone = build_backbone(backbone) if isinstance(backbone, str) else backbone
        self.head_name = head_name
        if head_name == "simple_seg":
            self.head = SimpleSegHead(self.backbone.feature_channels)
        elif head_name == "unetr":
            self.head = UNetRHead(self.backbone.feature_channels)
        else:
            raise ValueError(f"Unknown dense head: {head_name}")

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        raw_image, features = self.backbone(images, intermediate=self.head_name == "unetr")
        return self.head(raw_image, features)


class EMAInverseFrequencyLoss(nn.Module):
    """Official label-smoothed CE with EMA weights and Background excluded."""

    def __init__(self, n_classes=N_CLASSES, alpha=.99, label_smoothing=.05):
        super().__init__()
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        self.register_buffer("ema_frequencies", torch.full((n_classes,), 1e-6))

    def forward(self, logits, target):
        with torch.no_grad():
            counts = torch.bincount(target.flatten(), minlength=logits.shape[1]).float()
            self.ema_frequencies.mul_(self.alpha).add_(counts * (1 - self.alpha))
            inverse = 1 / (self.ema_frequencies + 1e-6)
            inverse = inverse / inverse.sum()
            inverse[0] = 0
            weights = inverse.softmax(0)
        raw = F.cross_entropy(
            logits, target, weight=weights, label_smoothing=self.label_smoothing, reduction="none"
        )
        biological = target != 0
        if not biological.any():
            return logits.sum() * 0
        return raw[biological].mean()

@torch.inference_mode()
def evaluate_instance_model(model, loader, device):
    model.eval()
    all_truth, all_prediction = [], []
    started = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(images)
        probabilities = logits.softmax(1).float().cpu().numpy()
        semantic = batch["semantic_mask"].numpy()
        instance = batch["instance_mask"].numpy()
        for index in range(len(images)):
            truth, prediction = pool_instance_probabilities(
                probabilities[index], semantic[index], instance[index]
            )
            all_truth.append(truth)
            all_prediction.append(prediction)
    y_true = np.concatenate(all_truth)
    y_pred = np.concatenate(all_prediction)
    return y_true, y_pred, instance_scores(y_true, y_pred), time.perf_counter() - started


def _cosine_with_warmup(optimizer, warmup_steps, total_steps, minimum_lr=1e-6):
    initial_lr = optimizer.param_groups[0]["lr"]

    def factor(step):
        if step < warmup_steps:
            return .1 + .9 * step / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return max(minimum_lr / initial_lr, .5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _label_map():
    label_path = Path("data/processed/label_dict.json")
    return {int(index): name for index, name in json.loads(label_path.read_text(encoding="utf-8")).items()}


def _save_dense_outputs(output, stem, row, history, y_test, pred_test):
    output.mkdir(parents=True, exist_ok=True)
    (output / f"summary__{stem}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(output / f"history__{stem}.csv", index=False)
    np.savez_compressed(output / f"predictions__{stem}.npz", y_true=y_test, y_pred=pred_test)
    labels = _label_map()
    report = classification_report(
        y_test, pred_test, labels=BIOLOGICAL_LABELS,
        target_names=[labels[index] for index in BIOLOGICAL_LABELS],
        zero_division=0, output_dict=True,
    )
    pd.DataFrame(report).T.to_csv(output / f"per_class__{stem}.csv")
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in output.glob("summary__*.json")]
    pd.DataFrame(summaries).sort_values("test_macro_f1_biological", ascending=False).to_csv(
        output / "summary.csv", index=False
    )


def train_dense_model(
    backbone="phikon_v2",
    head_name="simple_seg",
    output_dir="results/dense_phenotyping",
    epochs=8,
    patience=3,
    batch_size=2,
    accumulation_steps=8,
    learning_rate=3e-5,
    weight_decay=.03,
    warmup_steps=1000,
    schedule_steps=20000,
    resume=False,
    seed=42,
    elastic_augmentation=True,
):
    """Train on every official training tile and select only on instance-level validation F1."""
    if not torch.cuda.is_available():
        raise RuntimeError("Dense foundation-model training requires CUDA")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    sources, labels, _ = load_datasets()
    datasets = {
        "train": DenseTileDataset(sources["train"], augment=False),
        "valid": DenseTileDataset(sources["valid"], augment=False),
        "test": DenseTileDataset(sources["test"], augment=False),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sampler_cache = output / "literature_sampler_weights.npy"
    count_cache = output / "literature_pixel_counts.npy"
    if sampler_cache.exists() and len(np.load(sampler_cache)) == len(datasets["train"]):
        sampler_weights = torch.from_numpy(np.load(sampler_cache)).double()
        pixel_counts = np.load(count_cache)
    else:
        sampler_weights, pixel_counts = literature_sampling_weights(datasets["train"])
        np.save(sampler_cache, sampler_weights.numpy())
        np.save(count_cache, pixel_counts)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        sampler_weights, num_samples=len(datasets["train"]), replacement=True, generator=generator
    )
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size, sampler=sampler,
            num_workers=0, pin_memory=True,
        ),
        "valid": DataLoader(
            datasets["valid"], batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=True,
        ),
    }

    model = DensePhenotypingModel(backbone, head_name).to(device)
    stem = f"{backbone}__{head_name}"
    checkpoint_path = output / f"{stem}.pt"
    resumed = bool(resume and checkpoint_path.exists())
    if resumed:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.head.load_state_dict(checkpoint["head_state_dict"])
        print(f"Resuming head weights from {checkpoint_path}", flush=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    updates_per_epoch = math.ceil(len(loaders["train"]) / accumulation_steps)
    run_updates = updates_per_epoch * epochs
    total_updates = max(int(schedule_steps), run_updates)
    scheduler = _cosine_with_warmup(optimizer, int(warmup_steps), total_updates)
    criterion = EMAInverseFrequencyLoss().to(device)
    augmenter = BatchLiteratureAugmenter(elastic=elastic_augmentation).to(device)
    scaler = torch.amp.GradScaler("cuda")
    best_score, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    started = time.perf_counter()
    if resumed:
        _, _, initial_scores, initial_seconds = evaluate_instance_model(model, loaders["valid"], device)
        best_score = initial_scores["macro_f1_biological"]
        best_state = deepcopy(model.head.state_dict())
        history.append({
            "epoch": 0, "train_loss": float("nan"),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "valid_inference_seconds": initial_seconds,
            **{f"valid_{key}": value for key, value in initial_scores.items()},
        })
        print(
            f"{backbone}/{head_name} resumed validation instance macro-F1={best_score:.4f}, "
            f"micro accuracy={initial_scores['accuracy_micro']:.4f}", flush=True,
        )
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = batch_count = 0
        for step, batch in enumerate(loaders["train"], 1):
            images = batch["image"].to(device, non_blocking=True)
            target = batch["semantic_mask"].to(device, non_blocking=True)
            instance = batch["instance_mask"].to(device, non_blocking=True)
            images, target, _ = augmenter(images, target, instance)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                raw_loss = criterion(logits, target)
                loss = raw_loss / accumulation_steps
            scaler.scale(loss).backward()
            if step % accumulation_steps == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            loss_sum += float(raw_loss.detach())
            batch_count += 1
            if step % 250 == 0:
                print(
                    f"{backbone}/{head_name} epoch {epoch}: {step}/{len(loaders['train'])} "
                    f"loss={loss_sum / batch_count:.4f}", flush=True,
                )

        y_valid, pred_valid, valid_scores, valid_seconds = evaluate_instance_model(
            model, loaders["valid"], device
        )
        epoch_row = {
            "epoch": epoch, "train_loss": loss_sum / batch_count,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "valid_inference_seconds": valid_seconds,
            **{f"valid_{key}": value for key, value in valid_scores.items()},
        }
        history.append(epoch_row)
        score = valid_scores["macro_f1_biological"]
        print(
            f"{backbone}/{head_name} epoch {epoch}: validation instance macro-F1={score:.4f}, "
            f"micro accuracy={valid_scores['accuracy_micro']:.4f}", flush=True,
        )
        if score > best_score + 1e-6:
            best_score, best_epoch = score, epoch
            best_state = deepcopy(model.head.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.head.load_state_dict(best_state)
    y_test, pred_test, test_scores, test_seconds = evaluate_instance_model(model, loaders["test"], device)
    best_history = next(item for item in history if item["epoch"] == best_epoch)
    row = {
        "architecture": stem,
        "display_name": f"{backbone.replace('_', '-')} + {head_name.replace('_', ' ')}",
        "evaluation_unit": "ground-truth cell instance",
        "train_tiles": len(datasets["train"]),
        "valid_tiles": len(datasets["valid"]),
        "test_tiles": len(datasets["test"]),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "best_epoch": best_epoch,
        "valid_macro_f1_biological": best_score,
        "valid_accuracy_micro": best_history["valid_accuracy_micro"],
        "train_seconds": time.perf_counter() - started,
        "test_inference_seconds": test_seconds,
        "test_instances": len(y_test),
        "sampling": "official uniform class-aware tile sampling",
        "loss": "EMA inverse-frequency CE; background excluded; label smoothing 0.05",
        "augmentation": "H/V flips, affine, elastic, HED" if elastic_augmentation else "H/V flips, affine, HED",
        "effective_batch_size": batch_size * accumulation_steps,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "schedule_steps": total_updates,
        "resumed": resumed,
        "seed": seed,
        **{f"test_{key}": value for key, value in test_scores.items()},
    }
    torch.save(
        {"head_state_dict": best_state, "backbone": backbone, "head_name": head_name, "config": row},
        output / f"{stem}.pt",
    )
    _save_dense_outputs(output, stem, row, history, y_test, pred_test)
    del model
    torch.cuda.empty_cache()
    return row

class BatchLiteratureAugmenter(nn.Module):
    """GPU-batched reproduction of the official Kornia augmentation sequence."""

    def __init__(self, elastic=True):
        super().__init__()
        import kornia.augmentation as K

        transforms = [
            K.RandomHorizontalFlip(p=.5),
            K.RandomVerticalFlip(p=.5),
            K.RandomAffine(degrees=(0.0, 360.0), translate=(.1, .1), scale=(.8, 1.2), p=1.0),
        ]
        self.elastic = elastic
        self.spatial = K.AugmentationSequential(
            *transforms, data_keys=["input", "mask", "mask"], same_on_batch=False
        )

    @staticmethod
    def hed_batch(images, sigma=.025, bias=.05):
        epsilon = torch.tensor(1e-6, dtype=images.dtype, device=images.device)
        rgb_to_hed = HED_FROM_RGB.to(images.device, images.dtype)
        hed_to_rgb = RGB_FROM_HED.to(images.device, images.dtype)
        channels_last = images.movedim(1, -1).clamp_min(epsilon)
        hed = (torch.log(channels_last) / torch.log(epsilon)) @ rgb_to_hed
        batch = len(images)
        scale = 1 + torch.empty(batch, 1, 1, 3, device=images.device, dtype=images.dtype).uniform_(-sigma, sigma)
        shift = torch.empty(batch, 1, 1, 3, device=images.device, dtype=images.dtype).uniform_(-bias, bias)
        hed = hed * scale + shift
        rgb = torch.exp(-(hed * -torch.log(epsilon)) @ hed_to_rgb).clamp(0, 1)
        return rgb.movedim(-1, 1)

    @staticmethod
    def fast_elastic(images, semantic, instance, alpha=1.0):
        """Smooth one-pixel displacement field approximating sigma=32 elastic warping."""
        batch, _, height, width = images.shape
        active = (torch.rand(batch, 1, 1, 1, device=images.device) < .5).to(images.dtype)
        coarse = torch.randn(batch, 2, 7, 7, device=images.device, dtype=images.dtype)
        displacement = F.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=False)
        displacement = displacement / displacement.flatten(2).std(-1, keepdim=True).clamp_min(1e-6)[..., None]
        displacement = displacement * active * alpha
        identity = torch.eye(2, 3, device=images.device, dtype=images.dtype)[None].expand(batch, -1, -1)
        grid = F.affine_grid(identity, images.shape, align_corners=False)
        scale = torch.tensor([2 / width, 2 / height], device=images.device, dtype=images.dtype)
        grid = grid + displacement.permute(0, 2, 3, 1) * scale
        images = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        semantic = F.grid_sample(semantic, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        instance = F.grid_sample(instance, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        return images, semantic, instance

    def forward(self, images, semantic, instance):
        images, semantic, instance = self.spatial(
            images, semantic[:, None].float(), instance[:, None].float()
        )
        if self.elastic:
            images, semantic, instance = self.fast_elastic(images, semantic, instance)
        return self.hed_batch(images), semantic[:, 0].long(), instance[:, 0].long()