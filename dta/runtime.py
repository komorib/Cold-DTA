"""Shared batching, checkpoint loading and prediction in affinity units."""

import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import collate
from model import DTAmodel


def make_loader(dataset, workers, device, *, batch_size=None, sampler=None):
    options = dict(collate_fn=collate, num_workers=workers, pin_memory=device.type == "cuda",
                   persistent_workers=workers > 0)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **options)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DTAmodel(**checkpoint["model_kwargs"])
    state = checkpoint["model_state"]
    flags = checkpoint.get("architecture_flags", {})
    if flags.get("molecule_branch_enabled") or not flags.get("molecule_kv_enabled", True):
        raise ValueError("expected a checkpoint with early molecule fusion only")
    # Earlier DTA checkpoints can contain a frozen, disabled output branch.
    # Only drop its tensors when the checkpoint explicitly marks it inactive.
    if flags.get("molecule_branch_enabled") is False:
        prefixes = ("molecule_projection.", "molecule_complex_norm.", "molecule_fusion.")
        state = {key: value for key, value in state.items() if not key.startswith(prefixes)}
    model.load_state_dict(state, strict=True)
    mean, std = float(checkpoint["label_mean"]), float(checkpoint["label_std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("invalid label normalization in checkpoint")
    return model.to(device).eval(), mean, std


def to_device(batch, device):
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()
            if torch.is_tensor(value) and name != "labels"}


@torch.no_grad()
def predict(model, loader, device, mean, std):
    model.eval()
    keys, values = [], []
    for batch in loader:
        features = to_device(batch, device)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.bfloat16):
            output = model(features).prediction
        keys.extend(batch["keys"])
        values.append(output.float().cpu().numpy().astype(np.float64) * std + mean)
    predictions = np.concatenate(values)
    if tuple(keys) != loader.dataset.keys or predictions.shape != (len(keys),):
        raise ValueError("prediction order or count differs from the manifest")
    if not np.isfinite(predictions).all():
        raise ValueError("nonfinite affinity predictions")
    return predictions
