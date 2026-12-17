"""Training state, stochastic interface masking and exponential moving average."""

import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def mask_interface_for_training(batch, probability):
    valid = (
        batch["contact_mask"]
        & batch["pocket_mask"][:, :, None]
        & batch["ligand_mask"][:, None, :]
    )
    selected = valid & (
        torch.rand_like(valid, dtype=torch.float32) < float(probability)
    )
    for batch_index in range(valid.shape[0]):
        if valid[batch_index].any() and not selected[batch_index].any():
            first = torch.nonzero(valid[batch_index], as_tuple=False)[0]
            selected[batch_index, first[0], first[1]] = True
    result = dict(batch)
    result["interface_distance_visible"] = valid & ~selected
    return result


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
            ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".pt")
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
