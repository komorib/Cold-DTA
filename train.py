"""Train Cold-DTA and save the checkpoint selected on the validation split."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import ComplexDataset, add_data_arguments
from dta.losses import affinity_only_loss
from dta.optimization import (
    atomic_torch_save, mask_interface_for_training, seed_everything, update_ema,
)
from dta.runtime import load_checkpoint, make_loader, predict, to_device
from dta.sampling import LabelSpreadBatchSampler
from dta.selection import affinity_metrics, selection_order
from model import DTAmodel, MODEL_KWARGS


def schedule(optimizer, total_steps):
    warmup = max(1, int(0.08 * total_steps))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit(args, train, valid):
    if set(train.keys).intersection(valid.keys):
        raise ValueError("training and validation manifests share sample keys")
    mean = float(train.labels.mean()) if args.label_mean is None else args.label_mean
    std = float(train.labels.std()) if args.label_std is None else args.label_std
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("training labels cannot be normalized")

    device = torch.device(args.device)
    seed_everything(args.seed)
    model = DTAmodel().to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
    sampler = LabelSpreadBatchSampler(train.labels, args.batch_size, args.seed, 0.10 * std)
    loader = make_loader(train, args.workers, device, sampler=sampler)
    validation = make_loader(valid, args.workers, device, batch_size=args.eval_batch_size)
    scheduler = schedule(optimizer, len(loader) * args.epochs)
    args.output.mkdir(parents=True, exist_ok=False)
    best_score = None
    best_predictions = None
    checkpoint = args.output / "best.pt"

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        for batch in loader:
            features = mask_interface_for_training(to_device(batch, device), 0.15)
            labels = (batch["labels"].to(device) - mean) / std
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.bfloat16):
                loss, _ = affinity_only_loss(model(features), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            update_ema(ema, model, 0.995)
            loss_sum += float(loss.detach())

        # The reference protocol uses float32 labels as emitted by the collator.
        labels = valid.labels.astype(np.float32).astype(np.float64)
        row = {"epoch": epoch, "train_loss": loss_sum / len(loader)}
        for variant, candidate in (("raw", model), ("ema", ema)):
            predictions = predict(candidate, validation, device, mean, std)
            metrics = affinity_metrics(labels, predictions)
            row[variant] = metrics
            score = selection_order(metrics)
            if best_score is None or score > best_score:
                best_score = score
                best_predictions = predictions
                atomic_torch_save({
                    "model_state": candidate.state_dict(), "model_kwargs": MODEL_KWARGS,
                    "label_mean": mean, "label_std": std, "selected_epoch": epoch,
                    "selected_variant": variant, "seed": args.seed,
                }, checkpoint)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)

    restored, mean, std = load_checkpoint(checkpoint, device)
    replay = predict(restored, validation, device, mean, std)
    if not np.allclose(best_predictions, replay, rtol=0.0, atol=1e-6):
        raise RuntimeError("validation predictions changed after checkpoint reload")
    print(f"Saved {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output", required=True, type=Path, help="New training directory")
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=6)
    parser.add_argument("--label-mean", type=float, help="Override the training label mean")
    parser.add_argument("--label-std", type=float, help="Override the training label scale")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.eval_batch_size < 1 or args.workers < 0:
        parser.error("invalid epochs, batch size or worker count")
    train = ComplexDataset(args, "train", labeled=True)
    valid = ComplexDataset(args, "valid", labeled=True,
                           molecules=train.store.molecules if train.store else None)
    try:
        fit(args, train, valid)
    finally:
        train.close()
        valid.close()


if __name__ == "__main__":
    main()
