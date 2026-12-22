"""Predict affinities from a Cold-DTA checkpoint without using labels."""

import argparse
import csv
from pathlib import Path

import torch

from data import ComplexDataset, add_data_arguments
from dta.runtime import load_checkpoint, make_loader, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained best.pt")
    parser.add_argument("--split", default="test", help="Manifest prefix, e.g. test or valid")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True, help="New prediction CSV file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    device = torch.device(args.device)
    model, mean, std = load_checkpoint(args.checkpoint, device)
    dataset = ComplexDataset(args, args.split, labeled=False)
    try:
        loader = make_loader(dataset, args.workers, device, batch_size=args.batch_size)
        predictions = predict(model, loader, device, mean, std)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("key", "prediction"))
            writer.writerows(zip(dataset.keys, predictions))
        print(f"Wrote {len(predictions)} predictions to {args.output}")
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
