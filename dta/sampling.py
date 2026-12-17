"""Construct mini-batches with separated affinity labels."""

import math
import numbers

import numpy as np
from torch.utils.data import Sampler


def _validated_integer(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum or (maximum is not None and result > maximum):
        raise ValueError(f"{name} must be an integer")
    return result


class LabelSpreadBatchSampler(Sampler):
    def __init__(self, labels, group_size, seed, min_gap):
        label_array = np.asarray(labels, dtype=np.float64)
        if label_array.ndim != 1 or label_array.size == 0:
            raise ValueError("labels must be a nonempty one-dimensional array")
        if not np.isfinite(label_array).all():
            raise ValueError("labels must contain only finite values")
        group_size = _validated_integer(group_size, "group_size", minimum=2)
        try:
            minimum_gap = float(min_gap)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("min_gap must be finite and nonnegative") from error
        if not math.isfinite(minimum_gap) or minimum_gap < 0.0:
            raise ValueError("min_gap must be finite and nonnegative")

        self.labels = label_array.copy()
        self.group_size = group_size
        self.seed = _validated_integer(seed, "seed", maximum=2 ** 32 - 1)
        self.min_gap = minimum_gap
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = _validated_integer(epoch, "epoch")

    def __len__(self):
        return int(math.ceil(len(self.labels) / float(self.group_size)))

    def __iter__(self):
        order = np.argsort(self.labels, kind="mergesort").tolist()
        pairs = []
        fallback = []
        left, right = 0, len(order) - 1
        while left < right:
            low_index, high_index = order[left], order[right]
            if self.labels[high_index] - self.labels[low_index] < self.min_gap:
                fallback.extend(order[left : right + 1])
                break
            pairs.append([low_index, high_index])
            left += 1
            right -= 1
        else:
            if left == right:
                fallback.append(order[left])

        effective_seed = (self.seed + 1000003 * self.epoch) % (2 ** 32)
        rng = np.random.RandomState(effective_seed)
        rng.shuffle(pairs)
        for pair in pairs:
            if rng.randint(0, 2):
                pair.reverse()
        rng.shuffle(fallback)

        spread_order = [index for pair in pairs for index in pair]
        spread_order.extend(fallback)

        for start in range(0, len(spread_order), self.group_size):
            yield spread_order[start : start + self.group_size]
