import math
import random
from collections import defaultdict


class ConjectureBatchSampler:
    """Build batches that contain rankable positive/negative conjecture pairs."""

    def __init__(self, dataset, batch_size, shuffle=True, seed=42):
        if batch_size < 3:
            raise ValueError("group-aware batching requires batch_size >= 3")
        storage = getattr(dataset, "_data", None)
        if storage is None:
            storage = dataset.data
        labels = storage.y.view(-1).tolist()
        group_ids = storage.group_id.view(-1).tolist()
        if len(labels) != len(group_ids) or len(labels) != len(dataset):
            raise ValueError("dataset labels/group IDs do not match dataset length")

        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.groups = defaultdict(list)
        self.labels = [int(label) for label in labels]
        for index, group_id in enumerate(group_ids):
            self.groups[int(group_id)].append(index)

    def _group_batches(self, indices, rng):
        indices = list(indices)
        if self.shuffle:
            rng.shuffle(indices)
        positive = [index for index in indices if self.labels[index] == 1]
        negative = [index for index in indices if self.labels[index] == 0]
        if not positive or not negative:
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]
            return
        if len(indices) <= self.batch_size:
            yield indices
            return

        payload_size = self.batch_size - 2
        for start in range(0, len(indices), payload_size):
            batch = indices[start:start + payload_size]
            if not any(self.labels[index] == 1 for index in batch):
                batch.append(rng.choice(positive))
            if not any(self.labels[index] == 0 for index in batch):
                batch.append(rng.choice(negative))
            yield batch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        group_ids = list(self.groups)
        if self.shuffle:
            rng.shuffle(group_ids)
        for group_id in group_ids:
            yield from self._group_batches(self.groups[group_id], rng)

    def __len__(self):
        total = 0
        for indices in self.groups.values():
            has_positive = any(self.labels[index] == 1 for index in indices)
            has_negative = any(self.labels[index] == 0 for index in indices)
            chunk_size = self.batch_size
            if has_positive and has_negative and len(indices) > self.batch_size:
                chunk_size = self.batch_size - 2
            total += math.ceil(len(indices) / chunk_size)
        return total
