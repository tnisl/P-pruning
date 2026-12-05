"""Pair random and category-balanced UVW calibration tokens by block position."""

from collections import defaultdict
import numpy as np

from uvw import BLOCK_SIZE, GROUPS

LIGHT_QUOTAS = (46, 33, 121)


def calibration_groups(spans, article_categories, blocks):
    labels = [article_categories[article] for article, _, _ in spans]
    groups = [GROUPS.index(label) if label in GROUPS[:2] else 2 for label in labels]
    packed = np.repeat(np.asarray(groups, dtype=np.uint8), [stop - start for _, start, stop in spans])
    return packed.reshape(-1, BLOCK_SIZE)[blocks]


def sample_pair(groups, rng, count=200, *, group_counts=None):
    random_indices = rng.sample(range(groups.size), count)
    # Keep exactly the same position histogram and number of activations.
    quotas = ([index % len(GROUPS) for index in range(count)] if group_counts is None else
              [group for group, size in enumerate(group_counts) for _ in range(size)])
    rng.shuffle(quotas)
    requests = defaultdict(list)
    for slot, (index, group) in enumerate(zip(random_indices, quotas, strict=True)):
        requests[group, index % BLOCK_SIZE].append(slot)
    stratified = [None] * count
    for (group, position), slots in requests.items():
        candidates = np.flatnonzero(groups[:, position] == group).tolist()
        if len(candidates) < len(slots):
            raise ValueError(f'Insufficient {GROUPS[group]} calibration tokens at block position {position}')
        for slot, block in zip(slots, rng.sample(candidates, len(slots)), strict=True):
            stratified[slot] = block * BLOCK_SIZE + position
    return {'random': random_indices, 'stratified': stratified}
