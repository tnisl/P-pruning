"""Paired UVW calibration windows that differ only in their preceding context."""

from bisect import bisect_right
from itertools import accumulate
import random

import numpy as np
import torch


CONTEXT_LENGTHS = (128, 512, 1024)
ANCHOR_COUNT = 200


def sample_windows(tokens, spans, seed, length=1024, count=ANCHOR_COUNT):
    # Leave out each span's final position, which may be the appended EOS.
    ends = list(accumulate(max(0, stop - start - length) for _, start, stop in spans))
    if not ends or ends[-1] < count:
        raise ValueError(f'Need {count} in-article anchors with {length} tokens of context')
    windows, anchors = [], []
    for rank in random.Random(seed).sample(range(ends[-1]), count):
        idx = bisect_right(ends, rank)
        article, start, _ = spans[idx]
        offset = length - 1 + rank - (ends[idx - 1] if idx else 0)
        end = start + offset + 1
        windows.append(tokens[end - length:end])
        anchors.append({'article_id': article, 'token_offset': offset, 'token_id': tokens[end - 1]})
    return torch.tensor(windows, dtype=torch.long), anchors


@torch.inference_mode()
def collect_aligned(architecture, windows, length, batch_size):
    """Read only the final activation at the same token and position in each window."""
    device = architecture.model.device
    model = architecture.model.eval()
    layers = architecture.model_config['layer_num']
    attention = [[] for _ in range(layers)]
    neurons = [[] for _ in range(layers)]
    handles = []

    def capture(cache):
        def hook(_, inputs):
            # Clone on CPU too, so the last-token slice owns no full-sequence storage.
            cache.append(inputs[0][:, -1, :].to('cpu', copy=True))
        return hook

    for layer in range(layers):
        handles.append(architecture.get_attn_o(layer).register_forward_pre_hook(capture(attention[layer])))
        handles.append(architecture.get_ffn2(layer).register_forward_pre_hook(capture(neurons[layer])))
    try:
        positions = torch.arange(windows.shape[1] - length, windows.shape[1], device=device).unsqueeze(0)
        for batch in windows.split(batch_size):
            # Use the transformer directly to avoid computing unused vocabulary logits.
            model.transformer(input_ids=batch[:, -length:].to(device), position_ids=positions, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return [torch.cat(rows) for rows in attention], [torch.cat(rows) for rows in neurons]


def similarity_summary(distances):
    width = distances[0].shape[0]
    row, col = torch.triu_indices(width, width, offset=1)
    summary = []
    for layer, distance in enumerate(distances):
        similarities = (1 - distance[row, col]).numpy()
        median, p90 = np.quantile(similarities, (0.5, 0.9))
        top_count = max(1, (len(similarities) + 9) // 10)
        top = np.partition(similarities, len(similarities) - top_count)[-top_count:]
        summary.append({'layer': layer, 'median': float(median), 'p90': float(p90),
                        'top10_mean': float(top.mean())})
    return summary


def mask_jaccard(left, right):
    left, right = left.bool(), right.bool()
    return float((left & right).sum() / (left | right).sum())
