"""Matched calibration intervention for the seed-42 Table 2 run."""
from collections import defaultdict
import json
import random

from scipy.cluster.hierarchy import cut_tree
import torch


def load_reference(path):
    if path.is_dir():
        candidates = [file for file in path.rglob("mask-random-0.6.json")
                      if file.parent.name == "uit-vsfc-table2-seed42"]
        if len(candidates) != 1:
            raise ValueError(f"Expected one seed-42 200-token Random mask in notebook output, found {candidates}")
        path = candidates[0]
    print(f"NEUTRAL REFERENCE {path}", flush=True)
    mask = json.loads(path.read_text(encoding="utf-8-sig"))
    if (mask["method"], mask["target"]) != ("random", .6) or abs(mask["actual"] - .597679710960961) > 1e-8:
        raise ValueError("Use the Random mask from seed 42, 200 tokens, FLOPs 0.6")
    return mask


def sample_neutral(rows, labels, state):
    rng = random.Random()
    rng.setstate(state)
    tokens = []
    by_slot = defaultdict(list)
    for row_id, (row, label) in enumerate(zip(rows, labels, strict=True)):
        valid = [i for i, keep in enumerate(row["attention_mask"]) if keep]
        for position in range(len(valid)):
            index = len(tokens)
            key = (len(valid), position)
            tokens.append((row_id, label, key))
            if label == 1:
                by_slot[key].append(index)
    original = rng.sample(range(len(tokens)), 200)
    selected = original.copy()
    before = sum(tokens[t][1] == 1 for t in original)
    used_rows = {tokens[t][0] for t in original}
    replaced = []
    for slot in rng.sample(range(200), 200):
        if before + len(replaced) >= 32:
            break
        old = original[slot]
        _, label, key = tokens[old]
        if label == 1:
            continue
        candidates = [t for t in by_slot[key] if tokens[t][0] not in used_rows]
        if candidates:
            new = rng.choice(candidates)
            selected[slot] = new
            used_rows.add(tokens[new][0])
            replaced.append([old, new])
    after = before + len(replaced)
    if after != 32 or before >= after:
        raise ValueError(f"Cannot reach quota 32 with exact length/position matching: {before} -> {after}")
    return selected, {"neutral_before": before, "neutral_after": after,
                      "original_tokens": original, "selected_tokens": selected,
                      "replacements": replaced}


def fixed_clusters(trees, old_mask, width):
    if len(trees) != len(old_mask):
        raise ValueError("Old mask has a different layer count")
    clusters = []
    for tree, row in zip(trees, old_mask, strict=True):
        count = sum(row)
        if len(row) != width or any(v not in (0, 1) for v in row) or not 1 <= count <= width:
            raise ValueError("Invalid old Random mask")
        clusters.append(cut_tree(tree, n_clusters=[count]).ravel())
    return clusters


def representatives(clusters, activations, size, method, rng):
    mask = torch.zeros(len(clusters), len(clusters[0]))
    for layer, labels in enumerate(clusters):
        magnitude = activations[layer].abs().reshape(-1, len(labels), size).mean(dim=(0, 2))
        groups = defaultdict(list)
        for index, label in enumerate(labels):
            groups[label].append(index)
        for group in groups.values():
            chosen = rng.choice(group) if method == "mc" else group[int(magnitude[group].argmax())]
            mask[layer, chosen] = 1
    return mask
