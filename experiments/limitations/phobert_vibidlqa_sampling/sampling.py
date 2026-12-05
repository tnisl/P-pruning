"""Select one calibration token per distinct ViBidLQA context."""
from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phobert_vibidlqa'))
from data import COUNTS, STRIDE, capacity, compact, input_ids

GROUPS = ('1_window', '2_windows', '3_plus_windows')
STRATEGIES = ('random', 'balanced', 'light')


def group(row):
    extra = max(0, len(row['context']) - capacity(row, 256))
    windows = 1 + (extra + STRIDE - 1) // STRIDE
    return GROUPS[min(windows, 3) - 1]


def sample(raw_rows, rows, strategy, seed):
    contexts = {}
    for i, (raw, row) in enumerate(zip(raw_rows, rows, strict=True)):
        if row['context']:
            contexts.setdefault(compact(raw['context']), []).append(i)
    question_rng = random.Random(seed)
    representatives = [question_rng.choice(indices) for indices in contexts.values()]
    buckets = {name: [] for name in GROUPS}
    anchors = {}
    for i in representatives:
        row = rows[i]
        label = group(row)
        buckets[label].append(i)
        token = random.Random(f'{seed}:{i}').randrange(len(row['context']))
        room = capacity(row, 256)
        start = max(0, min(token - room // 2, len(row['context']) - room))
        ids = input_ids(row, start, start + room)
        target = len(row['question']) + 3 + token - start
        anchors[i] = (ids, list(range(2, len(ids) + 2)), target,
                      {'train_row': i, 'group': label, 'context_token': token,
                       'window_start': start, 'input_tokens': len(ids)})

    rng = random.Random(seed)
    targets = {}
    if strategy == 'random':
        indices = rng.sample(representatives, max(COUNTS))
        for count in COUNTS:
            targets[count] = {name: count * len(buckets[name]) / len(representatives) for name in GROUPS}
    else:
        for bucket in buckets.values():
            rng.shuffle(bucket)
        weights = {name: (1 / 3 if strategy == 'balanced' else
                          .75 * len(buckets[name]) / len(representatives) + .25 / 3) for name in GROUPS}
        indices, used = [], Counter()
        for count in COUNTS:
            targets[count] = {name: count * weights[name] for name in GROUPS}
            while len(indices) < count:
                name = max((name for name in GROUPS if used[name] < len(buckets[name])),
                           key=lambda name: targets[count][name] - used[name])
                indices.append(buckets[name][used[name]])
                used[name] += 1

    selected = [anchors[i] for i in indices]
    actual = {count: dict(Counter(a[3]['group'] for a in selected[:count])) for count in COUNTS}
    return selected, {'pool': {name: len(buckets[name]) for name in GROUPS},
                      'target': targets, 'actual': actual}
