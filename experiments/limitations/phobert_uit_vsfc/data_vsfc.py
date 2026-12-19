"""Load the official UIT-VSFC splits and select calibration sentences."""
from collections import Counter, defaultdict
import random

from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np
from transformers import PhobertTokenizer

from data import COUNTS, compact, segment


DATASET = 'uitnlp/vietnamese_students_feedback'
REVISION = '2d76906157232f87e9883fa37ebfc91ffdee1f83'
SPLITS = {'train': 11426, 'validation': 1583, 'test': 3166}
LABELS = ('negative', 'neutral', 'positive')
GROUPS = ('short', 'medium', 'long')
TOPICS = ('lecturer', 'training_program', 'facility', 'others')
STRATEGIES = ('random', 'balanced', 'light')


def load_inputs(model, revision):
    paths = {split: hf_hub_download(DATASET, f'default/{split}/0000.parquet',
                                    repo_type='dataset', revision=REVISION) for split in SPLITS}
    raw = load_dataset('parquet', data_files=paths)
    tokenizer = PhobertTokenizer.from_pretrained(model, revision=revision)
    if (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) != (0, 1, 2):
        raise ValueError('Unexpected PhoBERT special token IDs')
    if {split: len(rows) for split, rows in raw.items()} != SPLITS:
        raise ValueError('Unexpected UIT-VSFC split sizes')

    def encode(batch):
        return {'pieces': [tokenizer.encode(segment(text), add_special_tokens=False, verbose=False)
                           for text in batch['sentence']]}

    raw = raw.map(encode, batched=True)
    if any(set(rows['sentiment']) != set(range(len(LABELS))) for rows in raw.values()):
        raise ValueError('Unexpected UIT-VSFC sentiment labels')
    return raw


def window(pieces, anchor, length, *, aligned_start=None):
    room = length - 2
    start = max(0, min(anchor - room // 2, len(pieces) - room))
    content = pieces[start:start + room]
    padding = length - len(content) - 2
    offset = 0 if aligned_start is None else start - aligned_start
    end_position = 3 + len(content) if aligned_start is None else 3 + min(len(pieces), 254)
    return ([0, *content, 2, *([1] * padding)],
            [2, *range(3 + offset, 3 + offset + len(content)), end_position, *([1] * padding)],
            1 + anchor - start)


def calibration(raw_train, seed):
    unique = {}
    for row_id, row in enumerate(raw_train):
        if row['pieces']:
            unique.setdefault(compact(row['sentence']), (row_id, row['pieces']))
    pool = list(unique.values())
    rng = random.Random(seed)
    rng.shuffle(pool)
    pool.sort(key=lambda item: len(item[1]) <= 126)
    chosen = pool[:max(COUNTS)]
    examples = {128: [], 256: []}
    anchors = []
    for row_id, pieces in chosen:
        anchor = random.Random(f'{seed}:{row_id}').randrange(len(pieces))
        wide_start = max(0, min(anchor - 127, len(pieces) - 254))
        examples[128].append(window(pieces, anchor, 128, aligned_start=wide_start))
        examples[256].append(window(pieces, anchor, 256))
        anchors.append({'train_row': row_id, 'target_token': anchor, 'sentence_tokens': len(pieces)})
    if len(anchors) != max(COUNTS):
        raise ValueError('Insufficient distinct training sentences')
    for narrow, wide in zip(examples[128], examples[256], strict=True):
        assert narrow[0][narrow[2]] == wide[0][wide[2]]
        assert narrow[1][narrow[2]] == wide[1][wide[2]]
    return pool, examples, anchors


def sampling(pool, strategy, seed, bounds, *, names=GROUPS, row_groups=None, counts=COUNTS, neutral_32=False):
    rng = random.Random(seed)
    groups = defaultdict(list)
    half_budget = counts == (100,)

    def group(row_id, pieces):
        if row_groups is None:
            return length_group(len(pieces), bounds)
        return names[row_groups[row_id]]

    for item in pool:
        groups[group(*item)].append(item)
    if not all(groups[name] for name in names):
        raise ValueError('Expected all calibration groups to be nonempty')
    if strategy == 'random':
        chosen = rng.sample(pool, 200)[:100] if half_budget else rng.sample(pool, max(counts))
    else:
        uniform = {'balanced': 1, 'light': .25}[strategy]
        weights = {name: (1 - uniform) * len(groups[name]) / len(pool) + uniform / len(names)
                   for name in names}
        for bucket in groups.values():
            rng.shuffle(bucket)
        chosen, used = [], Counter()
        for count in (200,) if half_budget and neutral_32 else counts:
            while len(chosen) < count:
                name = max((name for name in names if used[name] < len(groups[name])),
                           key=lambda name: count * weights[name] - used[name])
                chosen.append(groups[name][used[name]])
                used[name] += 1
        if neutral_32:
            # Keep the first 82 negative and 86 positive draws in their original slots.
            removed = groups['negative'][82:used['negative']] + groups['positive'][86:used['positive']]
            removed_rows = {row_id for row_id, _ in removed}
            added = groups['neutral'][used['neutral']:32]
            replacements = iter(added)
            chosen = [next(replacements) if row_id in removed_rows else (row_id, pieces)
                      for row_id, pieces in chosen]
            if half_budget:
                quota = {'negative': 41, 'neutral': 16, 'positive': 43}
                subset = []
                for row_id, pieces in chosen:
                    name = group(row_id, pieces)
                    if quota[name] > 0:
                        subset.append((row_id, pieces))
                        quota[name] -= 1
                chosen = subset
    examples, anchors = [], []
    for row_id, pieces in chosen:
        position = random.Random(f'{seed}:{row_id}').randrange(len(pieces))
        examples.append(window(pieces, position, 256))
        anchors.append({'train_row': row_id, 'target_token': position, 'sentence_tokens': len(pieces),
                        'group': group(row_id, pieces)})
    quotas = {count: dict(Counter(a['group'] for a in anchors[:count])) for count in counts}
    return examples, anchors, quotas


def length_bounds(pool):
    return [int(value) for value in np.quantile([len(pieces) for _, pieces in pool], [1 / 3, 2 / 3])]


def length_group(size, bounds):
    return GROUPS[sum(size > bound for bound in bounds)]
