"""Score UVW test tokens with their original article boundaries and categories."""

from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from gpt2_masks import gates
from uvw import BLOCK_SIZE, SPLIT_BLOCKS, load_articles, pack_articles


GROUPS = ('người', 'đơn vị phân loại', 'còn lại')


def article_indices(spans, block_size):
    # Position zero in each original block has no causal prediction.
    lengths = torch.tensor([stop - start for _, start, stop in spans])
    packed = torch.repeat_interleave(torch.arange(len(spans)), lengths)
    return packed.reshape(-1, block_size)[:, 1:].flatten()


@torch.inference_mode()
def score_articles(model, masks, input_ids, articles):
    context = gates(model, *masks) if masks is not None else nullcontext()
    losses = []
    with context:
        for block in input_ids:
            ids = torch.tensor([block], device=model.device)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
            losses.append(F.cross_entropy(logits.float(), ids[0, 1:], reduction='none').double().cpu())
    return torch.bincount(articles, weights=torch.cat(losses))


def summarize(rows):
    count = sum(row['predicted_tokens'] for row in rows)
    loss = math.fsum(row['nll_sum'] for row in rows) / count if count else None
    return {'articles': len(rows), 'predicted_tokens': count, 'loss': loss,
            'perplexity': math.exp(loss) if loss is not None else None}


def load_grouped_test(tokenizer, seed, expected):
    test = load_articles(['test'], ['id', 'content', 'main_category'])['test']
    blocks, test_manifest, spans = pack_articles(test, tokenizer, SPLIT_BLOCKS['test'], seed)
    if test_manifest != expected:
        raise ValueError('Repacked articles differ from the original test subset')
    article_labels = dict(zip(test['id'], test['main_category']))
    original_blocks = list(blocks['input_ids'])
    article_for_prediction = article_indices(spans, BLOCK_SIZE)
    counts = torch.bincount(article_for_prediction, minlength=len(spans)).tolist()
    articles = [{'id': ident, 'main_category': article_labels[ident], 'predicted_tokens': count}
                for (ident, _, _), count in zip(spans, counts, strict=True)]
    return original_blocks, article_for_prediction, articles


def scored_rows(model, masks, input_ids, article_for_prediction, articles):
    sums = score_articles(model.eval(), masks, input_ids, article_for_prediction).tolist()
    return [{**article, 'nll_sum': sums[idx] if idx < len(sums) else 0.0}
            for idx, article in enumerate(articles)]


def summarize_groups(rows):
    grouped = {group: [] for group in GROUPS}
    for row in rows:
        label = row['main_category']
        grouped[label if label in GROUPS[:2] else 'còn lại'].append(row)
    return {group: summarize(entries) for group, entries in grouped.items()}
