"""Build a pinned Vietnamese Wikipedia subset for the Figure 3 comparison."""

import hashlib
import json

from datasets import Dataset, load_dataset


DATASET = 'undertheseanlp/UVW-2026'
REVISION = 'a0a79294e4568137e25828bb3f2a4cde8546e1fb'
BLOCK_SIZE = 512
# Roughly match the scale of WikiText-2 with a budget in GPT-2 tokens.
SPLIT_BLOCKS = {'train': 4096, 'validation': 426, 'test': 480}


def make_blocks(articles, tokenizer, count, seed):
    budget = count * BLOCK_SIZE
    token_ids = []
    article_ids = []
    for batch in articles.shuffle(seed=seed).iter(batch_size=32):
        encodings = tokenizer(batch['content'], return_attention_mask=False, verbose=False)['input_ids']
        for article_id, encoding in zip(batch['id'], encodings):
            if not encoding:
                continue
            article_ids.append(article_id)
            token_ids.extend(encoding)
            token_ids.append(tokenizer.eos_token_id)
            if len(token_ids) >= budget:
                break
        if len(token_ids) >= budget:
            break
    if len(token_ids) < budget:
        raise ValueError(f'UVW split has {len(token_ids)} tokens, expected at least {budget}')

    input_ids = [token_ids[start:start + BLOCK_SIZE] for start in range(0, budget, BLOCK_SIZE)]
    blocks = Dataset.from_dict({
        'input_ids': input_ids,
        'attention_mask': [[1] * BLOCK_SIZE] * count,
        'labels': input_ids,
    })
    article_hash = hashlib.sha256(json.dumps(article_ids, ensure_ascii=False).encode('utf-8')).hexdigest()
    return blocks, {'articles': len(article_ids), 'article_ids_sha256': article_hash, 'tokens': budget}


def load_uvw(tokenizer, seed):
    urls = {split: f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{split}.parquet'
            for split in SPLIT_BLOCKS}
    raw = load_dataset('parquet', data_files=urls, columns=['id', 'content'])
    data = {}
    manifest = {'dataset': DATASET, 'revision': REVISION, 'seed': seed, 'splits': {}}
    for split, count in SPLIT_BLOCKS.items():
        data['valid' if split == 'validation' else split], manifest['splits'][split] = make_blocks(
            raw[split], tokenizer, count, seed)
    return data, manifest
