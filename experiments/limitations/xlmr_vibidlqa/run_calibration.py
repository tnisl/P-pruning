"""Measure Dual-CP calibration cosine similarity and mask overlap on XLM-RoBERTa-large and ViBidLQA."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

LIMITATIONS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIMITATIONS / 'phobert_vibidlqa'))

MODEL_ID = 'FacebookAI/xlm-roberta-large'
LENGTHS = (128, 256, 512)
COUNTS = (200, 400)
MAX_QUESTION = 64
SPECIAL = 4  # <s> question </s></s> context </s>


def jaccard(left, right):
    a, b = left.bool(), right.bool()
    return float((a & b).sum() / (a | b).sum())


def build_aligned_windows(rows, tokenizer, seed, max_pos_emb):
    from data import compact

    by_ctx = {}
    for row in rows:
        by_ctx.setdefault(compact(row['context']), []).append(row)

    rng = random.Random(seed)
    items = []
    for ctx_idx, key in enumerate(sorted(by_ctx)):
        chosen_row = rng.choice(by_ctx[key])
        q_ids = tokenizer.encode(chosen_row['question'], add_special_tokens=False)[:MAX_QUESTION]
        c_ids = tokenizer.encode(chosen_row['context'], add_special_tokens=False)
        if c_ids:
            items.append((ctx_idx, q_ids, c_ids))

    rng.shuffle(items)
    items.sort(key=lambda item: (0 if len(item[2]) > 256 else (1 if len(item[2]) > 128 else 2)))
    chosen = items[:max(COUNTS)]
    if len(chosen) < max(COUNTS):
        raise ValueError(f'Insufficient distinct contexts: {len(chosen)} < {max(COUNTS)}')

    paired = {length: [] for length in LENGTHS}
    anchors = []

    for ctx_idx, q_ids, c_ids in chosen:
        c_len = len(c_ids)
        anchor = random.Random(f'{seed}:{ctx_idx}').randrange(c_len)
        first = len(q_ids) + 3
        wide_room = max(LENGTHS) - len(q_ids) - SPECIAL
        wide_start = max(0, min(anchor - wide_room // 2, c_len - wide_room))
        wide_span_end = min(c_len, wide_start + wide_room)
        end_pos = 2 + first + (wide_span_end - wide_start)
        if end_pos >= max_pos_emb:
            raise ValueError(f'Position {end_pos} exceeds max_position_embeddings={max_pos_emb}')

        for length in LENGTHS:
            room = length - len(q_ids) - SPECIAL
            if c_len <= room:
                start = 0
            else:
                start = max(wide_start, min(anchor - room // 2, wide_span_end - room))
            content = c_ids[start:start + room]
            padding = room - len(content)
            offset = start - wide_start
            assert offset >= 0 and start + len(content) <= wide_span_end

            ids = [0, *q_ids, 2, 2, *content, 2, *([1] * padding)]
            positions = [
                *range(2, first + 2),
                *range(first + offset + 2, first + offset + len(content) + 2),
                end_pos,
                *([1] * padding),
            ]
            target = first + (anchor - start)
            assert len(ids) == len(positions) == length
            assert 0 <= target < len(ids) and 0 <= max(positions) < max_pos_emb
            paired[length].append((ids, positions, target))

        ref_ids, ref_pos, ref_t = paired[max(LENGTHS)][-1]
        for length in LENGTHS:
            ids, pos, target = paired[length][-1]
            assert ids[target] == ref_ids[ref_t]
            assert pos[target] == ref_pos[ref_t]

        anchors.append({
            'ctx_idx': ctx_idx,
            'question_tokens': len(q_ids),
            'context_tokens': c_len,
            'total_seq_tokens': len(q_ids) + c_len + SPECIAL,
            'target_context_token': anchor,
        })

    return paired, anchors, len(items)


def collect_activations(arch, examples, batch_size):
    import torch

    model = arch.model.eval()
    device = next(model.parameters()).device
    layers = arch.model_config['layer_num']
    heads, neurons, hooks = [[] for _ in range(layers)], [[] for _ in range(layers)], []
    cur_targets = None

    def capture(rows):
        def hook(_, args):
            values = args[0]
            rows.append(values[torch.arange(len(cur_targets), device=values.device), cur_targets].float().cpu())
        return hook

    for layer in range(layers):
        hooks.append(arch.get_attn_o(layer).register_forward_pre_hook(capture(heads[layer])))
        hooks.append(arch.get_ffn2(layer).register_forward_pre_hook(capture(neurons[layer])))
    try:
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                ids, positions, targets = (
                    torch.tensor(col, device=device) for col in zip(*examples[start:start + batch_size], strict=True)
                )
                cur_targets = targets
                attention_mask = ids.ne(model.config.pad_token_id)
                model.roberta(input_ids=ids, position_ids=positions, attention_mask=attention_mask)
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(rows) for rows in heads], [torch.cat(rows) for rows in neurons]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dtype', choices=('auto', 'fp16', 'fp32'), default='auto')
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()

    t0 = time.perf_counter()
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer, set_seed

    from data import read_rows, split_training
    from run import DATA_REV, DATASET, FLOPS, LAMBDA, SEED, architecture, make_recipe, save

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    set_seed(SEED)

    has_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else 'CPU'
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if has_cuda else 0.0
    if args.dtype == 'fp16':
        load_dtype = torch.float16
    elif args.dtype == 'fp32':
        load_dtype = torch.float32
    else:
        load_dtype = torch.float16 if (has_cuda and vram_gb <= 6.0) else torch.float32
    batch_size = args.batch_size or (2 if (has_cuda and vram_gb <= 6.0) else 4)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
    config = AutoConfig.from_pretrained(MODEL_ID, token=False)
    assert (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) == (0, 1, 2)
    assert config.max_position_embeddings == 514

    train_csv = Path(hf_hub_download(DATASET, 'ViBiDLQA_train.csv', repo_type='dataset', revision=DATA_REV))
    train_rows, _ = split_training(read_rows(train_csv), SEED)
    paired, anchors, n_distinct_ctx = build_aligned_windows(train_rows, tokenizer, SEED, config.max_position_embeddings)

    stats = {
        str(n): {
            'context_gt_128': sum(a['context_tokens'] > 128 for a in anchors[:n]),
            'context_gt_256': sum(a['context_tokens'] > 256 for a in anchors[:n]),
            'total_seq_gt_128': sum(a['total_seq_tokens'] > 128 for a in anchors[:n]),
            'total_seq_gt_256': sum(a['total_seq_tokens'] > 256 for a in anchors[:n]),
            'min_context_tokens': min(a['context_tokens'] for a in anchors[:n]),
            'median_context_tokens': float(statistics.median(a['context_tokens'] for a in anchors[:n])),
            'max_context_tokens': max(a['context_tokens'] for a in anchors[:n]),
        }
        for n in COUNTS
    }

    manifest = {
        'model': MODEL_ID,
        'device': device_name,
        'dtype': str(load_dtype),
        'batch_size': batch_size,
        'dataset': DATASET,
        'dataset_revision': DATA_REV,
        'train_csv_sha256': hashlib.sha256(train_csv.read_bytes()).hexdigest(),
        'distinct_train_contexts': n_distinct_ctx,
        'context_windows': list(LENGTHS),
        'calibration_counts': list(COUNTS),
        'seed': SEED,
        'target_flops': FLOPS,
        'lambda': LAMBDA,
        'length_audit': stats,
        'mode': 'calibration_only_no_finetune',
    }
    save(args.output / 'manifest.json', manifest)
    save(args.output / 'anchors.json', anchors)

    model = AutoModelForQuestionAnswering.from_pretrained(
        MODEL_ID, attn_implementation='eager', dtype=load_dtype, token=False,
    )
    if has_cuda:
        model = model.cuda()
    arch = architecture(model)

    masks, results = {}, {}
    for length in LENGTHS:
        heads, neurons = collect_activations(arch, paired[length], batch_size=batch_size)
        for count in COUNTS:
            key = f'context_{length}_calibration_{count}'
            masks[key], rec = make_recipe(arch.model_config, heads, neurons, count)
            rec['head_cosine_mean_of_medians'] = float(statistics.mean(rec['head_median_cosine_by_layer']))
            rec['ffn_cosine_mean_of_medians'] = float(statistics.mean(rec['ffn_median_cosine_by_layer']))
            rec['context_length'] = length
            rec['calibration_count'] = count
            results[key] = rec
        del heads, neurons
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    for count in COUNTS:
        ref_512 = masks[f'context_512_calibration_{count}']
        ref_256 = masks[f'context_256_calibration_{count}']
        for length in LENGTHS:
            key = f'context_{length}_calibration_{count}'
            cur = masks[key]
            results[key]['jaccard_vs_512'] = {
                'heads': jaccard(cur[0], ref_512[0]),
                'neurons': jaccard(cur[1], ref_512[1]),
            }
            results[key]['jaccard_vs_256'] = {
                'heads': jaccard(cur[0], ref_256[0]),
                'neurons': jaccard(cur[1], ref_256[1]),
            }

    total_seconds = round(time.perf_counter() - t0, 2)
    save(args.output / 'results.json', {'elapsed_seconds': total_seconds, 'results': results})
    print(json.dumps({'elapsed_seconds': total_seconds, 'length_audit': stats}, indent=2), flush=True)


if __name__ == '__main__':
    main()
