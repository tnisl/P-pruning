"""Unified Dual-CP calibration and 512-token QA fine-tuning runner for XLM-RoBERTa-large on ViBidLQA."""
import argparse
from collections import Counter
import gc
import hashlib
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import unicodedata

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phobert_vibidlqa'))

MODEL_ID = 'FacebookAI/xlm-roberta-large'
LENGTHS = (128, 256, 512)
MAX_QUESTION = 64
SPECIAL = 4  # <s> question </s></s> context </s>
MAX_SEQ_LEN = 512
STRIDE = 128


def jaccard(left, right):
    a, b = left.bool(), right.bool()
    return float((a & b).sum() / (a | b).sum())


def build_aligned_windows(rows, tokenizer, seed, max_pos_emb, max_count):
    from data import compact

    by_ctx = {}
    for row in rows:
        by_ctx.setdefault(compact(row['context']), []).append(row)

    rng = random.Random(seed)
    items = []
    for ctx_idx, key in enumerate(sorted(by_ctx)):
        row = rng.choice(by_ctx[key])
        q_ids = tokenizer.encode(row['question'], add_special_tokens=False)[:MAX_QUESTION]
        c_ids = tokenizer.encode(row['context'], add_special_tokens=False)
        if c_ids:
            items.append((ctx_idx, q_ids, c_ids))

    rng.shuffle(items)
    items.sort(key=lambda x: (0 if len(x[2]) > 256 else (1 if len(x[2]) > 128 else 2)))
    chosen = items[:max_count]
    if len(chosen) < max_count:
        raise ValueError(f'Insufficient distinct contexts: {len(chosen)} < {max_count}')

    paired, anchors = {length: [] for length in LENGTHS}, []
    for ctx_idx, q_ids, c_ids in chosen:
        c_len = len(c_ids)
        anchor = random.Random(f'{seed}:{ctx_idx}').randrange(c_len)
        first = len(q_ids) + 3
        wide_room = max(LENGTHS) - len(q_ids) - SPECIAL
        wide_start = max(0, min(anchor - wide_room // 2, c_len - wide_room))
        wide_end = min(c_len, wide_start + wide_room)
        end_pos = 2 + first + (wide_end - wide_start)
        assert end_pos < max_pos_emb

        for length in LENGTHS:
            room = length - len(q_ids) - SPECIAL
            start = 0 if c_len <= room else max(wide_start, min(anchor - room // 2, wide_end - room))
            content = c_ids[start:start + room]
            pad = room - len(content)
            offset = start - wide_start
            ids = [0, *q_ids, 2, 2, *content, 2, *([1] * pad)]
            pos = [*range(2, first + 2), *range(first + offset + 2, first + offset + len(content) + 2), end_pos, *([1] * pad)]
            target = first + (anchor - start)
            assert len(ids) == len(pos) == length and 0 <= target < length
            paired[length].append((ids, pos, target))

        ref_ids, ref_pos, ref_t = paired[max(LENGTHS)][-1]
        for length in LENGTHS:
            ids, pos, target = paired[length][-1]
            assert ids[target] == ref_ids[ref_t] and pos[target] == ref_pos[ref_t]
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
        return lambda _, args: rows.append(args[0][torch.arange(len(cur_targets), device=args[0].device), cur_targets].float().cpu())

    for layer in range(layers):
        hooks.append(arch.get_attn_o(layer).register_forward_pre_hook(capture(heads[layer])))
        hooks.append(arch.get_ffn2(layer).register_forward_pre_hook(capture(neurons[layer])))
    try:
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                ids, pos, targets = (torch.tensor(col, device=device) for col in zip(*examples[start:start + batch_size], strict=True))
                cur_targets = targets
                model.roberta(input_ids=ids, position_ids=pos, attention_mask=ids.ne(model.config.pad_token_id))
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(rows) for rows in heads], [torch.cat(rows) for rows in neurons]


def normalized_words(text):
    return ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text.lower()).split()


def find_char_spans(context, answer, compact_fn):
    char_pos = [i for i, ch in enumerate(context) if not ch.isspace() and ch != '_']
    haystack, needle = compact_fn(context).lower(), compact_fn(answer).lower()
    spans = []
    if needle:
        for m in re.finditer(r'(?=' + re.escape(needle) + r')', haystack):
            s, e = char_pos[m.start()], char_pos[m.start() + len(needle) - 1] + 1
            if (s and context[s - 1].isalnum() and context[s].isalnum()) or (e < len(context) and context[e - 1].isalnum() and context[e].isalnum()):
                continue
            spans.append((s, e))
    return spans


def build_qa_features(rows, tokenizer, compact_fn, *, train=False):
    row_spans = [find_char_spans(r['context'], r['extractive_answer'], compact_fn) for r in rows]
    enc = tokenizer(
        [r['question'] for r in rows], [r['context'] for r in rows],
        truncation='only_second', max_length=MAX_SEQ_LEN, stride=STRIDE,
        return_overflowing_tokens=True, return_offsets_mapping=True, padding='max_length',
    )
    features, refs, covered, seen = [], [], [False] * len(rows), set()
    for i in range(len(enc['input_ids'])):
        row_id = enc['overflow_to_sample_mapping'][i]
        ctx_idx = [j for j, sid in enumerate(enc.sequence_ids(i)) if sid == 1]
        if not ctx_idx:
            continue
        first, last = ctx_idx[0], ctx_idx[-1]
        win_off = [(int(enc['offset_mapping'][i][j][0]), int(enc['offset_mapping'][i][j][1])) for j in range(first, last + 1)]
        non_empty = [(k, a, b) for k, (a, b) in enumerate(win_off) if b > a]
        span = None
        if non_empty:
            ws, we = non_empty[0][1], non_empty[-1][2]
            for s, e in row_spans[row_id]:
                if ws <= s and e <= we:
                    ov = [k for k, a, b in non_empty if b > s and a < e]
                    if ov:
                        span = (first + ov[0], first + ov[-1])
                        break
        if span is not None:
            covered[row_id] = True
        if train:
            if span is None or row_id in seen:
                continue
            seen.add(row_id)
        start_pos, end_pos = span if span is not None else (0, 0)
        features.append({'input_ids': enc['input_ids'][i], 'attention_mask': enc['attention_mask'][i], 'start_positions': start_pos, 'end_positions': end_pos})
        refs.append((row_id, first, last - first + 1, win_off))
    return features, refs, {'examples': len(rows), 'matched_answers': sum(bool(s) for s in row_spans), 'covered_answers': sum(covered), 'features': len(features)}


def score_predictions(starts, ends, rows, refs):
    import numpy as np

    best = [(-float('inf'), '') for _ in rows]
    for sl, el, (row_id, first, count, win_off) in zip(starts, ends, refs, strict=True):
        if not count:
            continue
        joint = sl[first:first + count, None] + el[None, first:first + count]
        joint[np.tril_indices(count, -1)] = -np.inf
        s, e = np.unravel_index(joint.argmax(), joint.shape)
        if float(joint[s, e]) > best[row_id][0]:
            a, b = win_off[s][0], win_off[e][1]
            best[row_id] = (float(joint[s, e]), rows[row_id]['context'][a:b] if a <= b else '')

    em_sum, f1_sum = 0, 0.0
    for row, (_, pred) in zip(rows, best, strict=True):
        a, g = normalized_words(row['extractive_answer']), normalized_words(pred)
        em_sum += int(a == g)
        common = sum((Counter(a) & Counter(g)).values())
        f1_sum += 2 * common / (len(a) + len(g)) if a or g else 1.0
    return {'exact_match': 100.0 * em_sum / len(rows), 'f1': 100.0 * f1_sum / len(rows)}


def finetune_one(model, head_mask, ffn_mask, datasets, rows_by_split, refs_by_split, ckpt_dir, seed, arch_fn):
    from transformers import Trainer, TrainingArguments, default_data_collator

    arch_fn(model).prune(head_mask, ffn_mask)
    args = TrainingArguments(
        output_dir=str(ckpt_dir), learning_rate=2e-5, num_train_epochs=3,
        per_device_train_batch_size=4, gradient_accumulation_steps=8, per_device_eval_batch_size=8,
        seed=seed, data_seed=seed, fp16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=1, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model='eval_f1', greater_is_better=True,
        report_to='none', dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=datasets['train'], eval_dataset=datasets['dev'],
        data_collator=default_data_collator,
        compute_metrics=lambda p: score_predictions(*p.predictions[:2], rows_by_split['dev'], refs_by_split['dev']),
    )
    t0 = time.perf_counter()
    trainer.train()
    runtime = round(time.perf_counter() - t0, 2)
    dev_eval = trainer.evaluate()
    trainer.compute_metrics = None
    test_scores = score_predictions(*trainer.predict(datasets['test']).predictions[:2], rows_by_split['test'], refs_by_split['test'])
    del trainer
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return {
        'dev_em': float(dev_eval['eval_exact_match']), 'dev_f1': float(dev_eval['eval_f1']),
        'test_em': float(test_scores['exact_match']), 'test_f1': float(test_scores['f1']),
        'train_runtime_seconds': runtime,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('calibrate', 'finetune'), default='finetune')
    parser.add_argument('--budget', type=int, choices=(200, 400), default=200)
    parser.add_argument('--dtype', choices=('auto', 'fp16', 'fp32'), default='auto')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer, set_seed

    from data import compact, read_rows, split_training
    from run import DATA_REV, DATASET, FLOPS, LAMBDA, SEED, architecture, make_recipe, save

    has_cuda = torch.cuda.is_available()
    if args.mode == 'finetune':
        assert has_cuda, 'CUDA GPU is required for fine-tuning'
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if has_cuda else 0.0
    load_dtype = torch.float16 if (args.dtype == 'fp16' or (args.dtype == 'auto' and has_cuda and vram_gb <= 6.0)) else torch.float32
    batch_size = args.batch_size or (2 if (has_cuda and vram_gb <= 6.0) else 4)

    torch.set_num_threads(4)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, token=False)
    config = AutoConfig.from_pretrained(MODEL_ID, token=False)

    train_csv = Path(hf_hub_download(DATASET, 'ViBiDLQA_train.csv', repo_type='dataset', revision=DATA_REV))
    train_rows, dev_rows = split_training(read_rows(train_csv), SEED)
    paired, anchors, n_distinct = build_aligned_windows(train_rows, tokenizer, SEED, config.max_position_embeddings, args.budget)

    save(args.output / 'anchors.json', anchors)
    save(args.output / 'manifest.json', {
        'model': MODEL_ID, 'mode': args.mode, 'budget': args.budget, 'context_windows': list(LENGTHS),
        'device': torch.cuda.get_device_name(0) if has_cuda else 'CPU', 'dtype': str(load_dtype),
        'dataset': DATASET, 'dataset_revision': DATA_REV, 'distinct_train_contexts': n_distinct,
        'train_csv_sha256': hashlib.sha256(train_csv.read_bytes()).hexdigest(),
        'target_flops': FLOPS, 'lambda': LAMBDA, 'seed': SEED,
    })

    cal_model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID, attn_implementation='eager', dtype=load_dtype, token=False)
    if has_cuda:
        cal_model = cal_model.cuda()
    arch = architecture(cal_model)

    masks, results = {}, {}
    for length in LENGTHS:
        key = f'context_{length}_calibration_{args.budget}'
        heads, neurons = collect_activations(arch, paired[length], batch_size=batch_size)
        masks[key], rec = make_recipe(arch.model_config, heads, neurons, args.budget)
        rec.update({
            'context_length': length, 'calibration_count': args.budget,
            'head_cosine_mean_of_medians': float(statistics.mean(rec['head_median_cosine_by_layer'])),
            'ffn_cosine_mean_of_medians': float(statistics.mean(rec['ffn_median_cosine_by_layer'])),
        })
        results[key] = rec
        del heads, neurons
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    ref_512, ref_256 = masks[f'context_512_calibration_{args.budget}'], masks[f'context_256_calibration_{args.budget}']
    for length in LENGTHS:
        key = f'context_{length}_calibration_{args.budget}'
        cur = masks[key]
        results[key]['jaccard_vs_512'] = {'heads': jaccard(cur[0], ref_512[0]), 'neurons': jaccard(cur[1], ref_512[1])}
        results[key]['jaccard_vs_256'] = {'heads': jaccard(cur[0], ref_256[0]), 'neurons': jaccard(cur[1], ref_256[1])}
    save(args.output / 'results.json', results)

    del cal_model, arch
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    if args.mode == 'finetune':
        test_csv = Path(hf_hub_download(DATASET, 'ViBiDLQA_test.csv', repo_type='dataset', revision=DATA_REV))
        rows_by_split = {'train': train_rows, 'dev': dev_rows, 'test': read_rows(test_csv)}
        qa_feats, qa_refs = {}, {}
        for split, split_rows in rows_by_split.items():
            qa_feats[split], qa_refs[split], _ = build_qa_features(split_rows, tokenizer, compact, train=(split == 'train'))
        datasets = {k: Dataset.from_list(qa_feats[k]) for k in ('train', 'dev', 'test')}
        ckpt_root = Path(tempfile.mkdtemp(prefix='xlmr-vibidlqa-ft-'))
        try:
            for length in LENGTHS:
                key = f'context_{length}_calibration_{args.budget}'
                set_seed(SEED)
                model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID, attn_implementation='eager', token=False)
                ft = finetune_one(model, *masks[key], datasets, rows_by_split, qa_refs, ckpt_root / key, SEED, architecture)
                results[key].update(ft)
                save(args.output / 'results.json', results)
                print(f'DONE {key}: dev={ft["dev_em"]:.2f}/{ft["dev_f1"]:.2f} test={ft["test_em"]:.2f}/{ft["test_f1"]:.2f}', flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            shutil.rmtree(ckpt_root, ignore_errors=True)

    print(f'ALL DONE mode={args.mode} budget={args.budget} elapsed={time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
