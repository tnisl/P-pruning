"""Run Dual-CP calibration and 512-token QA fine-tuning for XLM-RoBERTa-large on ViBidLQA."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time
import unicodedata

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'phobert_vibidlqa'))
sys.path.insert(0, str(HERE))

MODEL_ID = 'FacebookAI/xlm-roberta-large'
LENGTHS = (128, 256, 512)
MAX_SEQ_LEN = 512
STRIDE = 128


def find_char_spans(context, answer, compact_fn):
    char_positions = [i for i, ch in enumerate(context) if not ch.isspace() and ch != '_']
    haystack = compact_fn(context).lower()
    answer_match = compact_fn(answer).lower()
    spans = []
    if answer_match:
        for match in re.finditer(r'(?=' + re.escape(answer_match) + r')', haystack):
            start = char_positions[match.start()]
            stop = char_positions[match.start() + len(answer_match) - 1] + 1
            if ((start and context[start - 1].isalnum() and context[start].isalnum()) or
                    (stop < len(context) and context[stop - 1].isalnum() and context[stop].isalnum())):
                continue
            spans.append((start, stop))
    return spans


def build_qa_features(rows, tokenizer, compact_fn, *, train=False):
    row_char_spans = [find_char_spans(row['context'], row['extractive_answer'], compact_fn) for row in rows]
    enc = tokenizer(
        [row['question'] for row in rows],
        [row['context'] for row in rows],
        truncation='only_second',
        max_length=MAX_SEQ_LEN,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding='max_length',
    )

    features, references = [], []
    row_has_answer = [False] * len(rows)
    train_seen = set()

    for feat_idx in range(len(enc['input_ids'])):
        row_id = enc['overflow_to_sample_mapping'][feat_idx]
        seq_ids = enc.sequence_ids(feat_idx)
        offsets = enc['offset_mapping'][feat_idx]
        ctx_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
        if not ctx_indices:
            continue
        first, last = ctx_indices[0], ctx_indices[-1]
        count = last - first + 1
        assert count == len(ctx_indices), f'Non-contiguous context sequence_ids in feature {feat_idx}'
        window_offsets = [(int(offsets[i][0]), int(offsets[i][1])) for i in range(first, last + 1)]
        non_empty = [(k, a, b) for k, (a, b) in enumerate(window_offsets) if b > a]

        span = None
        if non_empty:
            win_char_start, win_char_end = non_empty[0][1], non_empty[-1][2]
            for s, e in row_char_spans[row_id]:
                if win_char_start <= s and e <= win_char_end:
                    overlaps = [k for k, a, b in non_empty if b > s and a < e]
                    if overlaps:
                        span = (first + overlaps[0], first + overlaps[-1])
                        break

        if span is not None:
            row_has_answer[row_id] = True

        if train:
            if span is None or row_id in train_seen:
                continue
            train_seen.add(row_id)
            start_pos, end_pos = span
        else:
            start_pos, end_pos = span if span is not None else (0, 0)

        features.append({
            'input_ids': enc['input_ids'][feat_idx],
            'attention_mask': enc['attention_mask'][feat_idx],
            'start_positions': start_pos,
            'end_positions': end_pos,
        })
        references.append((row_id, first, count, window_offsets))

    return features, references, {
        'examples': len(rows),
        'matched_answers': sum(bool(s) for s in row_char_spans),
        'covered_answers': sum(row_has_answer),
        'features': len(features),
    }


def normalized_words(text):
    return ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text.lower()).split()


def score_predictions(starts, ends, rows, references):
    import numpy as np

    best = [(-float('inf'), '') for _ in rows]
    for start_logits, end_logits, (row_id, first, count, window_offsets) in zip(starts, ends, references, strict=True):
        if not count:
            continue
        start_scores = start_logits[first:first + count]
        end_scores = end_logits[first:first + count]
        joint = start_scores[:, None] + end_scores[None, :]
        joint[np.tril_indices(count, -1)] = -np.inf
        start, end = np.unravel_index(joint.argmax(), joint.shape)
        joint_score = float(joint[start, end])
        if joint_score > best[row_id][0]:
            a, b = window_offsets[start][0], window_offsets[end][1]
            pred_text = rows[row_id]['context'][a:b] if a <= b else ''
            best[row_id] = (joint_score, pred_text)

    values = []
    for row, (_, prediction) in zip(rows, best, strict=True):
        actual = normalized_words(row['extractive_answer'])
        guess = normalized_words(prediction)
        exact = actual == guess
        common = sum((Counter(actual) & Counter(guess)).values())
        f1 = 2 * common / (len(actual) + len(guess)) if actual or guess else 1.0
        values.append((exact, f1))

    return {
        'exact_match': 100.0 * sum(em for em, _ in values) / len(rows),
        'f1': 100.0 * sum(f1 for _, f1 in values) / len(rows),
    }


def sanity_check_features(train_rows, train_features, train_refs):
    assert train_features, 'Empty train features'
    f1_scores = []
    for feat, (row_id, first, count, window_offsets) in zip(train_features[:50], train_refs[:50], strict=True):
        s, e = feat['start_positions'], feat['end_positions']
        assert first <= s <= e < first + count
        a, b = window_offsets[s - first][0], window_offsets[e - first][1]
        extracted = train_rows[row_id]['context'][a:b]
        actual = normalized_words(train_rows[row_id]['extractive_answer'])
        guess = normalized_words(extracted)
        common = sum((Counter(actual) & Counter(guess)).values())
        f1_scores.append(2 * common / (len(actual) + len(guess)) if actual or guess else 1.0)
    assert statistics.mean(f1_scores) >= 0.95


def finetune_one(model, head_mask, ffn_mask, datasets, rows_by_split, refs_by_split, ckpt_dir, seed, arch_fn):
    from transformers import Trainer, TrainingArguments, default_data_collator

    arch_fn(model).prune(head_mask, ffn_mask)
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=2e-5,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=8,
        seed=seed,
        data_seed=seed,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model='eval_f1',
        greater_is_better=True,
        report_to='none',
        dataloader_num_workers=0,
    )

    def dev_metrics(prediction):
        return score_predictions(*prediction.predictions[:2], rows_by_split['dev'], refs_by_split['dev'])

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets['train'],
        eval_dataset=datasets['dev'],
        data_collator=default_data_collator,
        compute_metrics=dev_metrics,
    )
    t0 = time.perf_counter()
    train_out = trainer.train()
    train_runtime = round(time.perf_counter() - t0, 2)
    dev_eval = trainer.evaluate()
    trainer.compute_metrics = None
    test_pred = trainer.predict(datasets['test'])
    test_scores = score_predictions(*test_pred.predictions[:2], rows_by_split['test'], refs_by_split['test'])

    del trainer
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return {
        'dev_em': float(dev_eval['eval_exact_match']),
        'dev_f1': float(dev_eval['eval_f1']),
        'test_em': float(test_scores['exact_match']),
        'test_f1': float(test_scores['f1']),
        'train_runtime_seconds': train_runtime,
        'trainer_train_runtime': float(train_out.metrics.get('train_runtime', train_runtime)),
        'dev': dev_eval,
        'test': test_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, choices=(200, 400), default=200)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer, set_seed

    from data import compact, read_rows, split_training
    from run import DATA_REV, DATASET, FLOPS, LAMBDA, SEED, architecture, make_recipe, save
    from run_calibration import build_aligned_windows, collect_activations, jaccard

    assert torch.cuda.is_available(), 'CUDA GPU is required'
    torch.set_num_threads(4)
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, token=False)
    config = AutoConfig.from_pretrained(MODEL_ID, token=False)
    assert tokenizer.is_fast and (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) == (0, 1, 2)
    assert config.max_position_embeddings == 514

    train_csv = Path(hf_hub_download(DATASET, 'ViBiDLQA_train.csv', repo_type='dataset', revision=DATA_REV))
    test_csv = Path(hf_hub_download(DATASET, 'ViBiDLQA_test.csv', repo_type='dataset', revision=DATA_REV))
    raw_train, raw_test = read_rows(train_csv), read_rows(test_csv)
    assert (len(raw_train), len(raw_test)) == (5298, 1000)

    train_rows, dev_rows = split_training(raw_train, SEED)
    rows_by_split = {'train': train_rows, 'dev': dev_rows, 'test': raw_test}

    qa_features, qa_refs, coverage = {}, {}, {}
    for split_name, split_rows in rows_by_split.items():
        feats, refs, cov = build_qa_features(split_rows, tokenizer, compact, train=(split_name == 'train'))
        qa_features[split_name], qa_refs[split_name], coverage[split_name] = feats, refs, cov
    sanity_check_features(train_rows, qa_features['train'], qa_refs['train'])

    paired, _, n_distinct_ctx = build_aligned_windows(train_rows, tokenizer, SEED, config.max_position_embeddings)

    manifest = {
        'model': MODEL_ID,
        'device': torch.cuda.get_device_name(0),
        'budget': args.budget,
        'context_windows': list(LENGTHS),
        'dataset': DATASET,
        'dataset_revision': DATA_REV,
        'dataset_sha256': {
            'train': hashlib.sha256(train_csv.read_bytes()).hexdigest(),
            'test': hashlib.sha256(test_csv.read_bytes()).hexdigest(),
        },
        'distinct_train_contexts': n_distinct_ctx,
        'split_coverage': coverage,
        'qa_max_length': MAX_SEQ_LEN,
        'qa_stride': STRIDE,
        'target_flops': FLOPS,
        'lambda': LAMBDA,
        'seed': SEED,
    }
    save(args.output / 'manifest.json', manifest)

    cal_model = AutoModelForQuestionAnswering.from_pretrained(
        MODEL_ID, attn_implementation='eager', dtype=torch.float32, token=False,
    ).cuda()
    arch = architecture(cal_model)

    masks, results = {}, {}
    for length in LENGTHS:
        key = f'context_{length}_calibration_{args.budget}'
        heads, neurons = collect_activations(arch, paired[length][:args.budget], batch_size=4)
        mask_pair, rec = make_recipe(arch.model_config, heads, neurons, args.budget)
        rec['head_cosine_mean_of_medians'] = float(statistics.mean(rec['head_median_cosine_by_layer']))
        rec['ffn_cosine_mean_of_medians'] = float(statistics.mean(rec['ffn_median_cosine_by_layer']))
        rec['context_length'] = length
        rec['calibration_count'] = args.budget
        masks[key] = mask_pair
        results[key] = rec
        del heads, neurons
        gc.collect()
        torch.cuda.empty_cache()

    ref_512 = masks[f'context_512_calibration_{args.budget}']
    ref_256 = masks[f'context_256_calibration_{args.budget}']
    for length in LENGTHS:
        key = f'context_{length}_calibration_{args.budget}'
        cur = masks[key]
        results[key]['jaccard_vs_512'] = {'heads': jaccard(cur[0], ref_512[0]), 'neurons': jaccard(cur[1], ref_512[1])}
        results[key]['jaccard_vs_256'] = {'heads': jaccard(cur[0], ref_256[0]), 'neurons': jaccard(cur[1], ref_256[1])}

    del cal_model, arch
    gc.collect()
    torch.cuda.empty_cache()
    save(args.output / 'results.json', results)

    datasets = {name: Dataset.from_list(qa_features[name]) for name in ('train', 'dev', 'test')}
    ckpt_root = Path(tempfile.mkdtemp(prefix='xlmr-vibidlqa-ft-'))
    try:
        for length in LENGTHS:
            key = f'context_{length}_calibration_{args.budget}'
            set_seed(SEED)
            model = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID, attn_implementation='eager', token=False)
            ft_res = finetune_one(
                model, *masks[key], datasets, rows_by_split, qa_refs, ckpt_root / key, SEED, architecture,
            )
            results[key].update(ft_res)
            save(args.output / 'results.json', results)
            print(
                f'DONE {key}: dev={ft_res["dev_em"]:.2f}/{ft_res["dev_f1"]:.2f} '
                f'test={ft_res["test_em"]:.2f}/{ft_res["test_f1"]:.2f} '
                f'runtime={ft_res["train_runtime_seconds"]:.1f}s',
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(ckpt_root, ignore_errors=True)

    print(f'ALL DONE budget={args.budget} total={time.perf_counter() - t_start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
