"""Run the PhoBERT-large Dual-CP context and calibration count ablation."""
import argparse
from collections import Counter
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

from datasets import Dataset
from huggingface_hub import hf_hub_download
import numpy as np
import torch
from torch.nn import functional as F
from transformers import (
    AutoConfig, AutoModelForQuestionAnswering, PhobertTokenizer, Trainer, TrainingArguments,
    default_data_collator, set_seed,
)

from data import COUNTS, LENGTHS, calibration_pairs, compact, encode_rows, make_features, read_rows, split_training

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'shared' / 'pruning_source'))
from src.mask.cluster import _distance_tree, calculate_retained_head, calculate_retained_neuron, derive_head_tree
from src.utils.extract import extract_config, extract_key
from src.utils.flops import flops_per_head, flops_per_neuron
from src.utils.submodule import Architecture


MODEL = 'vinai/phobert-large'
MODEL_REV = '70e2cfcd3cce29c970aee4954ea34a32bb30afdc'
DATASET = 'preview/ViBidLQA'
DATA_REV = 'ba83c67f12796959bd50750b56dd362723573668'
SEED = 2024
FLOPS = 0.6
LAMBDA = 5


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def architecture(model):
    return Architecture(model, {**extract_key('bert_classifier'), 'prefix': 'roberta.encoder'},
                        extract_config('bert', model))


@torch.inference_mode()
def collect(arch, examples, *, padded=False):
    model = arch.model.eval()
    layers = arch.model_config['layer_num']
    heads, neurons, hooks = [[] for _ in range(layers)], [[] for _ in range(layers)], []

    def capture(rows):
        def hook(_, args):
            values = args[0]
            rows.append(values[torch.arange(len(targets), device=values.device), targets].cpu())
        return hook

    for layer in range(layers):
        hooks.append(arch.get_attn_o(layer).register_forward_pre_hook(capture(heads[layer])))
        hooks.append(arch.get_ffn2(layer).register_forward_pre_hook(capture(neurons[layer])))
    try:
        for start in range(0, len(examples), 8):
            ids, positions, targets = (
                torch.tensor(column, device=model.device) for column in zip(*examples[start:start + 8], strict=True)
            )
            attention_mask = ids.ne(model.config.pad_token_id) if padded else None
            model.roberta(input_ids=ids, position_ids=positions, attention_mask=attention_mask)
    finally:
        for hook in hooks:
            hook.remove()
    return [torch.cat(rows) for rows in heads], [torch.cat(rows) for rows in neurons]


def median_similarity(distances):
    rows, cols = torch.triu_indices(distances.shape[0], distances.shape[0], offset=1)
    return float(np.median(1 - distances[rows, cols].numpy()))


def make_recipe(config, heads, neurons, count, *, phase=None, report_similarity=True):
    if phase is None:
        def phase(_):
            return nullcontext()

    def distance_tree(distance, name='head_linkage'):
        with phase(name):
            return _distance_tree(distance)

    head_inputs = [x[:count] for x in heads]
    ffn_inputs = [x[:count] for x in neurons]
    with phase('head_similarity_and_linkage'):
        head_distances, head_trees = derive_head_tree(config, head_inputs, distance_tree=distance_tree)
    head_medians = [median_similarity(x) for x in head_distances] if report_similarity else []
    ffn_trees, ffn_medians = [], []
    for activations in ffn_inputs:
        # The normalized matrix product computes the same pairwise absolute cosines.
        with phase('ffn_similarity'):
            columns = F.normalize(activations.float(), dim=0, eps=1e-8)
            distance = 1 - (columns.T @ columns).abs()
        distance, tree = distance_tree(distance, 'ffn_linkage')
        if report_similarity:
            ffn_medians.append(median_similarity(distance))
        ffn_trees.append(tree)

    head_cost = flops_per_head(256, config['d_emb'], config['head_size'])
    ffn_cost = flops_per_neuron(256, config['d_emb'])
    full_head = head_cost * config['layer_num'] * config['head_num']
    full_ffn = ffn_cost * config['layer_num'] * config['d_ffn']
    removed_head = (1 - FLOPS) * (full_head + full_ffn) / (1 + LAMBDA)
    with phase('threshold_and_mask'):
        head_cut, keep_heads = calculate_retained_head(256, config, full_head - removed_head, head_trees, head_inputs)
        ffn_cut, keep_ffn = calculate_retained_neuron(256, config, full_ffn - LAMBDA * removed_head, ffn_trees, ffn_inputs)
    actual = (head_cost * int(keep_heads.sum()) + ffn_cost * int(keep_ffn.sum())) / (full_head + full_ffn)
    return (keep_heads, keep_ffn), {'actual_flops': actual, 'head_threshold': head_cut, 'ffn_threshold': ffn_cut,
                                  'head_median_cosine_by_layer': head_medians,
                                  'ffn_median_cosine_by_layer': ffn_medians}


def normalized_words(text):
    return ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text.lower()).split()


def score(starts, ends, rows, references, groups=None):
    best = [(-float('inf'), '') for _ in rows]
    for start_logits, end_logits, (row_id, first, left, right) in zip(starts, ends, references, strict=True):
        count = right - left
        if not count:
            continue
        start_scores = start_logits[first:first + count]
        end_scores = end_logits[first:first + count]
        joint = start_scores[:, None] + end_scores[None, :]
        joint[np.tril_indices(count, -1)] = -np.inf
        start, end = np.unravel_index(joint.argmax(), joint.shape)
        joint_score = joint[start, end]
        if joint_score > best[row_id][0]:
            row = rows[row_id]
            a, b = row['offsets'][left + start][0], row['offsets'][left + end][1]
            best[row_id] = (joint_score, row['text'][a:b])
    values = []
    for row, (_, prediction) in zip(rows, best, strict=True):
        actual, guess = normalized_words(row['answer']), normalized_words(prediction)
        exact = actual == guess
        common = sum((Counter(actual) & Counter(guess)).values())
        f1 = 2 * common / (len(actual) + len(guess)) if actual or guess else 1.
        values.append((exact, f1))
    result = {'exact_match': 100 * sum(em for em, _ in values) / len(rows),
              'f1': 100 * sum(f1 for _, f1 in values) / len(rows)}
    if groups is not None:
        result['groups'] = {}
        for group in sorted(set(groups)):
            selected = [v for g, v in zip(groups, values, strict=True) if g == group]
            result['groups'][group] = {'examples': len(selected),
                                       'exact_match': 100 * sum(em for em, _ in selected) / len(selected),
                                       'f1': 100 * sum(f1 for _, f1 in selected) / len(selected)}
    return result


def load_qa_data(model=MODEL, model_revision=MODEL_REV):
    paths = {split: Path(hf_hub_download(DATASET, f'ViBiDLQA_{split}.csv', repo_type='dataset', revision=DATA_REV))
             for split in ('train', 'test')}
    tokenizer = PhobertTokenizer.from_pretrained(model, revision=model_revision)
    config = AutoConfig.from_pretrained(model, revision=model_revision)
    vocab = tokenizer.get_vocab().values()
    if (min(vocab) < 0 or max(vocab) >= config.vocab_size or
            (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) != (0, 1, 2)):
        raise ValueError('PhoBERT tokenizer IDs do not fit the model embeddings')
    raw_train, raw_test = (read_rows(paths[key]) for key in ('train', 'test'))
    assert (len(raw_train), len(raw_test)) == (5298, 1000)
    train, dev = split_training(raw_train, SEED)
    encoded = {name: encode_rows(rows, tokenizer) for name, rows in
               (('train', train), ('dev', dev), ('test', raw_test))}
    features = {name: make_features(rows, train=name == 'train') for name, rows in encoded.items()}
    coverage = {name: {'examples': len(rows), 'matched_answers': sum(bool(row['spans']) for row in rows),
                       'covered_answers': features[name][2], 'features': len(features[name][0])}
                for name, rows in encoded.items()}
    overlap = {compact(row['context']) for row in train} & {compact(row['context']) for row in raw_test}
    manifest = {'model': model, 'model_revision': model_revision, 'dataset': DATASET, 'dataset_revision': DATA_REV,
                'dataset_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
                'target_flops': FLOPS, 'flops_reference_tokens': 256, 'lambda': LAMBDA, 'seed': SEED,
                'split_coverage': coverage, 'train_test_shared_contexts': len(overlap),
                'tokenizer': type(tokenizer).__name__, 'tokenizer_max_id': max(vocab),
                'torch': torch.__version__}
    print('Input audit:', json.dumps(coverage), flush=True)
    return encoded, features, train, config, manifest


def load_inputs(output, model=MODEL, model_revision=MODEL_REV):
    encoded, features, _, config, manifest = load_qa_data(model, model_revision)
    paired, anchors = calibration_pairs(encoded['train'], SEED)
    if any(not (0 <= target < len(ids) == len(positions)) or
           min(positions) < 0 or max(positions) >= config.max_position_embeddings
           for windows in paired.values() for ids, positions, target in windows):
        raise ValueError('Calibration positions do not fit the inputs or the PhoBERT position embeddings')
    save(output/'manifest.json', manifest)
    save(output/'calibration_anchors.json', anchors)
    return paired, encoded, features


def fresh(model=MODEL, model_revision=MODEL_REV):
    return AutoModelForQuestionAnswering.from_pretrained(model, revision=model_revision, attn_implementation='eager')


def finetune(model, masks, datasets, rows, features, directory, groups=None):
    if masks is not None:
        architecture(model).prune(*masks)
    args = TrainingArguments(
        output_dir=str(directory), learning_rate=2e-5, num_train_epochs=3,
        per_device_train_batch_size=8, gradient_accumulation_steps=4,
        per_device_eval_batch_size=16, seed=SEED, data_seed=SEED,
        fp16=True, eval_strategy='epoch', save_strategy='epoch',
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model='eval_f1', greater_is_better=True, report_to='none',
    )

    def dev_metrics(prediction):
        return score(*prediction.predictions[:2], rows['dev'], features['dev'][1])

    trainer = Trainer(model=model, args=args, train_dataset=datasets['train'],
                      eval_dataset=datasets['dev'], data_collator=default_data_collator,
                      compute_metrics=dev_metrics)
    trainer.train()
    dev = trainer.evaluate()
    trainer.compute_metrics = None
    prediction = trainer.predict(datasets['test'])
    test = score(*prediction.predictions[:2], rows['test'], features['test'][1], groups=groups)
    return {'dev': dev, 'test': test}


def run(output):
    paired, rows, features = load_inputs(output)
    set_seed(SEED)
    base = architecture(fresh().cuda())
    masks, results = {}, {}
    for length, examples in paired.items():
        print(f'Collecting activations for {length} tokens', flush=True)
        heads, neurons = collect(base, examples)
        for count in COUNTS:
            print(f'Calibrating context={length} tokens={count}', flush=True)
            key = f'context_{length}_calibration_{count}'
            masks[key], results[key] = make_recipe(base.model_config, heads, neurons, count)
            reference = masks[f'context_{LENGTHS[0]}_calibration_{COUNTS[0]}']
            results[key]['jaccard_vs_128_200'] = {
                name: float((a.bool() & b.bool()).sum() / (a.bool() | b.bool()).sum())
                for name, a, b in zip(('heads', 'neurons'), masks[key], reference, strict=True)
            }
            torch.save(dict(zip(('heads', 'neurons'), masks[key], strict=True)), output/f'{key}_masks.pt')
            save(output/'results.json', results)
    del base
    gc.collect()
    torch.cuda.empty_cache()

    datasets = {name: Dataset.from_list(features[name][0]) for name in features}
    for key, (head_mask, ffn_mask) in masks.items():
        print(f'Fine-tuning {key}', flush=True)
        set_seed(SEED)
        model = fresh()
        results[key].update(finetune(model, (head_mask, ffn_mask), datasets, rows, features, output/key))
        save(output/'results.json', results)
        print(f'Finished {key}: {results[key]["test"]}', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/phobert_vibidlqa'))
    parser.add_argument('--audit-only', action='store_true')
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    if options.audit_only:
        load_inputs(options.output)
    else:
        torch.set_num_threads(4)
        run(options.output)
