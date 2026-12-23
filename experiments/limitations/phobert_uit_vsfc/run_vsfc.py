"""Run the PhoBERT limitation experiments on UIT-VSFC sentiment classification."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score
import torch
from transformers import (
    AutoModelForSequenceClassification, Trainer, TrainingArguments, default_data_collator, set_seed,
)

LIMITATIONS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LIMITATIONS / name) for name in ('phobert_vibidlqa', 'phobert_vibidlqa_profile')]
from data import COUNTS
from data_vsfc import (
    DATASET, GROUPS, LABELS, REVISION, STRATEGIES, TOPICS, calibration, length_bounds, length_group, load_inputs, sampling,
)
from run import FLOPS, LAMBDA, SEED, architecture, collect, make_recipe, save
from run_profile import MODELS, profile


VSFC_MODELS = {
    **MODELS,
    'base-v2': ('minhtt/phobert-base-v2', '108d4528059282d0c1204d04facae424b36a84ba'),
}

WEIGHTS = {
    'base': ('QuangDuy/phobert_up', '8144f02e6bc7335c804a26da5e42ce01405e67f5',
             'a0b0f0912c710147fbaac015b0a4011216a0061a56c03b840b639e40d3bb49cc'),
    'base-v2': ('minhtt/phobert-base-v2', '108d4528059282d0c1204d04facae424b36a84ba', None),
    'large': ('Henryy2510/phobert-large', '2231a676c35733e90a1c5dc29d08475c2a66c63b',
              '4be3329449abd3a6865d7936625f1474187b15b59a67c2fecb5a639226a94d6f'),
}
TOKENIZER = WEIGHTS['large'][:2]  # The pinned VinAI base and large releases share vocab.txt and bpe.codes.


def verified_checkpoint(size):
    source, revision, expected = WEIGHTS[size]
    config = hf_hub_download(source, 'config.json', revision=revision, token=False)
    weights = hf_hub_download(source, 'pytorch_model.bin', revision=revision, token=False)
    if expected is not None:
        with open(weights, 'rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected released PhoBERT weights for {size}')
    return Path(config).parent


def fresh(checkpoint):
    return AutoModelForSequenceClassification.from_pretrained(
        checkpoint, use_safetensors=False, attn_implementation='eager', num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )


def metrics(logits, labels):
    predictions = logits.argmax(axis=-1)
    return {'accuracy': 100 * accuracy_score(labels, predictions),
            'macro_f1': 100 * f1_score(labels, predictions, labels=list(range(len(LABELS))),
                                      average='macro', zero_division=0)}


def train(checkpoint, mask, data, test_groups, group_names, output, *, report_sentiment):
    set_seed(SEED)
    model = fresh(checkpoint)
    if mask is not None:
        architecture(model).prune(*mask)
    args = TrainingArguments(
        output_dir=str(output), learning_rate=2e-5, num_train_epochs=3,
        per_device_train_batch_size=8, gradient_accumulation_steps=4, per_device_eval_batch_size=16,
        seed=SEED, data_seed=SEED, fp16=True, eval_strategy='epoch', save_strategy='epoch',
        save_total_limit=1, save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model='eval_macro_f1', greater_is_better=True, report_to='none',
    )
    trainer = Trainer(model=model, args=args, train_dataset=data['train'], eval_dataset=data['validation'],
                      data_collator=default_data_collator,
                      compute_metrics=lambda p: metrics(p.predictions, p.label_ids))
    train_runtime = trainer.train().metrics['train_runtime']
    dev = trainer.evaluate()
    test = trainer.predict(data['test'])
    scores = metrics(test.predictions, test.label_ids)
    if report_sentiment:
        class_f1 = f1_score(test.label_ids, test.predictions.argmax(axis=-1),
                            labels=list(range(len(LABELS))), average=None, zero_division=0)
        scores['f1_by_sentiment'] = {name: 100 * score for name, score in zip(LABELS, class_f1, strict=True)}
    if test_groups is not None:
        for group in group_names:
            keep = test_groups == group
            if keep.any():
                scores[group] = {'examples': int(keep.sum()), **metrics(test.predictions[keep], test.label_ids[keep])}
    return {'dev': dev, 'test': scores, 'train_runtime_seconds': train_runtime}


def worker(size, output, phase, audit_only, strategy_filter, sampling_group, calibration_seed, neutral_32,
           calibration_count):
    output.mkdir(parents=True, exist_ok=True)
    model_name, model_revision = VSFC_MODELS[size]
    raw = load_inputs(*TOKENIZER)
    pool, paired, anchors = calibration(raw['train'], SEED)
    bounds = length_bounds(pool)
    strategies = (strategy_filter,) if strategy_filter else STRATEGIES
    group_names, counts, row_groups = GROUPS, COUNTS, None
    if sampling_group == 'topic':
        group_names, counts, row_groups = TOPICS, (200,), raw['train']['topic']
        strategies = ('balanced', 'light')
    elif sampling_group == 'sentiment':
        group_names, counts, row_groups = LABELS, (200,), raw['train']['sentiment']
        strategies = (strategy_filter or 'light',)
    if calibration_count is not None:
        counts = (calibration_count,)
    group_pool = Counter(group_names[row_groups[i]] for i, _ in pool) if row_groups is not None else None
    variants = {strategy: sampling(pool, strategy, calibration_seed, bounds, names=group_names,
                                   row_groups=row_groups, counts=counts, neutral_32=neutral_32)
                for strategy in strategies}
    manifest = {'model': model_name, 'model_revision': model_revision, 'dataset': DATASET,
                'dataset_revision': REVISION, 'task': 'sentiment', 'label_names': LABELS, 'seed': SEED,
                'weights_source': WEIGHTS[size][0], 'weights_revision': WEIGHTS[size][1],
                'weights_sha256': WEIGHTS[size][2], 'tokenizer_source': TOKENIZER[0],
                'tokenizer_revision': TOKENIZER[1],
                'target_flops': FLOPS, 'flops_reference_tokens': 256, 'lambda': LAMBDA,
                'length_bounds_bpe_tokens': bounds, 'length_pool': Counter(length_group(len(p), bounds)
                                                                          for _, p in pool),
                'split_label_counts': {s: Counter(d['sentiment']) for s, d in raw.items()},
                'longer_than_128': {n: sum(a['sentence_tokens'] > 126 for a in anchors[:n]) for n in COUNTS},
                'max_train_sentence_tokens': max(len(p) for _, p in pool),
                'sampling_group': sampling_group,
                'topic_pool': group_pool if sampling_group == 'topic' else None,
                'sampling_quotas': {k: v[2] for k, v in variants.items()},
                'finetune': {'epochs': 3, 'learning_rate': 2e-5, 'effective_batch': 32, 'input_tokens': 256}}
    if sampling_group == 'sentiment' or calibration_count is not None:
        manifest['calibration_seed'] = calibration_seed
        manifest['finetune_seed'] = SEED
    if sampling_group == 'sentiment':
        manifest['sentiment_pool'] = group_pool
        if neutral_32 and calibration_count is None:
            manifest['neutral_replacements'] = {'negative_to_neutral': 4, 'positive_to_neutral': 5}
    if calibration_count is not None:
        labels = raw['train']['sentiment']
        manifest['sentiment_quotas'] = {
            strategy: Counter(LABELS[labels[a['train_row']]] for a in sample_anchors)
            for strategy, (_, sample_anchors, _) in variants.items()
        }
    save(output / 'input_manifest.json', manifest)
    save(output / 'calibration_anchors.json', {'paired': anchors, **{k: v[1] for k, v in variants.items()}})
    print(json.dumps(manifest), flush=True)
    if audit_only:
        return

    torch.set_num_threads(4)
    set_seed(SEED)
    checkpoint = verified_checkpoint(size)
    model = architecture(fresh(checkpoint).cuda())
    if phase == 'profile':
        profile_dir = output / 'limit1'
        profile_dir.mkdir(exist_ok=True)
        profile(model, paired[256][:200], profile_dir, manifest.copy(), padded=True)
        return
    masks, results = {}, {}
    if size == 'large':
        for length, examples in paired.items():
            activations = collect(model, examples, padded=True)
            for count in COUNTS:
                key = f'context_{length}_calibration_{count}'
                masks[key], results[key] = make_recipe(model.model_config, *activations, count)
            del activations
    else:
        for strategy, (examples, _, _) in variants.items():
            activations = collect(model, examples, padded=True)
            for count in counts:
                key = f'{strategy}_{count}'
                masks[key], results[key] = make_recipe(model.model_config, *activations, count)
            del activations
        if strategy_filter is None and sampling_group == 'length' and calibration_count is None:
            masks['dense'], results['dense'] = None, {'actual_flops': 1.0}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def features(row):
        tokens = row['pieces'][:254]
        padding = 254 - len(tokens)
        return {'input_ids': [0, *tokens, 2, *([1] * padding)],
                'attention_mask': [1] * (len(tokens) + 2) + [0] * padding,
                'labels': row['sentiment']}

    groups = None
    if sampling_group == 'topic':
        groups = np.array([TOPICS[label] for label in raw['test']['topic']])
    elif sampling_group == 'length':
        groups = np.array([length_group(len(tokens), bounds) for tokens in raw['test']['pieces']])
    data = raw.map(features, remove_columns=raw['train'].column_names)
    save(output / 'results.json', results)
    for key, mask in masks.items():
        print(f'{size}: fine-tuning {key}', flush=True)
        results[key].update(train(checkpoint, mask, data, groups, group_names, output / 'checkpoints' / key,
                                  report_sentiment=sampling_group == 'sentiment' or calibration_count is not None))
        save(output / 'results.json', results)
        # The notebook archives metrics and calibration masks, not fine-tuned checkpoints.
        shutil.rmtree(output / 'checkpoints' / key)
        gc.collect()
        torch.cuda.empty_cache()


def launch(output):
    devices = torch.cuda.device_count()
    if devices == 0:
        raise RuntimeError('At least one CUDA GPU is required')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')

    def start(size, phase, index):
        device = visible.split(',')[index % devices] if visible else str(index % devices)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = device
        cmd = [sys.executable, '-u', __file__, '--model', size, '--phase', phase, '--output', str(output)]
        return subprocess.Popen(cmd, env=env)

    for size in ('base', 'large'):
        if start(size, 'profile', 0).wait():
            raise RuntimeError(f'Profiling failed for {size}')
    base = start('base', 'train', 0)
    if devices == 1:
        base.wait()
    large = start('large', 'train', 1)
    codes = {'base': base.wait(), 'large': large.wait()}
    if any(codes.values()):
        raise RuntimeError(f'Experiment exit codes: {codes}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=VSFC_MODELS)
    parser.add_argument('--phase', choices=('profile', 'train'), default='train')
    parser.add_argument('--strategy', choices=STRATEGIES, help='Run one Limit 3 strategy for PhoBERT-base / base-v2')
    grouping = parser.add_mutually_exclusive_group()
    grouping.add_argument('--topic-sampling', dest='sampling_group', action='store_const', const='topic',
                          help='Run balanced and light topic sampling (default budget: 200)')
    grouping.add_argument('--sentiment-sampling', dest='sampling_group', action='store_const', const='sentiment',
                          help='Run sentiment sampling (default budget: 200, default strategy: light)')
    parser.set_defaults(sampling_group='length')
    parser.add_argument('--calibration-seed', type=int, help='Sampling seed for --sentiment-sampling')
    parser.add_argument('--calibration-count', type=int, choices=(100,),
                        help='Run only the 100-token calibration budget on PhoBERT-base / base-v2')
    parser.add_argument('--neutral-32', action='store_true',
                        help='Use 32 of 200 (or 16 of 100) neutral sentences at seed 2024')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    is_base = args.model in ('base', 'base-v2')
    if args.strategy and (not is_base or args.phase != 'train'):
        parser.error('--strategy requires --model base|base-v2 and the train phase')
    if args.calibration_count is not None and (not is_base or args.phase != 'train'):
        parser.error('--calibration-count requires --model base|base-v2 and the train phase')
    if args.sampling_group != 'length' and (not is_base or args.phase != 'train'):
        parser.error(f'--{args.sampling_group}-sampling requires --model base|base-v2 and the train phase')
    if args.sampling_group == 'topic' and args.strategy:
        parser.error('--topic-sampling runs both strategies and cannot be combined with --strategy')
    if args.calibration_seed is not None and args.sampling_group != 'sentiment':
        parser.error('--calibration-seed requires --sentiment-sampling')
    calibration_seed = SEED if args.calibration_seed is None else args.calibration_seed
    if args.neutral_32 and (args.sampling_group != 'sentiment'
                            or args.strategy not in (None, 'light') or calibration_seed != SEED):
        parser.error('--neutral-32 requires light sentiment sampling with calibration seed 2024')
    if args.model:
        worker(args.model, args.output / args.model, args.phase, args.audit_only, args.strategy,
               args.sampling_group, calibration_seed, args.neutral_32, args.calibration_count)
    elif args.audit_only:
        parser.error('--audit-only requires --model')
    else:
        launch(args.output)
