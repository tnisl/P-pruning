"""Run multi-seed Table 2 diagnostic (Dense, Random, +MC, +CS) on UIT-VSFC with per-class F1."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / 'experiments' / 'shared' / 'phobert_source'))

DEFAULT_MODEL = 'minhtt/phobert-base-v2'
DEFAULT_REV = '108d4528059282d0c1204d04facae424b36a84ba'
DATASET_REPO = 'uitnlp/vietnamese_students_feedback'

TARGET_FLOPS = 0.6
LAMBDA_RATIO = 5
MAX_LENGTH = 128
EPOCHS = 4
BATCH_SIZE = 16
LR = 2e-5
LABEL_NAMES = ('negative', 'neutral', 'positive')


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def load_tokenized_uit_vsfc(model_local_dir: str):
    from datasets import DatasetDict, load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer

    api = HfApi()
    ds_revision = api.dataset_info(DATASET_REPO, revision='refs/convert/parquet', token=False).sha
    files = api.list_repo_files(DATASET_REPO, repo_type='dataset', revision=ds_revision, token=False)
    expected = {'train': 11426, 'validation': 1583, 'test': 3166}
    data_files = {}
    for split in expected:
        shards = sorted(n for n in files if n.startswith(f'default/{split}/') and n.endswith('.parquet'))
        if not shards:
            raise RuntimeError(f'No official UIT-VSFC Parquet shards for {split} at {ds_revision}')
        data_files[split] = [
            hf_hub_download(DATASET_REPO, n, repo_type='dataset', revision=ds_revision, token=False) for n in shards
        ]
    raw = load_dataset('parquet', data_files=data_files)
    for split, count in expected.items():
        if len(raw[split]) != count or set(raw[split]['sentiment']) != {0, 1, 2}:
            raise ValueError(f'Unexpected UIT-VSFC split size or labels for {split}')

    tokenizer = AutoTokenizer.from_pretrained(model_local_dir, local_files_only=True)

    def encode(batch):
        encoded = tokenizer(
            [ViTokenizer.tokenize(x) for x in batch['sentence']],
            padding='max_length',
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoded['labels'] = batch['sentiment']
        return encoded

    tokenized = DatasetDict({
        key: split.map(encode, batched=True, remove_columns=split.column_names, load_from_cache_file=False)
        for key, split in raw.items()
    })
    return tokenized, tokenizer, ds_revision


def summarize(runs: list, manifest: dict) -> dict:
    import numpy as np

    def agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {
            'mean': float(arr.mean()),
            'std': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            'n': int(len(arr)),
        }

    aggregate = {}
    for method in ('dense', 'random', 'mc', 'cs'):
        subset = [r for r in runs if r['method'] == method]
        if not subset:
            continue
        aggregate[method] = {
            'seeds': [r['seed'] for r in subset],
            'actual_flops': agg([r['actual_flops'] for r in subset]),
            'dev_acc': agg([r['dev_acc'] for r in subset]),
            'dev_macro_f1': agg([r['dev_macro_f1'] for r in subset]),
            'test_acc': agg([r['test_acc'] for r in subset]),
            'test_macro_f1': agg([r['test_macro_f1'] for r in subset]),
            'test_f1_negative': agg([r['test_f1_by_class']['negative'] for r in subset]),
            'test_f1_neutral': agg([r['test_f1_by_class']['neutral'] for r in subset]),
            'test_f1_positive': agg([r['test_f1_by_class']['positive'] for r in subset]),
        }
    return {'manifest': manifest, 'runs': runs, 'aggregate': aggregate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--revision', default=DEFAULT_REV)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2024, 2025, 2026])
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        Trainer,
        TrainingArguments,
        default_data_collator,
        set_seed,
    )

    from src.mask.collect import collect_hidden_states
    from src.mask.cluster import (
        _budget_clusters,
        calculate_retained_head,
        calculate_retained_neuron,
        derive_head_tree,
        derive_neuron_tree,
    )
    from src.utils.extract import extract_config, extract_key
    from src.utils.flops import flops_per_head, flops_per_neuron
    from src.utils.submodule import Architecture

    assert torch.cuda.is_available(), 'CUDA GPU is required'
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)

    model_local_dir = snapshot_download(repo_id=args.model, revision=args.revision, token=False)
    data, tokenizer, ds_revision = load_tokenized_uit_vsfc(model_local_dir)
    manifest = {
        'model': args.model,
        'revision': args.revision,
        'dataset': DATASET_REPO,
        'dataset_revision': ds_revision,
        'seeds': args.seeds,
        'target_flops': TARGET_FLOPS,
        'lambda': LAMBDA_RATIO,
    }

    def architecture(model):
        key = dict(extract_key('bert_classifier'), prefix='roberta.encoder')
        config = extract_config('bert', model)
        return Architecture(model, key, config), config

    def trainer_metrics(pred):
        predicted = pred.predictions.argmax(-1)
        return {
            'accuracy': float(100.0 * accuracy_score(pred.label_ids, predicted)),
            'macro_f1': float(100.0 * f1_score(pred.label_ids, predicted, labels=[0, 1, 2], average='macro', zero_division=0)),
        }

    def full_metrics(predictions, labels):
        predicted = predictions.argmax(-1)
        acc = float(100.0 * accuracy_score(labels, predicted))
        macro_f1 = float(100.0 * f1_score(labels, predicted, labels=[0, 1, 2], average='macro', zero_division=0))
        per_class = f1_score(labels, predicted, labels=[0, 1, 2], average=None, zero_division=0)
        return acc, macro_f1, {LABEL_NAMES[i]: float(100.0 * per_class[i]) for i in range(3)}

    shared_by_seed = {}

    def get_calibration(model, seed):
        if seed in shared_by_seed:
            return shared_by_seed[seed]
        _, config = architecture(model)
        set_seed(seed)
        dataset = data['train']
        indices = random.sample(range(len(dataset)), min(3000, len(dataset)))
        calibration = [{k: v for k, v in dataset[i].items() if k in tokenizer.model_input_names} for i in indices]
        model.cuda()
        arch, _ = architecture(model)
        loader = DataLoader(calibration, batch_size=16, shuffle=False, collate_fn=default_data_collator)
        attention, neurons = collect_hidden_states(arch, loader)
        order = random.sample(range(len(attention[0])), 200)
        attention, neurons = [v[order] for v in attention], [v[order] for v in neurons]
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        _, ht = derive_head_tree(config, attention)
        _, nt = derive_neuron_tree(config, neurons)
        shared_by_seed[seed] = (attention, neurons, ht, nt)
        return shared_by_seed[seed]

    def prune_model(model, method: str, seed: int):
        _, config = architecture(model)
        attention, neurons, ht, nt = get_calibration(model, seed)
        hc = flops_per_head(MAX_LENGTH, config['d_emb'], config['head_size'])
        nc = flops_per_neuron(MAX_LENGTH, config['d_emb'])
        ac = hc * config['head_num'] * config['layer_num']
        fc = nc * config['d_ffn'] * config['layer_num']
        removed = (1.0 - TARGET_FLOPS) * (ac + fc) / (1 + LAMBDA_RATIO)
        ta, tf = ac - removed, fc - LAMBDA_RATIO * removed
        if ta < hc * config['layer_num'] or tf < nc * config['layer_num']:
            ta, tf = TARGET_FLOPS * ac, TARGET_FLOPS * fc

        _, hm = calculate_retained_head(MAX_LENGTH, config, ta, ht, attention)
        _, nm = calculate_retained_neuron(MAX_LENGTH, config, tf, nt, neurons)
        layers = config['layer_num']

        if method == 'mc':
            rng = random.Random(seed)
            for mask, trees, cost, target in [(hm, ht, hc, ta), (nm, nt, nc, tf)]:
                _, clusters = _budget_clusters(trees, mask.shape[1], cost, target)
                mask.zero_()
                for layer, labels in enumerate(clusters):
                    groups = {}
                    for index, label in enumerate(labels):
                        groups.setdefault(label, []).append(index)
                    mask[layer, [rng.choice(group) for group in groups.values()]] = 1
        elif method == 'random':
            rng = random.Random(seed)
            for mask in (hm, nm):
                for layer in range(layers):
                    count = int(mask[layer].sum())
                    mask[layer].zero_()
                    mask[layer, rng.sample(range(mask.shape[1]), count)] = 1

        actual_flops = float((hc * hm.sum().item() + nc * nm.sum().item()) / (ac + fc))
        arch, _ = architecture(model)
        arch.prune(hm, nm)
        return model, actual_flops

    jobs = [('dense', args.seeds[0])] + [(m, s) for s in args.seeds for m in ('random', 'mc', 'cs')]
    runs = []
    work_root = Path(tempfile.mkdtemp(prefix='uit-vsfc-table2-'))
    try:
        for method, seed in jobs:
            run_dir = work_root / f'{method}_seed{seed}'
            set_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_local_dir, num_labels=3, attn_implementation='eager', local_files_only=True,
            )
            if method == 'dense':
                actual_flops = 1.0
            else:
                model, actual_flops = prune_model(model, method, seed)

            settings = TrainingArguments(
                output_dir=str(run_dir),
                per_device_train_batch_size=BATCH_SIZE,
                per_device_eval_batch_size=BATCH_SIZE,
                num_train_epochs=EPOCHS,
                learning_rate=LR,
                eval_strategy='epoch',
                save_strategy='epoch',
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model='macro_f1',
                fp16=True,
                report_to=[],
                seed=seed,
                logging_strategy='epoch',
            )
            trainer = Trainer(
                model=model,
                args=settings,
                train_dataset=data['train'],
                eval_dataset=data['validation'],
                data_collator=default_data_collator,
                compute_metrics=trainer_metrics,
            )
            t0 = time.perf_counter()
            trainer.train()
            train_s = float(time.perf_counter() - t0)
            dev_pred = trainer.predict(data['validation'])
            dev_acc, dev_f1, dev_cls = full_metrics(dev_pred.predictions, dev_pred.label_ids)
            test_pred = trainer.predict(data['test'])
            test_acc, test_f1, test_cls = full_metrics(test_pred.predictions, test_pred.label_ids)

            runs.append({
                'method': method,
                'seed': seed,
                'actual_flops': actual_flops,
                'train_runtime_seconds': train_s,
                'dev_acc': dev_acc,
                'dev_macro_f1': dev_f1,
                'dev_f1_by_class': dev_cls,
                'test_acc': test_acc,
                'test_macro_f1': test_f1,
                'test_f1_by_class': test_cls,
            })
            save_json(args.output / 'summary.json', summarize(runs, manifest))
            print(
                f'DONE {method}_seed{seed}: acc={test_acc:.2f} macro_f1={test_f1:.2f} '
                f'neu_f1={test_cls["neutral"]:.2f} ({train_s:.1f}s)',
                flush=True,
            )
            del trainer, model, dev_pred, test_pred
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(run_dir, ignore_errors=True)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == '__main__':
    main()
