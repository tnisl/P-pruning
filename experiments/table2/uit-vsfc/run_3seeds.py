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
sys.path.insert(0, str(REPO_ROOT / 'experiments' / 'shared' / 'pruning' / 'extended'))

DEFAULT_MODEL = 'minhtt/phobert-base-v2'
DEFAULT_REV = '108d4528059282d0c1204d04facae424b36a84ba'
DATASET_REPO = 'uitnlp/vietnamese_students_feedback'
TARGET_FLOPS, LAMBDA_RATIO, MAX_LENGTH = 0.6, 5, 128
EPOCHS, BATCH_SIZE, LR = 4, 16, 2e-5
LABEL_NAMES = ('negative', 'neutral', 'positive')


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def load_uit_vsfc(model_dir: str):
    from datasets import DatasetDict, load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer

    api = HfApi()
    ds_rev = api.dataset_info(DATASET_REPO, revision='refs/convert/parquet', token=False).sha
    files = api.list_repo_files(DATASET_REPO, repo_type='dataset', revision=ds_rev, token=False)
    data_files = {
        s: [hf_hub_download(DATASET_REPO, f, repo_type='dataset', revision=ds_rev, token=False)
            for f in sorted(files) if f.startswith(f'default/{s}/') and f.endswith('.parquet')]
        for s in ('train', 'validation', 'test')
    }
    raw = load_dataset('parquet', data_files=data_files)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def encode(batch):
        enc = tok([ViTokenizer.tokenize(x) for x in batch['sentence']], padding='max_length', truncation=True, max_length=MAX_LENGTH)
        enc['labels'] = batch['sentiment']
        return enc

    return DatasetDict({k: v.map(encode, batched=True, remove_columns=v.column_names, load_from_cache_file=False) for k, v in raw.items()}), tok, ds_rev


def summarize(runs: list, manifest: dict) -> dict:
    import numpy as np

    def agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {'mean': float(arr.mean()), 'std': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 'n': int(len(arr))}

    aggregate = {}
    for method in ('dense', 'random', 'mc', 'cs'):
        sub = [r for r in runs if r['method'] == method]
        if sub:
            aggregate[method] = {
                'seeds': [r['seed'] for r in sub],
                **{k: agg([r[k] for r in sub]) for k in ('actual_flops', 'dev_acc', 'dev_macro_f1', 'test_acc', 'test_macro_f1')},
                **{f'test_f1_{c}': agg([r['test_f1_by_class'][c] for r in sub]) for c in LABEL_NAMES},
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
    from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, default_data_collator, set_seed

    from src.mask.cluster import _budget_clusters, calculate_retained_head, calculate_retained_neuron, derive_head_tree, derive_neuron_tree
    from src.mask.collect import collect_hidden_states
    from src.utils.extract import extract_config, extract_key
    from src.utils.flops import flops_per_head, flops_per_neuron
    from src.utils.submodule import Architecture

    assert torch.cuda.is_available(), 'CUDA GPU is required'
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)

    model_dir = snapshot_download(repo_id=args.model, revision=args.revision, token=False)
    data, tok, ds_rev = load_uit_vsfc(model_dir)
    manifest = {
        'model': args.model, 'revision': args.revision, 'dataset': DATASET_REPO,
        'dataset_revision': ds_rev, 'seeds': args.seeds, 'target_flops': TARGET_FLOPS, 'lambda': LAMBDA_RATIO,
    }

    def architecture(model):
        return Architecture(model, dict(extract_key('bert_classifier'), prefix='roberta.encoder'), extract_config('bert', model)), extract_config('bert', model)

    def score(preds, labels):
        hat = preds.argmax(-1)
        acc = float(100.0 * accuracy_score(labels, hat))
        mf1 = float(100.0 * f1_score(labels, hat, labels=[0, 1, 2], average='macro', zero_division=0))
        cls = f1_score(labels, hat, labels=[0, 1, 2], average=None, zero_division=0)
        return acc, mf1, {LABEL_NAMES[i]: float(100.0 * cls[i]) for i in range(3)}

    cal_cache = {}

    def prune_model(model, method: str, seed: int):
        _, cfg = architecture(model)
        if seed not in cal_cache:
            set_seed(seed)
            idx = random.sample(range(len(data['train'])), min(3000, len(data['train'])))
            cal = [{k: v for k, v in data['train'][i].items() if k in tok.model_input_names} for i in idx]
            model.cuda()
            attn, neur = collect_hidden_states(architecture(model)[0], DataLoader(cal, batch_size=16, shuffle=False, collate_fn=default_data_collator))
            order = random.sample(range(len(attn[0])), 200)
            attn, neur = [v[order] for v in attn], [v[order] for v in neur]
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            cal_cache[seed] = (attn, neur, derive_head_tree(cfg, attn)[1], derive_neuron_tree(cfg, neur)[1])

        attn, neur, ht, nt = cal_cache[seed]
        hc, nc = flops_per_head(MAX_LENGTH, cfg['d_emb'], cfg['head_size']), flops_per_neuron(MAX_LENGTH, cfg['d_emb'])
        ac, fc = hc * cfg['head_num'] * cfg['layer_num'], nc * cfg['d_ffn'] * cfg['layer_num']
        rem = (1.0 - TARGET_FLOPS) * (ac + fc) / (1 + LAMBDA_RATIO)
        ta, tf = ac - rem, fc - LAMBDA_RATIO * rem
        if ta < hc * cfg['layer_num'] or tf < nc * cfg['layer_num']:
            ta, tf = TARGET_FLOPS * ac, TARGET_FLOPS * fc

        _, hm = calculate_retained_head(MAX_LENGTH, cfg, ta, ht, attn)
        _, nm = calculate_retained_neuron(MAX_LENGTH, cfg, tf, nt, neur)
        rng = random.Random(seed)
        if method == 'mc':
            for mask, trees, cost, target in ((hm, ht, hc, ta), (nm, nt, nc, tf)):
                _, clusters = _budget_clusters(trees, mask.shape[1], cost, target)
                mask.zero_()
                for layer, labels in enumerate(clusters):
                    groups = {}
                    for i, lbl in enumerate(labels):
                        groups.setdefault(lbl, []).append(i)
                    mask[layer, [rng.choice(g) for g in groups.values()]] = 1
        elif method == 'random':
            for mask in (hm, nm):
                for layer in range(cfg['layer_num']):
                    cnt = int(mask[layer].sum())
                    mask[layer].zero_()
                    mask[layer, rng.sample(range(mask.shape[1]), cnt)] = 1

        flops = float((hc * hm.sum().item() + nc * nm.sum().item()) / (ac + fc))
        architecture(model)[0].prune(hm, nm)
        return model, flops

    jobs = [('dense', args.seeds[0])] + [(m, s) for s in args.seeds for m in ('random', 'mc', 'cs')]
    runs, work_root = [], Path(tempfile.mkdtemp(prefix='uit-vsfc-table2-'))
    try:
        for method, seed in jobs:
            run_dir = work_root / f'{method}_seed{seed}'
            set_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=3, attn_implementation='eager', local_files_only=True)
            flops = 1.0 if method == 'dense' else prune_model(model, method, seed)[1]
            trainer = Trainer(
                model=model,
                args=TrainingArguments(
                    output_dir=str(run_dir), per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=BATCH_SIZE,
                    num_train_epochs=EPOCHS, learning_rate=LR, eval_strategy='epoch', save_strategy='epoch',
                    save_total_limit=1, load_best_model_at_end=True, metric_for_best_model='macro_f1',
                    fp16=True, report_to=[], seed=seed, logging_strategy='epoch',
                ),
                train_dataset=data['train'], eval_dataset=data['validation'], data_collator=default_data_collator,
                compute_metrics=lambda p: dict(zip(('accuracy', 'macro_f1'), score(p.predictions, p.label_ids)[:2])),
            )
            t0 = time.perf_counter()
            trainer.train()
            train_s = float(time.perf_counter() - t0)
            dev_p, test_p = trainer.predict(data['validation']), trainer.predict(data['test'])
            d_acc, d_f1, d_cls = score(dev_p.predictions, dev_p.label_ids)
            t_acc, t_f1, t_cls = score(test_p.predictions, test_p.label_ids)
            runs.append({
                'method': method, 'seed': seed, 'actual_flops': flops, 'train_runtime_seconds': train_s,
                'dev_acc': d_acc, 'dev_macro_f1': d_f1, 'dev_f1_by_class': d_cls,
                'test_acc': t_acc, 'test_macro_f1': t_f1, 'test_f1_by_class': t_cls,
            })
            save_json(args.output / 'summary.json', summarize(runs, manifest))
            print(f'DONE {method}_seed{seed}: acc={t_acc:.2f} macro_f1={t_f1:.2f} neu_f1={t_cls["neutral"]:.2f} ({train_s:.1f}s)', flush=True)
            del trainer, model, dev_p, test_p
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(run_dir, ignore_errors=True)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == '__main__':
    main()
