"""Run one PhoBERT-base/ViBidLQA calibration strategy at budgets 200 and 400."""
import argparse
import gc
import os
from pathlib import Path
import resource
from time import perf_counter

from datasets import Dataset
import torch
from transformers import set_seed

from sampling import COUNTS, STRATEGIES, group, sample
from run import SEED, architecture, collect, finetune, fresh, load_qa_data, make_recipe, save

MODEL = 'vinai/phobert-base'
MODEL_REV = '01daacda68afe13d83023d16ec647239e344a1e6'


def run(output, strategy, audit_only):
    output.mkdir(parents=True, exist_ok=True)
    rows, features, raw_train, config, manifest = load_qa_data(MODEL, MODEL_REV)
    if strategy == 'dense':
        save(output/'manifest.json', {**manifest, 'strategy': strategy, 'target_flops': 1.0})
        if not audit_only:
            run_dense(output, rows, features)
        return
    selected, counts = sample(raw_train, rows['train'], strategy, SEED)
    for ids, positions, target, _ in selected:
        if not (0 <= target < len(ids) == len(positions) <= 256 and
                0 <= min(ids) <= max(ids) < config.vocab_size and max(positions) < config.max_position_embeddings):
            raise ValueError('Calibration input exceeds the PhoBERT embedding limits')
    save(output/'manifest.json', {**manifest, 'strategy': strategy, 'sampling': counts})
    save(output/'calibration_anchors.json', [row[3] for row in selected])
    print(f'{strategy} sampling: {counts}', flush=True)
    if audit_only:
        return

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one GPU visible to this process. Set CUDA_VISIBLE_DEVICES.')
    torch.set_num_threads(2)
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    print(f'{strategy}: PID={os.getpid()} CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")} '
          f'GPU={torch.cuda.get_device_name(0)}', flush=True)
    vram_peaks = []
    try:
        base = architecture(fresh(MODEL, MODEL_REV).cuda())
        # Group by actual length so calibration forwards require no pad masking.
        activations = {'heads': [], 'neurons': []}
        order = []
        for length in sorted({len(row[0]) for row in selected}):
            indices = [i for i, row in enumerate(selected) if len(row[0]) == length]
            heads, neurons = collect(base, [selected[i][:3] for i in indices])
            activations['heads'].append(heads)
            activations['neurons'].append(neurons)
            order.extend(indices)
        inverse = torch.tensor(order).argsort()
        heads, neurons = ([torch.cat(parts)[inverse] for parts in zip(*batches, strict=True)]
                           for batches in activations.values())
        model_config = base.model_config
        del base, activations
        vram_peaks.append(torch.cuda.max_memory_reserved())
        torch.cuda.empty_cache()

        datasets = {name: Dataset.from_list(entry[0]) for name, entry in features.items()}
        groups = [group(row) for row in rows['test']]
        results = {}
        for count in COUNTS:
            print(f'{strategy}: clustering and fine-tuning {count} calibration tokens', flush=True)
            torch.cuda.reset_peak_memory_stats()
            masks, metrics = make_recipe(model_config, heads, neurons, count)
            torch.save(dict(zip(('heads', 'neurons'), masks, strict=True)), output/f'masks_{count}.pt')
            results[count] = metrics
            save(output/'results.json', results)
            set_seed(SEED)
            model = fresh(MODEL, MODEL_REV)
            metrics.update(finetune(model, masks, datasets, rows, features, output/str(count), groups=groups))
            metrics['peak_vram_reserved_mib'] = torch.cuda.max_memory_reserved() / (1024**2)
            metrics['peak_vram_allocated_mib'] = torch.cuda.max_memory_allocated() / (1024**2)
            vram_peaks.append(torch.cuda.max_memory_reserved())
            save(output/'results.json', results)
            print(f'{strategy} {count} test: {metrics["test"]}', flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        save(output/'runtime.json', {'elapsed_seconds': perf_counter() - start,
                                    'peak_vram_reserved_mib': max(*vram_peaks, torch.cuda.max_memory_reserved(), 0) / (1024**2),
                                    'peak_process_ram_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


def run_dense(output, rows, features):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one GPU visible to this process. Set CUDA_VISIBLE_DEVICES.')
    torch.set_num_threads(2)
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    datasets = {name: Dataset.from_list(entry[0]) for name, entry in features.items()}
    groups = [group(row) for row in rows['test']]
    print(f'Fine-tuning dense PhoBERT-base on {torch.cuda.get_device_name(0)}', flush=True)
    metrics = finetune(fresh(MODEL, MODEL_REV), None, datasets, rows, features, output/'dense', groups=groups)
    metrics.update(actual_flops=1.0,
                   peak_vram_reserved_mib=torch.cuda.max_memory_reserved() / (1024**2),
                   peak_vram_allocated_mib=torch.cuda.max_memory_allocated() / (1024**2))
    save(output/'results.json', {'dense': metrics})
    save(output/'runtime.json', {'elapsed_seconds': perf_counter() - start,
                                'peak_vram_reserved_mib': metrics['peak_vram_reserved_mib'],
                                'peak_process_ram_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    print(f'dense test: {metrics["test"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', required=True, choices=(*STRATEGIES, 'dense'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    run(args.output, args.strategy, args.audit_only)
