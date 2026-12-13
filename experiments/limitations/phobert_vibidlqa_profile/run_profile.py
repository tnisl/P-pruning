"""Measure Dual-CP pruning stages on PhoBERT and ViBidLQA."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import resource
from statistics import median
import sys
from time import perf_counter

import torch
from transformers import set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phobert_vibidlqa'))
from run import SEED, architecture, collect, fresh, load_inputs, make_recipe, save
from run import MODEL as LARGE_MODEL, MODEL_REV as LARGE_REVISION


MODELS = {'base': ('vinai/phobert-base', '01daacda68afe13d83023d16ec647239e344a1e6'),
          'large': (LARGE_MODEL, LARGE_REVISION)}
LENGTH = 256
COUNT = 200
REPEATS = 3
MIB = 1024 ** 2


def run(output, checkpoint):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    set_seed(SEED)
    paired, _, _ = load_inputs(output, *checkpoint)
    examples = paired[LENGTH][:COUNT]
    if len(examples) != COUNT or any(len(ids) != LENGTH for ids, _, _ in examples):
        raise ValueError('Unexpected calibration input shape')
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    anchors_path = output / 'calibration_anchors.json'
    save(anchors_path, json.loads(anchors_path.read_text())[:COUNT])

    profile(architecture(fresh(*checkpoint).cuda()), examples, output, manifest)


def profile(model, examples, output, manifest, *, padded=False):
    collect(model, examples[:8], padded=padded)
    torch.cuda.synchronize()
    config = model.model_config
    manifest.update({'gpu': torch.cuda.get_device_name(0), 'cpu': platform.processor(),
                     'cpu_threads': torch.get_num_threads(), 'dtype': str(model.model.dtype),
                     'calibration_input_tokens': len(examples[0][0]), 'calibration_anchors': len(examples),
                     'repeats': REPEATS, 'warmup_examples': 8,
                     'layers': config['layer_num'], 'ffn_neurons_per_layer': config['d_ffn'],
                     'attention_heads_per_layer': config['head_num']})
    save(output / 'manifest.json', manifest)

    trials = []
    for index in range(REPEATS):
        seconds = defaultdict(float)

        @contextmanager
        def phase(name):
            start = perf_counter()
            try:
                yield
            finally:
                seconds[name] += perf_counter() - start

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with phase('pruning_total'):
            with phase('activation_collection'):
                heads, neurons = collect(model, examples, padded=padded)
                torch.cuda.synchronize()
            masks, details = make_recipe(config, heads, neurons, len(examples), phase=phase, report_similarity=False)
        seconds['head_similarity_and_dimension_mapping'] = seconds.pop('head_similarity_and_linkage') - seconds['head_linkage']
        trial = {'seconds': dict(seconds), 'actual_flops': details['actual_flops'],
                 'peak_vram_allocated_mib': torch.cuda.max_memory_allocated() / MIB,
                 'peak_vram_reserved_mib': torch.cuda.max_memory_reserved() / MIB,
                 'process_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        if index == 0:
            reference = masks
            torch.save(dict(zip(('heads', 'neurons'), masks, strict=True)), output / 'masks.pt')
        elif not all(torch.equal(mask, expected) for mask, expected in zip(masks, reference, strict=True)):
            raise RuntimeError('Pruning masks changed across repeats')
        trials.append(trial)
        save(output / 'results.json', {'trials': trials,
                                        'median_seconds': {name: median(row['seconds'][name] for row in trials)
                                                           for name in seconds}})
        print(f'Trial {index + 1}/{REPEATS}: {json.dumps(trial)}', flush=True)
        del heads, neurons


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS, default='base')
    options = parser.parse_args()
    run(options.output, MODELS[options.model])
