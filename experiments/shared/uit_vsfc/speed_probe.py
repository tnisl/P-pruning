"""Controlled CUDA experiment. Does not fine-tune or alter reported results."""
import copy
import gc
import json
import random
import subprocess
import time

import numpy as np
import torch


def pad_ffn(model, multiple):
    # GELU(0)=0, zero extra input/output weights: original function is preserved.
    for layer in model.roberta.encoder.layer:
        first, second = layer.intermediate.dense, layer.output.dense
        width = first.out_features
        padded = ((width + multiple - 1) // multiple) * multiple
        if padded == width:
            continue
        a = torch.nn.Linear(first.in_features, padded, device=first.weight.device,
                            dtype=first.weight.dtype)
        b = torch.nn.Linear(padded, second.out_features, device=second.weight.device,
                            dtype=second.weight.dtype)
        with torch.no_grad():
            a.weight.zero_(); a.bias.zero_(); b.weight.zero_()
            a.weight[:width].copy_(first.weight); a.bias[:width].copy_(first.bias)
            b.weight[:, :width].copy_(second.weight); b.bias.copy_(second.bias)
        layer.intermediate.dense, layer.output.dense = a, b
    return model


def gpu_status():
    try:
        return subprocess.check_output([
            'nvidia-smi', '--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used',
            '--format=csv,noheader'], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return type(error).__name__


def probe(dense, pruned, batch, output, seed):
    """Alternate variants across blocks; same resident batch, no disk/data loader."""
    output.mkdir(parents=True, exist_ok=True)
    batch = {k: v.cuda() for k, v in batch.items()}
    variants = ['dense', 'pruned', 'attention_only', 'ffn_only', 'pad8', 'pad64']
    records = []
    with torch.no_grad():
        pruned.cuda().eval()
        expected = pruned(**batch).logits.float().cpu()
        pruned.cpu()
    for block in range(4):
        order = variants.copy()
        random.Random(seed + block).shuffle(order)
        for name in order:
            model = copy.deepcopy(dense if name in ('dense', 'attention_only', 'ffn_only') else pruned)
            if name in ('attention_only', 'ffn_only'):
                for target, source in zip(model.roberta.encoder.layer, pruned.roberta.encoder.layer):
                    if name == 'attention_only':
                        target.attention = copy.deepcopy(source.attention)
                    else:
                        target.intermediate = copy.deepcopy(source.intermediate)
                        target.output = copy.deepcopy(source.output)
            if name.startswith('pad'):
                pad_ffn(model, int(name[3:]))
            model.cuda()
            if name.startswith('pad') and block == 0:
                model.eval()
                with torch.no_grad():
                    observed = model(**batch).logits.float().cpu()
                delta = (observed - expected).abs().max().item()
                if not torch.allclose(observed, expected, atol=2e-5, rtol=2e-4):
                    raise RuntimeError(f'Padding changed logits: {name}, max error={delta}')
                print('PROBE EQUIVALENCE', name, delta, flush=True)
            model.train()
            def step():
                model.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite benchmark loss')
                loss.backward()
            for _ in range(10):
                step()
            torch.cuda.synchronize()
            events = []
            telemetry_before = gpu_status()
            started = time.perf_counter()
            for _ in range(30):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); step(); b.record()
                events.append((a, b))
            torch.cuda.synchronize()
            wall = time.perf_counter() - started
            times = [a.elapsed_time(b) for a, b in events]
            record = dict(block=block, variant=name, median_ms=float(np.median(times)),
                          p90_ms=float(np.percentile(times, 90)), wall_per_step_ms=wall/30*1000,
                          gpu_before=telemetry_before, gpu_after=gpu_status())
            records.append(record)
            print('PROBE BLOCK', json.dumps(record), flush=True)
            if block == 0:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                      torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profile:
                    step()
                    torch.cuda.synchronize()
                profile.export_chrome_trace(str(output / f'{name}-trace.json'))
                table = profile.key_averages(group_by_input_shape=True).table(
                    sort_by='self_cuda_time_total', row_limit=30)
                (output / f'{name}-operators.txt').write_text(table, encoding='utf-8')
                print('PROBE OPERATORS', name, '\n' + table, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            (output / 'blocks.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    summaries = {}
    for name in variants:
        values = [r['median_ms'] for r in records if r['variant'] == name]
        summaries[name] = {'block_medians_ms': values, 'median_ms': float(np.median(values))}
    (output / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    print('PROBE SUMMARY', json.dumps(summaries), flush=True)
    print('PROBE SCOPE: forward/backward only, fixed batch, no optimizer or fine-tuning. '
          'Padding and partial-pruning variants are diagnostic controls, not paper results.', flush=True)
