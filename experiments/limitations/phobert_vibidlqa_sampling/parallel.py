"""Launch random and light calibration in separate processes on two GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch


def main(output):
    if torch.cuda.device_count() != 2:
        raise RuntimeError('This job requires exactly two visible GPUs. Select GPU T4 x2 on Kaggle.')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    if len(devices) != 2:
        raise RuntimeError(f'Expected two GPU identifiers, got {devices}')
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name('run_sampling.py')
    start = perf_counter()
    processes = []
    try:
        for strategy, device in zip(('random', 'light'), devices, strict=True):
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': device,
                   'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
            command = [sys.executable, '-u', str(script), '--strategy', strategy, '--output', str(output/strategy)]
            processes.append((strategy, subprocess.Popen(command, env=env)))
        codes = {strategy: process.wait() for strategy, process in processes}
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    print(f'Elapsed: {perf_counter() - start:.1f}s, exit codes: {codes}', flush=True)
    if any(codes.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/phobert_vibidlqa_sampling'))
    main(parser.parse_args().output)
