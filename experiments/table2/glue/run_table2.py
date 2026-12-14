"""Run the Table 2 ablations from a pinned P-pruning source checkout."""
import argparse
import ast
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
SOURCE_COMMIT = "2b484bfae45a1cf578f69d4f36d533bb04d3471a"
MODEL = "bert-base-uncased"

TABLE2 = {
    "mrpc": {"metric": "accuracy", "bertbase": 86.27, "random": 77.45, "mc": 81.86, "cs": 86.03},
    "stsb": {"metric": "spearmanr", "bertbase": 88.59, "random": 85.82, "mc": 86.70, "cs": 88.12},
    "sst2": {"metric": "accuracy", "bertbase": 93.12, "random": 90.83, "mc": 91.74, "cs": 92.32},
    "squad": {"metric": "f1", "bertbase": 88.48, "random": 84.79, "mc": 85.37, "cs": 86.70},
    "qnli": {"metric": "accuracy", "bertbase": 91.41, "random": 88.49, "mc": 89.75, "cs": 89.22},
}
PAPER_COLUMNS = {"BERTBASE": "bertbase", "Random": "random", "+MC": "mc", "+CS": "cs"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--tasks", nargs="+", choices=TABLE2, default=["mrpc", "sst2", "qnli"])
    parser.add_argument("--conditions", nargs="+", choices=PAPER_COLUMNS, default=list(PAPER_COLUMNS))
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int, help="Training batch size per device")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.conditions)) != len(args.conditions):
        parser.error("tasks and conditions must be distinct")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.epochs is not None and (not math.isfinite(args.epochs) or args.epochs <= 0):
        parser.error("--epochs must be finite and positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if not 0 <= args.warmup_ratio <= 1:
        parser.error("--warmup-ratio must be between 0 and 1")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    args.output = args.output.expanduser().resolve()
    return args


def resolved_settings(args, full_batch_size):
    return {
        "learning_rate": args.learning_rate,
        "epochs": args.epochs if args.epochs is not None else (1 if args.mode == "smoke" else 3),
        "batch_size": args.batch_size if args.batch_size is not None else (16 if args.mode == "smoke" else full_batch_size),
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
    }


def log(**items):
    print(json.dumps(items, default=str), flush=True)


def run(command, *, cwd=None, env=None):
    log(stage="command", argv=command)
    return subprocess.run(command, cwd=cwd, env=env, check=True)


def patch_once(path, old, new, expected=1):
    text = path.read_text()
    assert text.count(old) == expected, (str(path), text.count(old), old[:100])
    path.write_text(text.replace(old, new))


def prepare_source(repo, compat):
    # Compatibility shims are outside the cloned source.
    compat.mkdir(exist_ok=True)
    (compat / "sitecustomize.py").write_text("""import torchvision.io as _tvio
_tvio.VideoReader = getattr(_tvio, "VideoReader", type("VideoReader", (), {}))
import datasets
import evaluate
_original_load_dataset = datasets.load_dataset
def load_dataset(path, *args, **kwargs):
    if path == "glue":
        path = "nyu-mll/glue"
    elif path == "squad":
        path = "rajpurkar/squad"
    return _original_load_dataset(path, *args, **kwargs)
datasets.load_dataset = load_dataset
datasets.load_metric = evaluate.load
""")
    data_path = repo / "src/utils/data.py"
    data = data_path.read_text()
    assert data.count("num_proc=64") >= 1
    data = data.replace("num_proc=64", "num_proc=4")
    example_id_append = 'tokenized_examples["example_id"].append(examples["id"][sample_index])'
    assert data.count(example_id_append) == 1, "Expected one SQuAD validation example_id append in pinned source"
    data_path.write_text(data)
    finetune_path = repo / "finetune.py"
    patch_once(finetune_path, 'training_args.evaluation_strategy = "epoch"', 'training_args.eval_strategy = "epoch"')
    patch_once(finetune_path, "import logging\n", "import torchvision.io as _tvio\n_tvio.VideoReader = getattr(_tvio, 'VideoReader', type('VideoReader', (), {}))\nimport logging\n")
    cluster_path = repo / "src/mask/cluster.py"
    patch_once(cluster_path, "import scipy.cluster.hierarchy as sch\n", "import scipy.cluster.hierarchy as sch\nfrom scipy.spatial.distance import squareform\nimport os\nimport random\n")
    patch_once(cluster_path, "tree = sch.linkage(dist, method='complete', metric='chebyshev')", "tree = sch.linkage(squareform(dist.numpy(), checks=False), method='complete')", expected=2)
    patch_once(cluster_path, "step = 0.0005", "step = 0.001", expected=2)
    old_head = """if indices_in_cluster.size == 1:
                cluster_center.append(indices_in_cluster[0])
            else:
                mean_mag = torch.zeros(len(indices_in_cluster))
                for i, head_idx in enumerate(range(len(indices_in_cluster))):
                    head = attn_input[layer_idx][:, head_idx*head_size:(head_idx+1)*head_size]
                    mean_mag[i] = torch.mean(torch.mean(torch.abs(head), dim=0), dim=0)
                max_mag_index = torch.argmax(mean_mag)
                cluster_center.append(indices_in_cluster[max_mag_index])"""
    new_head = """if indices_in_cluster.size == 1:
                cluster_center.append(int(indices_in_cluster[0]))
            elif os.environ.get("PPRUNING_SELECTION") == "mc_random":
                cluster_center.append(int(random.choice(indices_in_cluster.tolist())))
            else:
                mean_mag = torch.zeros(len(indices_in_cluster))
                for i, head_idx in enumerate(indices_in_cluster):
                    head = attn_input[layer_idx][:, int(head_idx)*head_size:(int(head_idx)+1)*head_size]
                    mean_mag[i] = torch.mean(torch.abs(head))
                max_mag_index = torch.argmax(mean_mag)
                cluster_center.append(int(indices_in_cluster[max_mag_index]))"""
    patch_once(cluster_path, old_head, new_head)
    old_neuron = """if indices_in_cluster.size == 1:
                cluster_center.append(indices_in_cluster[0])
            else:
                neuron = ffn_input[layer_idx][:, indices_in_cluster]
                mean_mag = torch.mean(torch.abs(neuron), dim=0)
                max_mag_index = torch.argmax(mean_mag)
                cluster_center.append(indices_in_cluster[max_mag_index])"""
    new_neuron = """if indices_in_cluster.size == 1:
                cluster_center.append(int(indices_in_cluster[0]))
            elif os.environ.get("PPRUNING_SELECTION") == "mc_random":
                cluster_center.append(int(random.choice(indices_in_cluster.tolist())))
            else:
                neuron = ffn_input[layer_idx][:, indices_in_cluster]
                mean_mag = torch.mean(torch.abs(neuron), dim=0)
                max_mag_index = torch.argmax(mean_mag)
                cluster_center.append(int(indices_in_cluster[max_mag_index]))"""
    patch_once(cluster_path, old_neuron, new_neuron)
    shutil.copyfile(Path(__file__).with_name("collect_calibration.py"), repo / "src/mask/collect.py")


def randomize_masks(source_dir, target_dir, rng):
    import torch

    head = torch.load(source_dir / "head_mask.pt", map_location="cpu", weights_only=True)
    neuron = torch.load(source_dir / "neuron_mask.pt", map_location="cpu", weights_only=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    def sample_like(template):
        count = int(template.sum().item())
        indices = rng.permutation(template.numel())[:count]
        result = torch.zeros_like(template)
        result.view(-1)[indices] = 1
        return result

    random_head, random_neuron = sample_like(head), sample_like(neuron)
    assert int(random_head.sum()) == int(head.sum())
    assert int(random_neuron.sum()) == int(neuron.sum())
    torch.save(random_head, target_dir / "head_mask.pt")
    torch.save(random_neuron, target_dir / "neuron_mask.pt")


def relative_flops(task, head, neuron):
    seq_lens = {"mrpc":53.24, "stsb":31.47, "sst2":25.16, "squad":170.75, "qnli":50.97}
    head_unit = 4*seq_lens[task]*768*64 + 2*seq_lens[task]*seq_lens[task]*64
    neuron_unit = 2*seq_lens[task]*768
    total = head_unit*(12*12) + neuron_unit*(12*3072)
    return (head_unit*head.sum().item() + neuron_unit*neuron.sum().item()) / total


@contextmanager
def watch_gpu(report):
    stop = threading.Event()
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        yield
        return

    peak = None

    def sample():
        nonlocal peak
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        while not stop.is_set():
            try:
                raw = subprocess.check_output(
                    [nvidia_smi, "--id", device, "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"], text=True, timeout=2
                )
                memory = int(raw.strip())
                peak = memory if peak is None else max(peak, memory)
            except (subprocess.SubprocessError, ValueError):
                break
            stop.wait(1)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        if peak is not None:
            report["peak_gpu_memory_mib"] = peak


class Table2Run:
    def __init__(self, args, workspace):
        self.args = args
        self.repo = workspace / "source"
        self.compat = workspace / "compat"
        self.settings = {
            family: resolved_settings(args, size) for family, size in (("glue", 32), ("squad", 12))
        }
        for settings in self.settings.values():
            settings["per_device_train_batch_size"] = settings["batch_size"]
        self.report = {
            "status": "running",
            "run_mode": args.mode, "source_commit": SOURCE_COMMIT, "model": MODEL,
            "tasks_order": args.tasks, "methods": args.conditions, "seed": args.seed,
            "calibration_examples": 3000, "sampled_tokens": 200,
            "lambda": 5.0, "delta": 0.001, "target_relative_flops": 0.60,
            "finetuning_data": "all rows in the target training split; calibration is separate",
            "hyperparameters": self.settings, "table2_reference": TABLE2,
            "hyperparameter_overrides": {
                "learning_rate": args.learning_rate, "num_train_epochs": args.epochs,
                "per_device_train_batch_size": args.batch_size, "warmup_ratio": args.warmup_ratio,
                "weight_decay": args.weight_decay,
            },
            "results": [], "table_rows": {},
        }

    def write_report(self):
        path = self.args.output / "run_report.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(self.report, indent=2, default=str), encoding="utf-8")
        pending.replace(path)

    def setup(self):
        import datasets
        import evaluate
        import scipy
        import torch
        import transformers
        from huggingface_hub import HfApi

        run(["git", "clone", "--quiet", "--no-checkout", str(ROOT), str(self.repo)])
        run(["git", "checkout", "--quiet", "--detach", SOURCE_COMMIT], cwd=self.repo)
        prepare_source(self.repo, self.compat)
        self.report["repo_patches"] = {
            "data": "map num_proc 64->4; module dataset and metric API compatibility",
            "cluster": "condensed distances; delta 0.001; random or magnitude-based centroids",
            "finetune": "Transformers eval_strategy and torchvision VideoReader compatibility",
            "collector": "bounded uniform activation capture",
        }
        self.report["versions"] = {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "datasets": datasets.__version__,
            "evaluate": evaluate.__version__, "scipy": scipy.__version__,
        }
        api = HfApi()
        self.report["model_revision"] = api.model_info(MODEL).sha
        self.report["dataset_revisions"] = {}
        for dataset_id in ("nyu-mll/glue", "rajpurkar/squad"):
            try:
                self.report["dataset_revisions"][dataset_id] = api.dataset_info(dataset_id).sha
            except Exception as exc:
                self.report["dataset_revisions"][dataset_id] = "unavailable: " + str(exc)
        self.report["gpu"] = torch.cuda.get_device_name(0)
        self.report["gpu_cuda_version"] = torch.version.cuda
        self.write_report()

    def create_mask(self, task, method, task_dir):
        save_dir = task_dir / "masks" / method
        save_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-c",
            "import random, runpy, sys; random.seed(int(sys.argv.pop(1))); sys.argv[0]='mask.py'; runpy.run_path('mask.py', run_name='__main__')", str(self.args.seed),
            "--model", MODEL, "--task", task, "--save_dir", str(save_dir),
            "--max_instances", "3000", "--pruning_ratio", "0.6", "--sampling_tokens", "200", "--lambda_val", "5",
        ]
        env = dict(os.environ, PYTHONPATH=str(self.compat) + os.pathsep + os.environ.get("PYTHONPATH", ""), PPRUNING_SELECTION=method)
        run(cmd, cwd=self.repo, env=env)
        mask_log = (save_dir / "mask.log").read_text()
        warning = "The symmetric non-negative hollow observation matrix looks suspiciously like an uncondensed distance matrix"
        assert warning not in mask_log, f"SciPy condensed-distance fix failed for {task}/{method}"
        return save_dir

    def train_condition(self, task, condition, mask_dir, task_dir):
        settings = self.settings["squad" if task == "squad" else "glue"]
        epochs = settings["epochs"]
        batch_size = settings["per_device_train_batch_size"]
        out = task_dir / "conditions" / condition
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "finetune.py", "--model_name_or_path", MODEL,
            "--task_name", task, "--mask_dir", str(mask_dir), "--output_dir", str(out),
            "--seed", str(self.args.seed), "--per_device_train_batch_size", str(batch_size),
            "--learning_rate", str(settings["learning_rate"]), "--num_train_epochs", str(epochs),
            "--warmup_ratio", str(settings["warmup_ratio"]), "--weight_decay", str(settings["weight_decay"]),
            "--eval_strategy", "epoch", "--report_to", "none",
        ]
        env = dict(os.environ, PYTHONPATH=str(self.compat) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        t0 = time.monotonic()
        try:
            run(cmd, cwd=self.repo, env=env)
        except subprocess.CalledProcessError as exc:
            result = {"task": task, "condition": condition, "status": "error", "returncode": exc.returncode, "elapsed_seconds": time.monotonic()-t0}
            self.report["results"].append(result)
            self.write_report()
            raise
        elapsed = time.monotonic() - t0
        log_path = out / "finetune.log"
        lines = [line for line in log_path.read_text().splitlines() if "Evaluation metrics: " in line]
        assert lines, f"No evaluation metrics found: {log_path}"
        metrics = ast.literal_eval(lines[-1].split("Evaluation metrics: ", 1)[1])
        if task == "stsb":
            score = metrics["eval_spearmanr"]
            extra = {"spearmanr": score, "pearsonr": metrics.get("eval_pearsonr")}
        elif task == "squad":
            score = metrics["eval_f1"]
            extra = {"f1": metrics["eval_f1"], "exact_match": metrics["eval_exact_match"]}
        else:
            score = metrics["eval_accuracy"]
            extra = {"accuracy": score}
            if task == "mrpc":
                extra["f1"] = metrics.get("eval_f1")
        raw_score = score
        score = 100.0 * raw_score
        extra = {key: (value * 100.0 if isinstance(value, (int, float)) else value) for key, value in extra.items()}
        result = {
            "task": task, "condition": condition, "status": "complete",
            "score_name": TABLE2[task]["metric"], "score": score, "raw_score": raw_score,
            "metrics_percent": extra, "eval_metrics_raw": metrics, "epochs": epochs,
            "learning_rate": settings["learning_rate"], "batch_size": batch_size,
            "per_device_train_batch_size": batch_size, "warmup_ratio": settings["warmup_ratio"],
            "weight_decay": settings["weight_decay"], "seed": self.args.seed, "elapsed_seconds": elapsed,
        }
        self.report["results"].append(result)
        self.write_report()
        log(stage="condition_complete", **result)
        return result

    def run_task(self, task):
        import numpy as np
        import torch

        task_dir = self.args.output / task
        task_dir.mkdir(parents=True, exist_ok=True)
        masks = {}
        if "BERTBASE" in self.args.conditions:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(MODEL)
            dense_dir = task_dir / "masks" / "bertbase"
            dense_dir.mkdir(parents=True, exist_ok=True)
            torch.save(torch.ones(config.num_hidden_layers, config.num_attention_heads), dense_dir / "head_mask.pt")
            torch.save(torch.ones(config.num_hidden_layers, config.intermediate_size), dense_dir / "neuron_mask.pt")
            masks["BERTBASE"] = dense_dir
        if "+CS" in self.args.conditions or "Random" in self.args.conditions:
            masks["+CS"] = self.create_mask(task, "cs", task_dir)
        if "Random" in self.args.conditions:
            masks["Random"] = task_dir / "masks" / "random"
            task_seed = self.args.seed + list(TABLE2).index(task)
            randomize_masks(masks["+CS"], masks["Random"], np.random.default_rng(task_seed))
        if "+MC" in self.args.conditions:
            masks["+MC"] = self.create_mask(task, "mc_random", task_dir)
        results = [self.train_condition(task, condition, masks[condition], task_dir) for condition in self.args.conditions]
        by_condition = {r["condition"]: r for r in results}
        random_score = by_condition.get("Random", {}).get("score")
        for r in results:
            r["paper_reference"] = TABLE2[task][PAPER_COLUMNS[r["condition"]]]
            mask_dir = masks[r["condition"]]
            head = torch.load(mask_dir / "head_mask.pt", map_location="cpu", weights_only=True)
            neuron = torch.load(mask_dir / "neuron_mask.pt", map_location="cpu", weights_only=True)
            r["relative_flops"] = relative_flops(task, head, neuron)
            if r["condition"] in ("+MC", "+CS") and random_score is not None:
                r["delta_vs_random"] = r["score"] - random_score
        self.report["table_rows"][task] = results
        self.write_report()
        log(stage="task_complete", task=task, rows=results)


def main():
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Table 2 requires PyTorch with an available CUDA GPU.")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise SystemExit(f"Choose a new or empty --output directory: {args.output}")
    try:
        with (args.output / "run_report.json").open("x", encoding="utf-8") as stream:
            json.dump({"status": "starting", "source_commit": SOURCE_COMMIT}, stream)
    except FileExistsError:
        raise SystemExit(f"Output directory is already in use: {args.output}") from None
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="p-pruning-table2-") as temp:
        experiment = Table2Run(args, Path(temp))
        try:
            with watch_gpu(experiment.report):
                experiment.setup()
                for task in args.tasks:
                    experiment.run_task(task)
        except Exception:
            experiment.report["status"] = "failed"
            experiment.write_report()
            raise
        summary = {
            "run_mode": args.mode, "tasks": args.tasks, "methods": args.conditions,
            "results": experiment.report["table_rows"],
            "total_elapsed_seconds": time.monotonic() - started,
            "peak_gpu_memory_mib": experiment.report.get("peak_gpu_memory_mib"),
        }
        experiment.report["status"] = "complete"
        experiment.report["summary"] = summary
        experiment.report["elapsed_seconds"] = summary["total_elapsed_seconds"]
        experiment.write_report()
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        log(stage="complete", summary=summary)


if __name__ == "__main__":
    main()
