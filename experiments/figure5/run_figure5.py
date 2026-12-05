"""Run the Figure 5 MRPC/STS-B reproduction protocol."""
import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from compat import build_overlay
from kcm_scaling import RIDGE_RELATIVE, fit_ffn_scales

MODEL_DEFAULT = "bert-base-uncased"
METHODS = ("bert", "random", "kcm_p", "ours", "worst")
TASKS = ("mrpc", "stsb")
RATIOS = (0.7, 0.6, 0.5, 0.4)
OUTPUT_DEFAULT = "experiments/figure5/results_kcm_scaled"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--model", default=MODEL_DEFAULT)
    p.add_argument("--output_dir", help="Report directory (defaults to a seed-specific path).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = OUTPUT_DEFAULT if args.seed == 3407 else f"{OUTPUT_DEFAULT}_seed_{args.seed}"
    return args


def run(args):
    with tempfile.TemporaryDirectory(prefix="figure5-source-overlay-") as temp_dir:
        overlay = build_overlay(ROOT, Path(temp_dir))
        sys.path.insert(0, str(overlay))
        try:
            _run_with_overlay(args, overlay)
        finally:
            sys.path.remove(str(overlay))


def _run_with_overlay(args, overlay):
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    if not tasks or any(x not in TASKS for x in tasks):
        raise ValueError(f"Figure 5 subset supports only {TASKS}")
    if not methods or any(x not in METHODS for x in methods):
        raise ValueError(f"Methods must be selected from {METHODS}")
    smoke = args.mode == "smoke"
    ratios = (0.6,) if smoke else RATIOS
    train_limit, eval_limit, calibration_n = (64, 64, 64) if smoke else (None, None, 3000)
    epochs = 1 if smoke else 3
    batch_size = 8 if smoke else 32
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running", "mode": args.mode, "tasks": tasks, "methods": methods,
        "ratios": list(ratios), "seed": args.seed, "model": args.model,
        "configuration": {"epochs": epochs, "train_batch_size": batch_size, "eval_batch_size": batch_size,
                          "learning_rate": 2e-5, "max_train_samples": train_limit,
                          "max_eval_samples": eval_limit, "calibration_examples": calibration_n,
                          "sampled_tokens": min(200, calibration_n * 128), "lambda": 5,
                          "threshold_step": 0.001, "delta": 0.001},
        "method_protocol": {
            "ours": "Dual-CP representative selection for heads and FFN neurons",
            "kcm_p": "Dual-CP heads; KCM/R2D2 FFN ranking with matched total neuron count; layerwise FFN output reconstruction before fine-tuning",
            "random": "Uniform random heads and neurons, preserving Ours per-layer counts",
            "worst": "Largest Dual-CP clusters, selecting cluster members before singleton clusters while matching Ours counts",
            "bert": "Unpruned fine-tuned BERT; one run per task, copied to each requested ratio in plot data",
        },
        "runs": [],
    }
    if "kcm_p" in methods:
        report["configuration"]["kcm_ffn_scaling"] = {
            "solver": "float64 ridge least squares toward unit scales",
            "relative_ridge": RIDGE_RELATIVE,
            "reference": "dense FFN output projection of the same unlabeled calibration activations",
        }
    for task in tasks:
        # Separate smoke/full artifacts and model/seed combinations so a prior
        # smoke run can never be mistaken for a full result.
        model_slug = args.model.replace("/", "_")
        task_dir = output / args.mode / model_slug / f"seed_{args.seed}" / task
        task_dir.mkdir(parents=True, exist_ok=True)
        if any(m != "bert" for m in methods):
            mask_result = task_dir / "masks"
            mask_result.mkdir(exist_ok=True)
            for ratio in ratios:
                ours_dir = mask_result / f"ours_{ratio:.1f}"
                if not all((ours_dir / name).exists() for name in ("head_mask.pt", "neuron_mask.pt", "thresholds.pt")):
                    cmd = [sys.executable, str(overlay / "mask.py"), "--model", args.model,
                           "--save_dir", str(ours_dir), "--task", task,
                           "--max_instances", str(calibration_n), "--pruning_ratio", str(ratio),
                           "--sampling_tokens", "200", "--lambda_val", "5", "--seed", str(args.seed),
                           "--threshold_step", "0.001"]
                    subprocess.run(cmd, cwd=ROOT, check=True, env=_subprocess_env(overlay))
                head = torch.load(ours_dir / "head_mask.pt", map_location="cpu")
                neuron = torch.load(ours_dir / "neuron_mask.pt", map_location="cpu")
                thresholds = torch.load(ours_dir / "thresholds.pt", map_location="cpu")
                _write_variants(task, ratio, head, neuron, args.seed, mask_result, args.model,
                                calibration_n, thresholds, methods)
        for method in methods:
            if method == "bert":
                # Train one baseline; replicate its metric at all plotted FLOPs points.
                run_dir = task_dir / "bert"
                metrics = train_one(task, method, None, run_dir, args, train_limit, eval_limit, epochs, batch_size, overlay)
                for ratio in ratios:
                    report["runs"].append(record(task, method, ratio, metrics, run_dir, 1.0))
                    save_reports(output, report)
                continue
            for ratio in ratios:
                variant = _variant_name(method, ratio)
                mask_dir = task_dir / "masks" / variant
                run_dir = task_dir / variant
                metrics = train_one(task, method, mask_dir, run_dir, args, train_limit, eval_limit, epochs, batch_size, overlay)
                actual_flops = _relative_flops(task, args.model, torch.load(mask_dir / "head_mask.pt"),
                                               torch.load(mask_dir / "neuron_mask.pt"))
                report["runs"].append(record(task, method, ratio, metrics, run_dir, actual_flops))
                save_reports(output, report)
        save_reports(output, report)
    report["status"] = "complete"
    save_reports(output, report)


def _write_variants(task, ratio, ours_head, ours_neuron, seed, parent, model_name, calibration_n, thresholds, methods):
    """Build same-budget random, KCM+P-pruning, and worst-cluster masks."""
    import numpy as np
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoModel, default_data_collator
    from src.mask.collect import collect_hidden_states
    from src.mask.cluster import derive_head_tree, derive_neuron_tree
    from src.utils.data import get_dataset
    from src.utils.extract import extract_config, extract_key
    from src.utils.submodule import Architecture
    from scipy.cluster.hierarchy import fcluster

    import random as pyrandom
    torch.manual_seed(seed + int(ratio * 1000))
    # Reuse the selected per-layer keep counts, which exactly match the P-pruning target budget.
    hcounts = ours_head.sum(dim=1).long()
    ncounts = ours_neuron.sum(dim=1).long()
    randomizer = pyrandom.Random(seed + int(ratio * 1000) + (0 if task == "mrpc" else 17))
    random_head, random_neuron = torch.zeros_like(ours_head), torch.zeros_like(ours_neuron)
    for layer in range(ours_head.shape[0]):
        nh, nn = int(hcounts[layer]), int(ncounts[layer])
        random_head[layer, randomizer.sample(range(ours_head.shape[1]), nh)] = 1
        random_neuron[layer, randomizer.sample(range(ours_neuron.shape[1]), nn)] = 1
    variants = {"ours": (ours_head, ours_neuron), "random": (random_head, random_neuron)}
    if not any(method in methods for method in ("kcm_p", "worst")):
        _save_variants(parent, ratio, variants, methods)
        return

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).cuda()
    config = extract_config("bert", model)
    arch = Architecture(model, extract_key("bert"), config)
    dataset = get_dataset(task, tokenizer, subset="train")
    if "label" in dataset.column_names:
        dataset = dataset.remove_columns("label")
    pyrandom.seed(seed)
    indices = pyrandom.sample(range(len(dataset)), min(calibration_n, len(dataset)))
    loader = DataLoader(Subset(dataset, indices), batch_size=32, collate_fn=default_data_collator, shuffle=False)
    attn, ffn = collect_hidden_states(arch, loader)
    sampled = min(200, attn[0].shape[0])
    ffn = [x[:sampled] for x in ffn]
    if "worst" in methods:
        attn_trees = derive_head_tree(config, attn)[1]
        ffn_trees = derive_neuron_tree(config, ffn)[1]
        worst_head, worst_neuron = torch.zeros_like(ours_head), torch.zeros_like(ours_neuron)
    if "kcm_p" in methods:
        kcm_neuron = torch.zeros_like(ours_neuron)
        scores = torch.empty(0)
    for layer in range(config["layer_num"]):
        nh, nn = int(hcounts[layer]), int(ncounts[layer])
        # Worst keeps units from the largest clusters first, rather than one representative per cluster.
        if "worst" in methods:
            for tree, count, target, threshold in ((attn_trees[layer], nh, worst_head, thresholds["head_threshold"]),
                                                   (ffn_trees[layer], nn, worst_neuron, thresholds["neuron_threshold"])):
                labels = fcluster(tree, t=threshold, criterion="distance")
                clusters = sorted(np.unique(labels), key=lambda c: (int(np.sum(labels == c)), -int(c)), reverse=True)
                selected = []
                for cluster in clusters:
                    members = np.where(labels == cluster)[0].tolist()
                    randomizer.shuffle(members)
                    selected.extend(members[:max(0, count - len(selected))])
                    if len(selected) >= count:
                        break
                target[layer, selected[:count]] = 1
        # KCM R2D2: kernelized convex-hull updates (Eq. 7, sigma=1, alpha=.01)
        # combined with normalized mean post-GELU activations (D2).
        if "kcm_p" in methods:
            w2 = arch.get_ffn2(layer).weight.detach().float().t().contiguous()
            kernel = torch.exp(-torch.cdist(w2, w2).pow(2) / 2.0)
            coeff = torch.full_like(kernel, 1.0 / config["d_ffn"])
            for _ in range(100):
                updated = coeff * torch.sqrt(kernel / (kernel @ coeff + 1e-12))
                delta = torch.abs(updated - coeff).sum() / (coeff.sum() + 1e-12)
                coeff = updated
                if delta.item() <= 0.01:
                    break
            r2 = torch.diag(coeff).cpu()
            d2 = ffn[layer].float().abs().mean(dim=0)
            d2 = d2 / (d2.sum() + 1e-12)
            scores = torch.cat((scores, r2 * d2))
    if "kcm_p" in methods:
        chosen = torch.topk(scores, int(ncounts.sum())).indices.tolist()
        for flat in chosen:
            layer, neuron = divmod(flat, config["d_ffn"])
            kcm_neuron[layer, neuron] = 1
        variants["kcm_p"] = (ours_head, kcm_neuron)
    if "worst" in methods:
        variants["worst"] = (worst_head, worst_neuron)
    _save_variants(parent, ratio, variants, methods)
    if "kcm_p" in methods:
        factors = [
            fit_ffn_scales(ffn[layer], arch.get_ffn2(layer).weight, kcm_neuron[layer])
            for layer in range(config["layer_num"])
        ]
        torch.save(factors, parent / _variant_name("kcm_p", ratio) / "ffn_scales.pt")
    del model
    torch.cuda.empty_cache()


def _variant_name(method, ratio):
    label = "kcm_p_scaled" if method == "kcm_p" else method
    return f"{label}_{ratio:.1f}"


def _save_variants(parent, ratio, variants, methods):
    for name, (h, n) in variants.items():
        if name not in methods:
            continue
        dest = parent / _variant_name(name, ratio)
        dest.mkdir(exist_ok=True)
        torch.save(h, dest / "head_mask.pt")
        torch.save(n, dest / "neuron_mask.pt")


def _subprocess_env(overlay):
    env = os.environ.copy()
    paths = [str(overlay), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def train_one(task, method, mask_dir, output_dir, args, train_limit, eval_limit, epochs, batch_size, overlay):
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "run_complete.json"
    if marker.exists():
        return json.loads(marker.read_text())
    cmd = [sys.executable, str(overlay / "finetune.py"), "--model_name_or_path", args.model,
           "--task_name", task, "--output_dir", str(output_dir), "--seed", str(args.seed),
           "--per_device_train_batch_size", str(batch_size), "--per_device_eval_batch_size", str(batch_size),
           "--learning_rate", "2e-5", "--num_train_epochs", str(epochs), "--do_train", "--do_eval",
           "--report_to", "none",
           "--eval_strategy", "epoch", "--save_strategy", "epoch",
           "--max_train_samples", str(train_limit or -1), "--max_eval_samples", str(eval_limit or -1)]
    if mask_dir is None:
        mask_dir = output_dir / "all_kept_mask"
        mask_dir.mkdir(exist_ok=True)
        config = __import__("transformers").AutoConfig.from_pretrained(args.model)
        torch.save(torch.ones(config.num_hidden_layers, config.num_attention_heads), mask_dir / "head_mask.pt")
        torch.save(torch.ones(config.num_hidden_layers, config.intermediate_size), mask_dir / "neuron_mask.pt")
    cmd.extend(["--mask_dir", str(mask_dir)])
    if method == "kcm_p":
        cmd.extend(["--ffn_scales_path", str(mask_dir / "ffn_scales.pt")])
    subprocess.run(cmd, cwd=ROOT, check=True, env=_subprocess_env(overlay))
    state = output_dir / "eval_results.json"
    if state.exists():
        data = json.loads(state.read_text())
        metric_name = "eval_spearmanr" if task == "stsb" else "eval_accuracy"
        metric = data.get(metric_name)
        if not isinstance(metric, (int, float)) or not math.isfinite(metric):
            raise RuntimeError(f"Missing or non-finite {metric_name} in {state}")
        result = {"metric": metric, "metric_name": metric_name}
    else:
        raise RuntimeError(f"Evaluation metrics were not written to {state}")
    # Trainer's best-checkpoint selection and evaluation are complete; retain the
    # metrics/logs, but remove multi-GB checkpoint weights from the Kaggle workspace.
    for checkpoint in output_dir.glob("checkpoint-*"):
        if checkpoint.is_dir():
            shutil.rmtree(checkpoint)
    marker.write_text(json.dumps(result, indent=2) + "\n")
    return result


def _relative_flops(task, model_name, head_mask, neuron_mask):
    from src.utils.data import get_avg_seq_length
    from src.utils.flops import flops_per_head, flops_per_neuron
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name)
    layers = config.num_hidden_layers
    heads = config.num_attention_heads
    head_size = config.hidden_size // heads
    neurons = config.intermediate_size
    seq_len = get_avg_seq_length(task)
    head_cost = flops_per_head(seq_len, config.hidden_size, head_size)
    neuron_cost = flops_per_neuron(seq_len, config.hidden_size)
    total = head_cost * layers * heads + neuron_cost * layers * neurons
    kept = head_cost * float(head_mask.sum()) + neuron_cost * float(neuron_mask.sum())
    return kept / total


def record(task, method, ratio, metrics, path, actual_flops):
    return {"task": task, "method": method, "relative_flops": ratio,
            "metric": metrics.get("metric"), "metric_name": metrics.get("metric_name"),
            "metric_percent": metrics.get("metric") * 100 if metrics.get("metric") is not None else None,
            "relative_flops_actual": actual_flops, "output_dir": str(path)}


def save_reports(output, report):
    (output / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (output / "plot_data.csv").open("w", newline="") as f:
        rows = report["runs"]
        fields = ("task", "method", "relative_flops", "relative_flops_actual", "metric", "metric_percent", "metric_name", "output_dir")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parsed = parse_args()
    random.seed(parsed.seed)
    torch.manual_seed(parsed.seed)
    run(parsed)
