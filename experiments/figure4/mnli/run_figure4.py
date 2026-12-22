"""Benchmark MNLI wall time for Figure 4 (prune + fine-tune)."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
FIGURE4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FIGURE4_DIR))
from experiments.figure5.compat import build_overlay

MODEL_DEFAULT = "bert-base-uncased"
OURS_RATIOS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
ALL_CONFIGS = ("bert",) + tuple(f"ours_{r:.1f}" for r in OURS_RATIOS) + ("kcm", "mask_tuning")
SMOKE_CONFIGS = ("bert", "ours_0.6", "kcm", "mask_tuning")
POST_CONFIGS = {
    "kcm": {"method": "kcm", "target": 0.6},
    "mask_tuning": {"method": "mask_tuning", "target": 0.6},
    "kcm_0.2": {"method": "kcm", "target": 0.2},
    "mask_tuning_0.2": {"method": "mask_tuning", "target": 0.2},
}
VALID_CONFIGS = ALL_CONFIGS + ("kcm_0.2", "mask_tuning_0.2")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--configs", default=None, help="Comma-separated Figure 4 config IDs (e.g. kcm_0.2,mask_tuning_0.2)")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--output_dir", default="experiments/figure4/mnli/results")
    parser.add_argument("--checkpoint", default=None, help="Already fine-tuned dense MNLI checkpoint for post-pruning methods")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--smoke_train_samples", type=int, default=256)
    parser.add_argument("--smoke_eval_samples", type=int, default=256)
    return parser.parse_args()


def run(args):
    configs = _selected_configs(args)
    smoke = args.mode == "smoke"
    epochs, batch_size = (1, 8) if smoke else (3, 32)
    train_limit = args.max_train_samples if args.max_train_samples is not None else (args.smoke_train_samples if smoke else None)
    eval_limit = args.max_eval_samples if args.max_eval_samples is not None else (args.smoke_eval_samples if smoke else None)
    if train_limit is not None and train_limit < 1:
        raise ValueError("Training sample limit must be positive")
    if eval_limit is not None and eval_limit < 1:
        raise ValueError("Evaluation sample limit must be positive")
    calibration_examples = 16 if smoke else 3000
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_source = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if checkpoint_source is not None and not checkpoint_source.exists():
        raise FileNotFoundError(f"Dense MNLI checkpoint does not exist: {checkpoint_source}")

    # A post-only run can consume the supplied checkpoint. Otherwise train one dense
    # model once and reuse it for the BERT reference and both post-pruning methods.
    post_requested = any(name in POST_CONFIGS for name in configs)
    save_dense = "bert" in configs or (post_requested and checkpoint_source is None)
    model_slug = args.model.replace("/", "_")
    checkpoint_slug = (checkpoint_source.name + "-" + hashlib.sha256(str(checkpoint_source).encode()).hexdigest()[:8]) if checkpoint_source else "internal_dense"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    device_slug = "".join(ch if ch.isalnum() else "-" for ch in device_name).strip("-")
    limit_slug = f"ep{epochs}_b{batch_size}_train{train_limit or 'all'}_eval{eval_limit or 'all'}"
    work_root = output / args.mode / model_slug / f"seed_{args.seed}" / device_slug / limit_slug / checkpoint_slug
    work_root.mkdir(parents=True, exist_ok=True)
    dense_dir = work_root / "bert"
    config_targets = {name: _config_target(name) for name in configs}
    selected_pruned_targets = {target for name, target in config_targets.items() if name != "bert"}
    scalar_target = (next(iter(selected_pruned_targets)) if len(selected_pruned_targets) == 1
                     else 1.0 if not selected_pruned_targets else None)

    report = {
        "status": "running", "figure": 4, "task": "mnli", "mode": args.mode,
        "model": args.model, "seed": args.seed, "configs": configs,
        "device": device_name,
        "checkpoint_argument": str(checkpoint_source) if checkpoint_source else None,
        "relative_flops_target": scalar_target,
        "relative_flops_targets": config_targets,
        "relative_flops_target_note": "Per-config targets are authoritative; the scalar is null when selected pruned configs use mixed targets.",
        "time_unit": "seconds",
        "timing_definitions": {
            "ours_pruning": "Measured in patched mask.py after model/tokenizer/dataset/dataloader setup, covering activation collection, clustering, mask selection, and mask writes.",
            "fine_tuning": "Measured around trainer.train(); model/data setup is reported separately as fine_tune_setup_wall_seconds.",
            "post_pruning": "Uses pruning_seconds returned by post_pruning API, which excludes model/data/import setup and stops before validation.",
        },
        "low_flops_adjustment": (
            "For Ours ratios where lambda=5 requests more FFN pruning than available, retain at least one FFN neuron and one head per layer, then transfer the infeasible FFN pruning remainder to attention while preserving the requested total FLOPs budget."
        ),
        "configuration": {
            "epochs": epochs, "train_batch_size": batch_size, "eval_batch_size": batch_size,
            "learning_rate": 2e-5, "max_train_samples": train_limit,
            "max_eval_samples": eval_limit, "ours_calibration_examples": calibration_examples,
            "post_calibration_examples": {"kcm": 16 if smoke else 2000,
                                          "mask_tuning": 16 if smoke else 2048},
            "sampled_tokens": 200, "lambda": 5, "threshold_step": 0.001,
        },
        "dense_checkpoint": str(dense_dir) if save_dense else None,
        "post_checkpoint": str(checkpoint_source or dense_dir) if post_requested else None,
        "dense_checkpoint_source": (
            "provided for post-pruning" if checkpoint_source and post_requested
            else "trained once and exported" if save_dense
            else None
        ),
        "post_pruning_timing_note": (
            "The dense MNLI fine-tuning prerequisite is included once in each post method total when trained by this run. "
            "With --checkpoint, its prior training time is external and excluded from post-method total_seconds."
        ),
        "runs": [],
    }
    with tempfile.TemporaryDirectory(prefix="figure4-source-overlay-") as temp_dir:
        overlay = build_overlay(ROOT, Path(temp_dir))
        _instrument_overlay(overlay)
        sys.path.insert(0, str(overlay))
        try:
            dense_result = None
            if "bert" in configs or (post_requested and checkpoint_source is None):
                dense_result = _train_dense(
                    args, overlay, work_root, dense_dir, train_limit, eval_limit,
                    epochs, batch_size, save_dense,
                )
                report["dense_reference"] = dense_result
                if "bert" in configs:
                    _store_config_result(report, dense_result, "bert", output)
                else:
                    _save_reports(output, report)

            for config_id in configs:
                if config_id == "bert":
                    if dense_result is None:
                        dense_result = _load_config_result(work_root / "bert" / "result.json")
                    if dense_result is not None:
                        _append_if_missing(report, dense_result)
                        _save_reports(output, report)
                    continue
                if config_id.startswith("ours_"):
                    result = _run_ours(
                        config_id, args, overlay, work_root, train_limit, eval_limit,
                        epochs, batch_size,
                    )
                else:
                    result = _run_post(
                        config_id, args, dense_dir, checkpoint_source, work_root,
                        eval_limit, batch_size, smoke, dense_result,
                    )
                _store_config_result(report, result, config_id, output)
        finally:
            sys.path.remove(str(overlay))

    report["status"] = "complete"
    _save_reports(output, report)


def _selected_configs(args):
    if args.configs is None:
        selected = SMOKE_CONFIGS if args.mode == "smoke" else ALL_CONFIGS
    else:
        selected = tuple(item.strip() for item in args.configs.split(",") if item.strip())
    invalid = [item for item in selected if item not in VALID_CONFIGS]
    if invalid:
        raise ValueError(f"Unknown config(s) {invalid}; valid IDs: {VALID_CONFIGS}")
    if not selected:
        raise ValueError("Select at least one config")
    if len(set(selected)) != len(selected):
        raise ValueError("Config IDs must not be repeated")
    return selected


def _config_target(config_id):
    if config_id == "bert":
        return 1.0
    if config_id.startswith("ours_"):
        return float(config_id.split("_", 1)[1])
    return POST_CONFIGS[config_id]["target"]


def _instrument_overlay(overlay):
    finetune_path = overlay / "finetune.py"
    source = finetune_path.read_text()
    train_anchor = '    train_result = trainer.train(resume_from_checkpoint=checkpoint)\n    metrics = train_result.metrics'
    if train_anchor not in source:
        raise RuntimeError("Cannot instrument trainer time: finetune.py anchor changed")
    source = source.replace(train_anchor, '''    import json
    import time
    train_started = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    train_wall_seconds = time.perf_counter() - train_started
    with open(os.path.join(training_args.output_dir, "trainer_train_timing.json"), "w") as timing_file:
        json.dump({"train_wall_seconds": train_wall_seconds}, timing_file)
    metrics = train_result.metrics
    trainer.save_metrics("train", metrics)''', 1)
    anchor = '''    if data_args.task_name == "mnli":
        test_datasets["mnli-mm"] = get_dataset("mnli-mm", tokenizer, subset="test", cache_dir=data_args.data_cache_dir)
    evaluation(data_args.task_name, trainer, test_datasets)'''
    if anchor not in source:
        raise RuntimeError("Cannot configure Figure 4 evaluation: finetune.py anchor changed")
    patched = source.replace(anchor, '''    evaluation(data_args.task_name, trainer, test_datasets)
    if os.environ.get("FIGURE4_SAVE_DENSE") == "1":
        trainer.save_model(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)''', 1)
    finetune_path.write_text(patched)

    mask_path = overlay / "mask.py"
    source = mask_path.read_text()
    if "import os, sys" not in source:
        raise RuntimeError("Cannot instrument pruning time: mask.py imports changed")
    source = source.replace("import os, sys", "import os, sys\nimport json, time", 1)
    split_anchor = '''    # Calculate constraint FLOPs
    pruned_attn_FLOPs = (1 - args.pruning_ratio) * total_FLOPs / (args.lambda_val + 1)
    pruned_ffn_FLOPs = args.lambda_val * pruned_attn_FLOPs
    target_attn_FLOPs = attn_FLOPs - pruned_attn_FLOPs
    target_ffn_FLOPs = ffn_FLOPs - pruned_ffn_FLOPs'''
    split_patch = '''    # Keep at least one FFN neuron and one attention head per layer. At very
    # low MNLI FLOPs targets, lambda=5 can request more FFN pruning than exists;
    # transfer the infeasible remainder to attention while conserving total FLOPs.
    desired_total_prune = (1 - args.pruning_ratio) * total_FLOPs
    desired_attn_prune = desired_total_prune / (args.lambda_val + 1)
    desired_ffn_prune = args.lambda_val * desired_attn_prune
    min_ffn_FLOPs = flops_per_neuron(seq_len, model_config["d_emb"]) * model_config["layer_num"]
    min_attn_FLOPs = flops_per_head(seq_len, model_config["d_emb"], model_config["head_size"]) * model_config["layer_num"]
    pruned_ffn_FLOPs = min(desired_ffn_prune, ffn_FLOPs - min_ffn_FLOPs)
    pruned_attn_FLOPs = desired_total_prune - pruned_ffn_FLOPs
    if pruned_attn_FLOPs > attn_FLOPs - min_attn_FLOPs + 1e-9:
        raise ValueError("Requested FLOPs target cannot retain at least one head and one FFN neuron per layer")
    target_attn_FLOPs = max(min_attn_FLOPs, attn_FLOPs - pruned_attn_FLOPs)
    target_ffn_FLOPs = max(min_ffn_FLOPs, ffn_FLOPs - pruned_ffn_FLOPs)'''
    if split_anchor not in source:
        raise RuntimeError("Cannot patch low-FLOPs allocation: mask.py anchor changed")
    source = source.replace(split_anchor, split_patch, 1)
    start_anchor = "    # Collect hidden representations\n"
    if start_anchor not in source:
        raise RuntimeError("Cannot instrument pruning start: mask.py anchor changed")
    source = source.replace(start_anchor, start_anchor + "    pruning_started = time.perf_counter()\n", 1)
    end_anchor = '    torch.save(neuron_mask, os.path.join(args.save_dir, "neuron_mask.pt"))'
    if end_anchor not in source:
        raise RuntimeError("Cannot instrument pruning end: mask.py anchor changed")
    source = source.replace(end_anchor, end_anchor + '''
    with open(os.path.join(args.save_dir, "pruning_timing.json"), "w") as timing_file:
        json.dump({"pruning_seconds": time.perf_counter() - pruning_started}, timing_file)''', 1)
    mask_path.write_text(source)

    cluster_path = overlay / "src/mask/cluster.py"
    source = cluster_path.read_text()
    loop_anchor = "while current_FLOPs > target_FLOPs:"
    if source.count(loop_anchor) != 2:
        raise RuntimeError("Unexpected FLOPs loop count in cluster.py")
    source = source.replace(loop_anchor, "while current_FLOPs > target_FLOPs + 1e-6:")
    neuron_anchor = "        th += step\n    \n    # conduct clustering based on the threshold and derive the preserved neuron indices"
    if neuron_anchor not in source:
        raise RuntimeError("Cannot guard infeasible neuron threshold: cluster.py anchor changed")
    source = source.replace(neuron_anchor, '''        if th >= 1.0 and current_FLOPs > target_FLOPs + 1e-6:
            raise RuntimeError("Cannot satisfy the requested FFN FLOPs target")
        th += step

    # conduct clustering based on the threshold and derive the preserved neuron indices''', 1)
    cluster_path.write_text(source)


def _subprocess_env(overlay, save_dense=False):
    env = os.environ.copy()
    paths = [str(overlay), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if save_dense:
        env["FIGURE4_SAVE_DENSE"] = "1"
    else:
        env.pop("FIGURE4_SAVE_DENSE", None)
    return env


def _train_dense(args, overlay, work_root, dense_dir, train_limit, eval_limit, epochs, batch_size, save_dense):
    result_path = work_root / "bert" / "result.json"
    if result_path.exists() and (not save_dense or (dense_dir / "config.json").exists()):
        return json.loads(result_path.read_text())
    mask_dir = work_root / "bert" / "all_kept_mask"
    mask_dir.mkdir(parents=True, exist_ok=True)
    config = __import__("transformers").AutoConfig.from_pretrained(args.model)
    torch.save(torch.ones(config.num_hidden_layers, config.num_attention_heads), mask_dir / "head_mask.pt")
    torch.save(torch.ones(config.num_hidden_layers, config.intermediate_size), mask_dir / "neuron_mask.pt")
    return _fine_tune(args, overlay, "bert", mask_dir, work_root / "bert", train_limit,
                      eval_limit, epochs, batch_size, save_dense)


def _run_ours(config_id, args, overlay, work_root, train_limit, eval_limit, epochs, batch_size):
    ratio = float(config_id.split("_", 1)[1])
    config_dir = work_root / config_id
    mask_dir = config_dir / "mask"
    result_path = config_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_start = time.perf_counter()
    mask_cmd = [sys.executable, str(overlay / "mask.py"), "--model", args.model,
                "--save_dir", str(mask_dir), "--task", "mnli",
                "--max_instances", "3000" if args.mode == "full" else "16",
                "--pruning_ratio", str(ratio), "--sampling_tokens", "200",
                "--lambda_val", "5", "--seed", str(args.seed), "--threshold_step", "0.001"]
    subprocess.run(mask_cmd, cwd=ROOT, check=True, env=_subprocess_env(overlay))
    mask_wall_seconds = time.perf_counter() - mask_start
    timing_path = mask_dir / "pruning_timing.json"
    if not timing_path.exists():
        raise RuntimeError(f"Figure 4 mask timing was not written to {timing_path}")
    pruning_seconds = json.loads(timing_path.read_text())["pruning_seconds"]
    result = _fine_tune(args, overlay, config_id, mask_dir, config_dir, train_limit,
                        eval_limit, epochs, batch_size, False)
    result.update({"config": config_id, "pruning_seconds": pruning_seconds,
                   "total_seconds": pruning_seconds + result["fine_tuning_seconds"],
                   "relative_flops_target": ratio,
                   "pruning_setup_wall_seconds": mask_wall_seconds})
    _write_result(result_path, result)
    return result


def _fine_tune(args, overlay, config_id, mask_dir, run_dir, train_limit, eval_limit, epochs, batch_size, save_dense):
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists() and (not save_dense or (run_dir / "config.json").exists()):
        return json.loads(result_path.read_text())
    cmd = [sys.executable, str(overlay / "finetune.py"),
           "--model_name_or_path", args.model, "--task_name", "mnli",
           "--mask_dir", str(mask_dir), "--output_dir", str(run_dir),
           "--seed", str(args.seed), "--per_device_train_batch_size", str(batch_size),
           "--per_device_eval_batch_size", str(batch_size), "--learning_rate", "2e-5",
           "--num_train_epochs", str(epochs), "--do_train", "--do_eval",
           "--report_to", "none", "--eval_strategy", "epoch", "--save_strategy", "epoch",
           "--max_train_samples", str(train_limit or -1), "--max_eval_samples", str(eval_limit or -1)]
    start = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True, env=_subprocess_env(overlay, save_dense))
    subprocess_wall_seconds = time.perf_counter() - start
    metric_file = run_dir / "eval_results.json"
    if not metric_file.exists():
        raise RuntimeError(f"Fine-tuning did not write {metric_file}")
    metrics = json.loads(metric_file.read_text())
    accuracy = metrics.get("eval_accuracy")
    if not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy):
        raise RuntimeError(f"Missing or non-finite MNLI eval_accuracy in {metric_file}")
    timing_path = run_dir / "trainer_train_timing.json"
    if not timing_path.exists():
        raise RuntimeError(f"Trainer timing was not written to {timing_path}")
    fine_tune_seconds = float(json.loads(timing_path.read_text())["train_wall_seconds"])
    train_runtime = _train_runtime(run_dir / "train_results.json")
    result = {
        "config": config_id, "accuracy": float(accuracy),
        "relative_flops_actual": 1.0 if config_id == "bert" else _mask_relative_flops(args.model, mask_dir),
        "pruning_seconds": 0.0, "fine_tuning_seconds": fine_tune_seconds,
        "fine_tune_setup_wall_seconds": max(0.0, subprocess_wall_seconds - fine_tune_seconds),
        "trainer_train_runtime_seconds": train_runtime,
        "total_seconds": fine_tune_seconds,
        "checkpoint": str(run_dir) if save_dense else None,
        "timing_basis": "time around trainer.train(); preprocessing/model load reported separately",
    }
    _remove_checkpoints(run_dir)
    _write_result(result_path, result)
    return result


def _run_post(config_id, args, dense_dir, checkpoint_source, work_root, eval_limit, batch_size, smoke, dense_result):
    from post_pruning import run_post_pruning

    post_config = POST_CONFIGS[config_id]
    method = post_config["method"]
    target = post_config["target"]
    calibration_examples = (16 if smoke else 2000) if method == "kcm" else (16 if smoke else 2048)
    checkpoint = checkpoint_source or dense_dir
    run_dir = work_root / config_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    post_start = time.perf_counter()
    post = run_post_pruning(
        method=method,
        target=target,
        checkpoint=checkpoint,
        output_dir=run_dir,
        seed=args.seed,
        calibration_examples=calibration_examples,
        eval_limit=eval_limit,
        batch_size=batch_size,
        smoke=smoke,
    )
    wall_seconds = time.perf_counter() - post_start
    accuracy = post.get("accuracy")
    pruning_seconds = post.get("pruning_seconds")
    if not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy):
        raise RuntimeError(f"Post-pruning {config_id} returned invalid accuracy")
    if not isinstance(pruning_seconds, (int, float)) or not math.isfinite(pruning_seconds):
        raise RuntimeError(f"Post-pruning {config_id} returned invalid pruning_seconds")
    prerequisite_seconds = dense_result["fine_tuning_seconds"] if dense_result and not checkpoint_source else None
    total = float(pruning_seconds) + (prerequisite_seconds or 0.0)
    actual_flops = post.get("relative_flops_actual")
    if not isinstance(actual_flops, (int, float)) or not math.isfinite(actual_flops):
        raise RuntimeError(f"Post-pruning {config_id} returned invalid relative_flops_actual")
    result = {
        **post, "config": config_id, "accuracy": float(accuracy),
        "relative_flops_target": target,
        "relative_flops_actual": float(actual_flops),
        "pruning_seconds": float(pruning_seconds),
        "fine_tuning_seconds": prerequisite_seconds,
        "total_seconds": total,
        "post_wall_seconds": wall_seconds,
        "checkpoint_source": "external" if checkpoint_source else "trained once by this run",
        "timing_note": "Dense fine-tuning prerequisite excluded from total because --checkpoint was supplied" if checkpoint_source else "Includes shared dense fine-tuning prerequisite once",
    }
    _write_result(result_path, result)
    return result


def _train_runtime(path):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    value = data.get("train_runtime")
    return float(value) if isinstance(value, (int, float)) else None


def _mask_relative_flops(model_name, mask_dir):
    from transformers import AutoConfig
    from src.utils.data import get_avg_seq_length
    from src.utils.flops import flops_per_head, flops_per_neuron

    config = AutoConfig.from_pretrained(model_name)
    head = torch.load(mask_dir / "head_mask.pt", map_location="cpu")
    neuron = torch.load(mask_dir / "neuron_mask.pt", map_location="cpu")
    seq_len = get_avg_seq_length("mnli")
    head_cost = flops_per_head(seq_len, config.hidden_size, config.hidden_size // config.num_attention_heads)
    neuron_cost = flops_per_neuron(seq_len, config.hidden_size)
    total = head_cost * config.num_hidden_layers * config.num_attention_heads + neuron_cost * config.num_hidden_layers * config.intermediate_size
    return (head_cost * float(head.sum()) + neuron_cost * float(neuron.sum())) / total


def _remove_checkpoints(path):
    for checkpoint in path.glob("checkpoint-*"):
        if checkpoint.is_dir():
            shutil.rmtree(checkpoint)


def _write_result(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def _append_if_missing(report, result):
    if not any(row.get("config") == result.get("config") for row in report["runs"]):
        report["runs"].append(result)


def _load_config_result(path):
    return json.loads(path.read_text()) if path.exists() else None


def _store_config_result(report, result, config_id, output):
    if config_id == "bert":
        _append_if_missing(report, result)
        _save_reports(output, report)
        return
    _append_if_missing(report, result)
    _save_reports(output, report)


def _save_reports(output, report):
    dense = report.get("dense_reference") or next(
        (row for row in report["runs"] if row.get("config") == "bert"), None
    )
    dense_total = dense.get("total_seconds") if dense else None
    dense_finetune = dense.get("fine_tuning_seconds") if dense else None
    for row in report["runs"]:
        if row.get("config") == "bert":
            row["speedup_vs_dense"] = 1.0
            row["fine_tuning_speedup_vs_dense"] = 1.0
        elif row.get("checkpoint_source") == "external" or not dense_total:
            row["speedup_vs_dense"] = None
            row["fine_tuning_speedup_vs_dense"] = None
        else:
            row["speedup_vs_dense"] = dense_total / row["total_seconds"] if row.get("total_seconds") else None
            ft = row.get("fine_tuning_seconds")
            row["fine_tuning_speedup_vs_dense"] = dense_finetune / ft if dense_finetune and ft else None
    (output / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    fields = ("config", "accuracy", "relative_flops_target", "relative_flops_actual", "pruning_seconds",
              "pruning_setup_wall_seconds", "fine_tuning_seconds", "fine_tune_setup_wall_seconds",
              "trainer_train_runtime_seconds", "total_seconds", "post_wall_seconds",
              "speedup_vs_dense", "fine_tuning_speedup_vs_dense", "checkpoint_source", "timing_note")
    with (output / "plot_data.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in report["runs"]:
            writer.writerow(row)


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
