"""Appended to the packaged repo bootstrap; uses its unmodified Dual-CP routines."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import subprocess
import sys
subprocess.run([
    sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=tokenizers",
    "transformers==4.57.3", "tokenizers==0.22.1", "datasets==4.4.1",
    "accelerate==1.11.0", "scikit-learn", "scipy",
], check=True)
import csv
import gc
import importlib.metadata
import json
import random
import shutil
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, default_data_collator, set_seed
sys.path.insert(0, str(root))
from src.mask.collect import collect_hidden_states
from src.mask.cluster import derive_head_tree, derive_neuron_tree, calculate_retained_head, calculate_retained_neuron
from src.utils.submodule import Architecture
from src.utils.extract import extract_config, extract_key
from src.utils.data import get_dataset, get_avg_seq_length
from src.utils.flops import flops_per_head, flops_per_neuron

MODEL = "bert-base-uncased"
RATIOS = REQUESTED_RATIOS
LAMBDA = 5.0
OUT = Path("/kaggle/working/results/mrpc_dual_cp_flops")
OUT.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available(), "Kaggle did not provide a GPU."
torch.set_num_threads(4)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


selection = None
if REQUESTED_SEED == -1:
    candidates = list(Path("/kaggle/input").rglob("selected_trial.json"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one selected_trial.json from the completed seed comparison job, found {candidates}")
    selection = json.loads(candidates[0].read_text())
    seed = int(selection["seed"])
else:
    seed = REQUESTED_SEED
set_seed(seed)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
train = get_dataset("mrpc", tokenizer, subset="train")
valid = get_dataset("mrpc", tokenizer, subset="valid")
raw_test = load_dataset("nyu-mll/glue", "mrpc", split="test")
assert len(raw_test) == 1725 and set(raw_test["label"]) <= {0, 1}


def tokenize_test(batch):
    result = tokenizer(batch["sentence1"], batch["sentence2"], padding="max_length", truncation=True, max_length=128)
    result["labels"] = batch["label"]
    return result


test = raw_test.map(tokenize_test, batched=True, remove_columns=raw_test.column_names)


def compute_metrics(prediction):
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(prediction.label_ids, predicted), "f1": f1_score(prediction.label_ids, predicted)}


config = {"d_emb": 768, "d_ffn": 3072, "head_num": 12, "head_size": 64, "layer_num": 12}
seq_len = get_avg_seq_length("mrpc")
head_cost = flops_per_head(seq_len, config["d_emb"], config["head_size"])
neuron_cost = flops_per_neuron(seq_len, config["d_emb"])
attention_cost = head_cost * config["head_num"] * config["layer_num"]
ffn_cost = neuron_cost * config["d_ffn"] * config["layer_num"]
total_cost = attention_cost + ffn_cost


def allocate_budget(ratio):
    if not 0 < ratio <= 1:
        raise ValueError("Relative FLOPs must be in (0, 1].")
    # Preserve mask.py's allocation wherever feasible. Record any fallback explicitly.
    pruned_attention = (1 - ratio) * total_cost / (LAMBDA + 1)
    target_attention = attention_cost - pruned_attention
    target_ffn = ffn_cost - LAMBDA * pruned_attention
    allocation = "repo_lambda5"
    original_targets = {"attention": target_attention, "ffn": target_ffn}
    if target_attention < head_cost * config["layer_num"] or target_ffn < neuron_cost * config["layer_num"]:
        # For 0.2 on MRPC the original target FFN is negative. Apply equal retention
        # fractions to both components; their sum still equals ratio * total_cost.
        # This is our feasibility correction, not a claimed author configuration.
        target_attention = ratio * attention_cost
        target_ffn = ratio * ffn_cost
        allocation = "proportional_retention_fallback"
    if target_attention < head_cost * config["layer_num"] or target_ffn < neuron_cost * config["layer_num"]:
        raise ValueError(f"FLOPs ratio {ratio} cannot retain at least one head/neuron in every layer.")
    return {
        "target_ratio": ratio, "status": "pending", "target_attention": target_attention,
        "target_ffn": target_ffn, "allocation": allocation, "original_repo_targets": original_targets,
        "effective_removed_ffn_to_attention_ratio": (
            (ffn_cost - target_ffn) / (attention_cost - target_attention)
            if target_attention < attention_cost else None
        ),
    }


records = [allocate_budget(ratio) for ratio in RATIOS]
manifest = {
    "method": "Dual-CP (P-pruning)", "task": "mrpc", "model": MODEL, "seed": seed,
    "seed_selection": selection, "source_sha256": SOURCE_SHA256,
    "targets": RATIOS, "lambda": LAMBDA, "calibration_examples": 3000, "sampled_tokens": 200,
    "seed_policy": "One fixed seed explicitly requested by user (2024 by default), shared across budgets; no per-budget seed search.",
    "allocation_policy": "Use original lambda=5 allocation when feasible. Otherwise retain the requested fraction of both attention and FFN FLOPs, recording a proportional_retention_fallback. This fallback is our implementation adjustment, not a verified paper setting.",
    "lr": 2e-5, "train_batch_size": 16, "eval_batch_size": 8, "epochs": 4, "max_length": 128,
    "fp16": False, "gpu": torch.cuda.get_device_name(0), "sequence_length_for_flops": seq_len,
    "flops_convention": "Repo attention+FFN MAC formula; excludes embeddings/classifier. Ratios use this convention.",
    "fidelity": "Paper-aligned average linkage and delta=0.001; corrected cluster-member head indexing and threshold overshoot. The 0.2 budget allocation is still an explicit implementation extension, not verified author settings.",
    "threshold_step": 0.001,
    "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "datasets", "scipy"]},
}
save_json(OUT / "manifest.json", manifest)
save_json(OUT / "results.json", records)
print(json.dumps(manifest, indent=2), flush=True)
for record in records:
    print("BUDGET:", json.dumps(record), flush=True)

# Collect and cluster once; use the same calibration sample and trees across all budgets.
set_seed(seed)
start = sync_time()
base = AutoModel.from_pretrained(MODEL).to("cuda")
assert extract_config("bert", base) == config
arch = Architecture(base, extract_key("bert"), config)
calibration = train.remove_columns("label")
indices = random.sample(range(len(calibration)), 3000)
save_json(OUT / "calibration_indices.json", indices)
loader = DataLoader(Subset(calibration, indices), batch_size=32, collate_fn=default_data_collator, shuffle=False)
attention, neurons = collect_hidden_states(arch, loader)
# Match mask.py's final sampling operation after the memory-efficient collector.
order = random.sample(range(len(attention[0])), 200)
attention = [item[order] for item in attention]
neurons = [item[order] for item in neurons]
collection_seconds = sync_time() - start
del base, arch, loader
gc.collect()
torch.cuda.empty_cache()
start = time.perf_counter()
head_distances, head_trees = derive_head_tree(config, attention)
del head_distances
neuron_distances, neuron_trees = derive_neuron_tree(config, neurons)
del neuron_distances
clustering_seconds = time.perf_counter() - start
shared = {"collection_seconds": collection_seconds, "clustering_seconds": clustering_seconds}
save_json(OUT / "shared_pruning_timing.json", shared)
torch.save({"head_trees": head_trees, "neuron_trees": neuron_trees}, OUT / "clustering_trees.pt")

for record in records:
    if record["status"] != "pending":
        continue
    ratio = record["target_ratio"]
    run_dir = OUT / f"flops_{ratio:.1f}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSTART Dual-CP MRPC target FLOPs={ratio:.1f}, seed={seed}", flush=True)
    try:
        start = time.perf_counter()
        head_threshold, head_mask = calculate_retained_head(seq_len, config, record["target_attention"], head_trees, attention)
        neuron_threshold, neuron_mask = calculate_retained_neuron(seq_len, config, record["target_ffn"], neuron_trees, neurons)
        assert (head_mask.sum(dim=1) > 0).all() and (neuron_mask.sum(dim=1) > 0).all()
        torch.save(head_mask, run_dir / "head_mask.pt")
        torch.save(neuron_mask, run_dir / "neuron_mask.pt")
        actual_ratio = (head_cost * head_mask.sum().item() + neuron_cost * neuron_mask.sum().item()) / total_cost
        if actual_ratio > ratio + 1e-6:
            raise RuntimeError(f"Actual FLOPs {actual_ratio} exceeds requested budget {ratio}.")
        mask_seconds = time.perf_counter() - start
        # Independent pretrained initialization at every FLOPs budget, never the fine-tuned baseline.
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
        dense_config = model.config.to_dict()
        start = time.perf_counter()
        architecture = Architecture(model, extract_key("bert_classifier"), config)
        architecture.prune(head_mask, neuron_mask)
        surgery_seconds = time.perf_counter() - start
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        save_json(run_dir / "dense_config.json", dense_config)
        arguments = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"), learning_rate=2e-5, num_train_epochs=4,
            per_device_train_batch_size=16, per_device_eval_batch_size=8,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="accuracy", greater_is_better=True, save_total_limit=1,
            seed=seed, data_seed=seed, fp16=False, optim="adamw_torch", weight_decay=0.0,
            warmup_ratio=0.0, report_to="none", logging_steps=25, dataloader_num_workers=0,
        )
        trainer = Trainer(
            model=model, args=arguments, processing_class=tokenizer, train_dataset=train,
            eval_dataset=valid, data_collator=default_data_collator, compute_metrics=compute_metrics,
        )
        save_json(run_dir / "training_arguments.json", arguments.to_dict())
        torch.cuda.reset_peak_memory_stats()
        start = sync_time()
        trained = trainer.train()
        train_seconds = sync_time() - start
        validation = trainer.evaluate()
        trainer.state.save_to_json(str(run_dir / "trainer_state.json"))
        test_output = trainer.predict(test, metric_key_prefix="test")
        predictions = test_output.predictions.argmax(axis=-1)
        # Nonuniform FFN widths cannot be reloaded with plain from_pretrained.
        # Preserve masks + original config + best weights; reload_model.py recreates the structure.
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, run_dir / "best_state_dict.pt")
        tokenizer.save_pretrained(run_dir / "tokenizer")
        with (run_dir / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["idx", "sentence1", "sentence2", "label", "prediction", "correct"])
            writer.writeheader()
            for row, predicted in zip(raw_test, predictions):
                writer.writerow({**row, "prediction": int(predicted), "correct": int(predicted == row["label"])})
        record.update({
            "status": "complete", "actual_relative_flops": actual_ratio,
            "head_threshold": head_threshold, "neuron_threshold": neuron_threshold,
            "heads_per_layer": head_mask.sum(dim=1).int().tolist(),
            "neurons_per_layer": neuron_mask.sum(dim=1).int().tolist(), "parameter_count": parameter_count,
            "mask_seconds": mask_seconds, "surgery_seconds": surgery_seconds,
            "train_seconds_including_epoch_eval_and_saves": train_seconds,
            "shared_pruning_timing": shared, "validation": validation, "test": test_output.metrics,
            "training": trained.metrics, "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
        })
        save_json(run_dir / "results.json", record)
        print(f"DONE FLOPs target={ratio:.1f}, actual={actual_ratio:.4f}: VAL Accuracy={validation['eval_accuracy'] * 100:.2f}% | TEST Accuracy={test_output.metrics['test_accuracy'] * 100:.2f}% F1={test_output.metrics['test_f1'] * 100:.2f}%", flush=True)
        del trainer, model, architecture, trained, test_output
        gc.collect()
        torch.cuda.empty_cache()
        # Check the resolved deletion target stays in this run's output directory.
        temporary_checkpoints = (run_dir / "checkpoints").resolve()
        temporary_checkpoints.relative_to(OUT.resolve())
        assert temporary_checkpoints.name == "checkpoints"
        shutil.rmtree(temporary_checkpoints)
    except Exception as error:
        record.update({"status": "failed", "error": repr(error)})
        save_json(run_dir / "results.json", record)
        save_json(OUT / "results.json", records)
        # Abort on a real execution failure instead of stacking CUDA or disk errors.
        raise
    save_json(OUT / "results.json", records)

with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["target_ratio", "status", "allocation", "actual_ratio", "val_accuracy", "val_f1", "test_accuracy", "test_f1", "parameter_count", "train_seconds"])
    writer.writeheader()
    for record in records:
        writer.writerow({
            "target_ratio": record["target_ratio"], "status": record["status"],
            "allocation": record["allocation"],
            "actual_ratio": record.get("actual_relative_flops"),
            "val_accuracy": record.get("validation", {}).get("eval_accuracy"),
            "val_f1": record.get("validation", {}).get("eval_f1"),
            "test_accuracy": record.get("test", {}).get("test_accuracy"),
            "test_f1": record.get("test", {}).get("test_f1"),
            "parameter_count": record.get("parameter_count"),
            "train_seconds": record.get("train_seconds_including_epoch_eval_and_saves"),
        })
print("SWEEP FINISHED. Check comparison.csv and results.json; allocation labels identify the feasibility-adjusted budget.", flush=True)
