"""Post-fine-tuning baselines on MRPC; no model retraining and one fixed seed."""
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

import contextlib
import csv
import gc
import hashlib
import importlib.metadata
import json
import shutil
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, default_data_collator, set_seed
sys.path.insert(0, str(root))
from src.utils.data import get_avg_seq_length
from src.mask.kcm import collect_statistics, build_rankings, select_filters

assert torch.cuda.is_available(), "Kaggle must provide a GPU."
torch.set_num_threads(4)
OUT = Path("/kaggle/working/results/mrpc_postprune")
OUT.mkdir(parents=True, exist_ok=True)
RATIOS = [1.0, .9, .8, .7, .6, .5, .4, .3, .2]
selected_files = list(Path("/kaggle/input").rglob("selected_trial.json"))
if len(selected_files) != 1:
    raise RuntimeError(f"Expected one selected trial from the original completed BERT tuning job; found {selected_files}")
selected = json.loads(selected_files[0].read_text())
seed = int(selected["seed"])
if seed != 2024:
    raise RuntimeError(f"User selected training seed2024, but attached checkpoint has seed={seed}.")
checkpoint = selected_files[0].parent / "best_model"
assert (checkpoint / "model.safetensors").is_file(), "Missing fine-tuned baseline weights."
set_seed(seed)
model, loading = AutoModelForSequenceClassification.from_pretrained(
    checkpoint, local_files_only=True, attn_implementation="eager", output_loading_info=True,
)
if loading["missing_keys"] or loading.get("mismatched_keys"):
    raise ValueError(f"Incomplete checkpoint: {loading}")
assert model.config.model_type == "bert"
model.cuda().eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
raw = load_dataset("nyu-mll/glue", "mrpc")
assert len(raw["train"]) == 3668 and len(raw["validation"]) == 408 and len(raw["test"]) == 1725
assert set(raw["test"]["label"]) <= {0, 1}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def tokenize(batch, padded=True):
    result = tokenizer(batch["sentence1"], batch["sentence2"], truncation=True, max_length=128,
                       padding="max_length" if padded else False)
    result["labels"] = batch["label"]
    return result


splits = {name: raw[name].map(tokenize, batched=True, remove_columns=raw[name].column_names)
          for name in ["train", "validation", "test"]}


def loader(data, batch_size=8, dynamic=False):
    return DataLoader(data, batch_size=batch_size, shuffle=False,
                      collate_fn=DataCollatorWithPadding(tokenizer) if dynamic else default_data_collator)


@torch.no_grad()
def evaluate_model(current, dataset, raw_rows, path, head_mask=None, neuron_mask=None):
    current.eval()
    predictions, labels = [], []
    mask_context = contextlib.nullcontext()
    if neuron_mask is not None:
        from src.mask.mask_tuning import MaskNeurons
        mask_context = MaskNeurons(current, neuron_mask)
    start = now()
    with mask_context:
        for batch in loader(dataset):
            batch = {key: value.cuda() for key, value in batch.items()}
            target = batch.pop("labels")
            kwargs = {"head_mask": head_mask} if head_mask is not None else {}
            logits = current(**batch, **kwargs).logits
            predictions.extend(logits.argmax(-1).cpu().tolist())
            labels.extend(target.cpu().tolist())
    elapsed = now() - start
    metrics = {
        "accuracy": accuracy_score(labels, predictions), "f1": f1_score(labels, predictions),
        "confusion_matrix_labels_0_1": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "examples": len(labels), "evaluation_seconds": elapsed,
        "timing_note": "Forward evaluation with masks is dense execution; logical pruned MACs do not imply measured inference speedup.",
    }
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["idx", "sentence1", "sentence2", "label", "prediction", "correct"])
        writer.writeheader()
        for row, predicted in zip(raw_rows, predictions):
            writer.writerow({**row, "prediction": predicted, "correct": int(predicted == row["label"])})
    return metrics


with (checkpoint / "model.safetensors").open("rb") as handle:
    checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
manifest = {
    "task": "mrpc", "method": METHOD, "ratios": RATIOS, "seed": seed, "selected_trial": selected,
    "checkpoint_sha256": checkpoint_hash, "source_sha256": SOURCE_SHA256,
    "checkpoint": str(checkpoint), "gpu": torch.cuda.get_device_name(0), "max_length": 128,
    "seed_policy": "User explicitly selected the existing seed2024 checkpoint from the original tuning job. Fixed across both methods and all budgets. No training or seed search.",
    "mask_tuning": {
        "source": "https://github.com/WoosukKwon/retraining-free-pruning",
        "commit": "806ac5a6ff53b4978e5330d45a3de692493e4d0b", "calibration_examples": 2048,
        "sampling": "train examples with replacement, matching official main.py",
        "stages": ["Fisher gradients", "MAC search", "mask rearrangement", "layer-wise rescaling"],
        "compatibility": "Device-independent tensors, modern BERT layer inputs, CPU SciPy float64 damped LSMR instead of GPU CuPy, infeasible head-count search guard. See packaged PROVENANCE.md.",
    },
    "kcm": {
        "implementation": "Independent FFN-only reimplementation; not the undisclosed P-pruning authors' implementation.",
        "calibration_examples": 2000, "scale_tokens": 2048, "sigma": 1., "alpha": .01,
        "max_iterations": 200, "stopping": "absolute", "d2_normalization": "l2",
        "scaling": "Upstream Kwon sequential reconstruction, replacing previous independent local FFN scaling.",
        "limitation": "Original KCM retains attention. Low budgets use a separately labelled experimental kcm_head_extension, NOT verified original KCM or Figure 2 reproduction.",
    },
    "flops_convention": "Repo attention+FFN MACs at mean MRPC length53.24; excludes embeddings/classifier.",
    "no_weight_retraining": True,
    "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "datasets", "scipy", "scikit-learn"]},
}
save_json(OUT / "manifest.json", manifest)
print(json.dumps(manifest, indent=2), flush=True)
# Keep one copy of dense weights so saved masks and KCM recipes can be restored offline.
shutil.copytree(checkpoint, OUT / "source_checkpoint", dirs_exist_ok=True)
rows = []


def save_rows():
    save_json(OUT / "results.json", rows)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "target_ratio", "status", "actual_ratio", "val_accuracy", "val_f1", "test_accuracy", "test_f1", "pruning_seconds_excluding_shared", "shared_seconds", "reason"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "method": row["method"], "target_ratio": row["target_ratio"], "status": row["status"],
                "actual_ratio": row.get("actual_relative_flops"),
                "val_accuracy": row.get("validation", {}).get("accuracy"), "val_f1": row.get("validation", {}).get("f1"),
                "test_accuracy": row.get("test", {}).get("accuracy"), "test_f1": row.get("test", {}).get("f1"),
                "pruning_seconds_excluding_shared": row.get("pruning_seconds_excluding_shared"),
                "shared_seconds": row.get("shared_seconds"), "reason": row.get("reason"),
            })


baseline_dir = OUT / "baseline"
baseline_dir.mkdir(exist_ok=True)
baseline = {
    "validation": evaluate_model(model, splits["validation"], raw["validation"], baseline_dir / "validation_predictions.csv"),
    "test": evaluate_model(model, splits["test"], raw["test"], baseline_dir / "test_predictions.csv"),
    "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
}
save_json(baseline_dir / "results.json", baseline)
methods = ["mask_tuning", "kcm"] if METHOD == "both" else [METHOD]
sequence_length = get_avg_seq_length("mrpc")
for method in methods:
    method_dir = OUT / method
    method_dir.mkdir(exist_ok=True)
    rows.append({"method": method, "target_ratio": 1.0, "status": "complete", "actual_relative_flops": 1.0,
                 "pruning_seconds_excluding_shared": 0., "shared_seconds": 0., **baseline})
    save_rows()
    try:
        set_seed(seed)
        head_scores = None
        if method == "mask_tuning":
            from src.mask.mask_tuning import collect_gradients, build_masks
            calibration_indices = np.random.choice(len(raw["train"]), 2048).tolist()
            calibration = raw["train"].select(calibration_indices).map(
                lambda batch: tokenize(batch, padded=False), batched=True, remove_columns=raw["train"].column_names,
            )
            calibration_loader = loader(calibration, batch_size=32, dynamic=True)
            save_json(method_dir / "calibration_indices.json", calibration_indices)
            start = now()
            head_grads, neuron_grads = collect_gradients(model, calibration_loader)
            shared_seconds = now() - start
            torch.save({"head_grads": head_grads.cpu(), "neuron_grads": neuron_grads.cpu()}, method_dir / "fisher_gradients.pt")
        else:
            calibration = splits["train"].shuffle(seed=seed).select(range(2000))
            # Save actual IDs, not a separately regenerated sampling sequence.
            raw_indices = raw["train"].shuffle(seed=seed).select(range(2000))["idx"]
            save_json(method_dir / "calibration_ids.json", list(raw_indices))
            start = now()
            statistics = collect_statistics(model, loader(calibration), scale_tokens=2048, seed=seed)
            scores, diagnostics = build_rankings(model, statistics, sigma=1., alpha=.01,
                                                 max_iterations=200, stopping="absolute", normalization="l2")
            shared_seconds = now() - start
            torch.save({"scores": scores, "diagnostics": diagnostics}, method_dir / "ranking.pt")
            save_json(method_dir / "r2_diagnostics.json", diagnostics)
        save_json(method_dir / "shared_timing.json", {"shared_seconds": shared_seconds})
        for ratio in RATIOS[1:]:
            level_dir = method_dir / f"flops_{ratio:.1f}"
            level_dir.mkdir(exist_ok=True)
            row = {"method": method, "target_ratio": ratio, "seed": seed, "shared_seconds": shared_seconds}
            print(f"START {method}: FLOPs target {ratio:.1f}, seed {seed}", flush=True)
            extended = False
            if method == "kcm":
                try:
                    select_filters(model, scores, ratio, sequence_length)
                except ValueError as error:
                    extended = True
                    row.update(method="kcm_head_extension", original_kcm_infeasible_reason=str(error))
                    print("EXPERIMENTAL HEAD EXTENSION, NOT ORIGINAL KCM:", str(error), flush=True)
            torch.cuda.reset_peak_memory_stats()
            start = now()
            if method in {"mask_tuning", "kcm"}:
                if extended:
                    from src.mask.kcm_head_extension import rank_heads, build_extended_masks
                    if head_scores is None:
                        head_scores = rank_heads(model, loader(calibration))
                    hm, nm, budget = build_extended_masks(model, head_scores, scores, loader(calibration), ratio, sequence_length)
                elif method == "kcm":
                    from src.mask.mask_tuning import rescale_mask, compute_mask_mac, SOLVER_AUDIT
                    masks, budget = select_filters(model, scores, ratio, sequence_length)
                    device = next(model.parameters()).device
                    hm = torch.ones(model.config.num_hidden_layers, model.config.num_attention_heads, device=device)
                    nm = torch.stack(masks).float().to(device)
                    SOLVER_AUDIT.clear()
                    hm, nm = rescale_mask(model, model.config, torch.ones_like(hm), torch.ones_like(nm),
                                           hm, nm, loader(calibration), classification_task=True)
                    actual, original = compute_mask_mac(hm, nm, sequence_length, model.config.hidden_size)
                    budget["actual_relative_flops"] = float(actual/original)
                    budget["rescale_solver_audit"] = list(SOLVER_AUDIT)
                    if not torch.isfinite(hm).all() or not torch.isfinite(nm).all() or float(actual/original)>ratio+1e-6:
                        raise RuntimeError("Invalid KCM reconstructed masks")
                else:
                    hm, nm, budget = build_masks(model, head_grads, neuron_grads, calibration_loader, ratio, sequence_length)
                torch.save(hm.cpu(), level_dir / "head_mask.pt")
                torch.save(nm.cpu(), level_dir / "neuron_mask.pt")
                row.update(budget)
                row["structurally_compressed"] = False
                row["heads_per_layer"] = (hm != 0).sum(dim=1).cpu().tolist()
                row["neurons_per_layer"] = (nm != 0).sum(dim=1).cpu().tolist()
                current = model
                kwargs = {"head_mask": hm, "neuron_mask": nm}
            row["pruning_seconds_excluding_shared"] = now() - start
            row["validation"] = evaluate_model(current, splits["validation"], raw["validation"], level_dir / "validation_predictions.csv", **kwargs)
            row["test"] = evaluate_model(current, splits["test"], raw["test"], level_dir / "test_predictions.csv", **kwargs)
            row["parameter_count_stored"] = sum(parameter.numel() for parameter in current.parameters())
            row["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated()
            row["status"] = "complete"
            rows.append(row)
            save_json(level_dir / "results.json", row)
            save_rows()
            print(f"DONE {row['method']} FLOPs={ratio:.1f} actual={row['actual_relative_flops']:.4f}: VAL Accuracy={row['validation']['accuracy'] * 100:.2f}% | TEST Accuracy={row['test']['accuracy'] * 100:.2f}% F1={row['test']['f1'] * 100:.2f}%", flush=True)
            del hm, nm, kwargs
            gc.collect()
            torch.cuda.empty_cache()
        if method == "mask_tuning":
            del head_grads, neuron_grads, calibration_loader
        else:
            del statistics, scores
    except Exception as error:
        save_json(method_dir / "error.json", {"error": repr(error)})
        save_rows()
        raise
    gc.collect()
    torch.cuda.empty_cache()
print("FINISHED. Low-budget rows labelled kcm_head_extension are experimental extensions, NOT original KCM or verified paper reproductions.", flush=True)
