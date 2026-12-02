# This file is appended to the source snapshot by prepare.py.
import os
import subprocess
import sys
import time
import json
import platform
import importlib.metadata

# Use exactly one of the provisioned GPUs for this first reproducibility run.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"
subprocess.run([
    sys.executable, "-m", "pip", "install", "--quiet",
    "--only-binary=tokenizers",
    "transformers==4.57.3", "tokenizers==0.22.1", "datasets==4.4.1", "accelerate==1.11.0",
    "scikit-learn", "scipy",
], check=True)

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, Trainer,
    TrainingArguments, default_data_collator, set_seed,
)

assert torch.cuda.is_available(), "Kaggle did not provision a GPU."
sys.path.insert(0, str(root))
from src.utils.data import get_dataset

seed = 2024
set_seed(seed)
output = Path("/kaggle/working/results/mrpc_baseline_seed2024")
output.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
train_data = get_dataset("mrpc", tokenizer, subset="train")
dev_data = get_dataset("mrpc", tokenizer, subset="valid")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

def compute_metrics(prediction):
    predictions = prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    labels = prediction.label_ids
    predicted = np.argmax(predictions, axis=-1)
    return {"accuracy": accuracy_score(labels, predicted), "f1": f1_score(labels, predicted)}

arguments = TrainingArguments(
    output_dir=str(output / "checkpoints"),
    learning_rate=2e-5, num_train_epochs=4,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="accuracy",
    greater_is_better=True, save_total_limit=1,
    fp16=False, seed=seed, data_seed=seed, report_to="none",
    logging_steps=25, dataloader_num_workers=2,
)
trainer = Trainer(
    model=model, args=arguments, processing_class=tokenizer,
    train_dataset=train_data, eval_dataset=dev_data,
    data_collator=default_data_collator, compute_metrics=compute_metrics,
)
manifest = {
    "run_type": "unpruned_baseline", "source_sha256": SOURCE_SHA256,
    "model": "bert-base-uncased", "seed": seed,
    "train_examples": len(train_data), "dev_examples": len(dev_data),
    "max_length": 128, "epochs": 3, "learning_rate": 2e-5, "batch_size": 32,
    "gpu": torch.cuda.get_device_name(0), "visible_gpu_count": torch.cuda.device_count(),
    "python": platform.python_version(),
    "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "datasets", "accelerate"]},
    "note": "Uses local repo data preprocessing. Baseline skips pruning. Scores are on MRPC validation, not official test.",
}
(output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2), flush=True)
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.perf_counter()
train_result = trainer.train()
torch.cuda.synchronize()
train_seconds = time.perf_counter() - start
metrics = trainer.evaluate()
trainer.save_model(str(output / "best_model"))
tokenizer.save_pretrained(str(output / "best_model"))
trainer.save_state()
trainer.save_metrics("train", train_result.metrics)
trainer.save_metrics("eval", metrics)
summary = {"training": train_result.metrics, "validation": metrics,
           "train_wall_seconds_including_epoch_eval_and_saves": train_seconds,
           "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated()}
(output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)

(output / "selected_trial.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
