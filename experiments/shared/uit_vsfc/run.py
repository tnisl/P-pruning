import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, default_data_collator, set_seed)

here = Path(__file__).resolve().parent
if (here / "prepare.py").is_file():
    experiments = here.parents[1]
    sys.path[:0] = [str(experiments / "shared/pruning/extended"),
                    str(experiments / "figure2/vlogqa/postprune")]

from src.mask.collect import collect_hidden_states
from src.mask.cluster import (derive_head_tree, derive_neuron_tree, calculate_retained_head,
                              calculate_retained_neuron, _budget_clusters)
from src.utils.flops import flops_per_head, flops_per_neuron
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture
import kcm
import mask_tuning
from utils.arch import MaskNeurons

MODEL = "vinai/phobert-base"
XLM_MODEL = "FacebookAI/xlm-roberta-base"


class TimingTrainer(Trainer):
    """Diagnostic only: disjoint eval/save/load timers within Trainer.train."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_seconds = {"dev_evaluation": 0., "checkpoint_save": 0., "best_checkpoint_load": 0.}
        self.step_events = []
        self.step_count = 0

    def _timed(self, name, function, *args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            torch.cuda.synchronize()
            self.phase_seconds[name] += time.perf_counter() - started

    def evaluate(self, *args, **kwargs):
        return self._timed("dev_evaluation", super().evaluate, *args, **kwargs)

    def _save_checkpoint(self, *args, **kwargs):
        return self._timed("checkpoint_save", super()._save_checkpoint, *args, **kwargs)

    def _load_best_model(self, *args, **kwargs):
        return self._timed("best_checkpoint_load", super()._load_best_model, *args, **kwargs)

    def training_step(self, *args, **kwargs):
        self.step_count += 1
        # Exclude initial warmup; sample without synchronizing every train step.
        sampled = 20 < self.step_count <= 120
        if sampled:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        value = super().training_step(*args, **kwargs)
        if sampled:
            end.record()
            self.step_events.append((begin, end))
        return value

    def timing_report(self, elapsed, train_output):
        values = [a.elapsed_time(b) for a, b in self.step_events]
        return {"phases_seconds": dict(self.phase_seconds),
                "train_and_other_seconds": elapsed - sum(self.phase_seconds.values()),
                "hf_train_runtime": train_output.metrics.get("train_runtime"),
                "sampled_forward_backward_steps": len(values),
                "forward_backward_median_ms": float(np.median(values)) if values else None,
                "forward_backward_p90_ms": float(np.percentile(values, 90)) if values else None,
                "note": "CUDA event samples include forward/backward, exclude optimizer, data loading, evaluation and saving. Phase timers synchronize CUDA; diagnostic wall times have instrumentation overhead."}


def load_uit_vsfc():
    repo = "uitnlp/vietnamese_students_feedback"
    api = HfApi()
    revision = api.dataset_info(repo, revision="refs/convert/parquet", token=False).sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=revision, token=False)
    expected = {"train": 11426, "validation": 1583, "test": 3166}
    data_files = {}
    for split in expected:
        shards = sorted(name for name in files
                        if name.startswith(f"default/{split}/") and name.endswith(".parquet"))
        if not shards:
            raise RuntimeError(f"No official UIT-VSFC Parquet shards for {split} at {revision}")
        data_files[split] = [hf_hub_download(repo, name, repo_type="dataset",
                                             revision=revision, token=False) for name in shards]
    data = load_dataset("parquet", data_files=data_files)
    for split, count in expected.items():
        if (len(data[split]) != count or "sentence" not in data[split].column_names
                or set(data[split]["sentiment"]) != {0, 1, 2}):
            raise ValueError(f"Unexpected UIT-VSFC schema or row count for {split}")
    print(f"UIT-VSFC Parquet revision {revision}: {expected}", flush=True)
    return data


def architecture(model):
    key = dict(extract_key("bert_classifier"), prefix="roberta.encoder")
    config = extract_config("bert", model)
    return Architecture(model, key, config), config


def load_binary_dataset(name):
    from datasets import Dataset, DatasetDict

    if name == "victsd":
        repo = "tarudesu/ViCTSD"
        revision = HfApi().dataset_info(repo, token=False).sha
        files = {
            split: hf_hub_download(repo, f"ViCTSD_{suffix}.csv", repo_type="dataset",
                                   revision=revision, token=False)
            for split, suffix in (("train", "train"), ("validation", "valid"), ("test", "test"))
        }
        raw = load_dataset("csv", data_files=files)
        columns = ("Comment", "Toxicity")
    else:
        import csv
        import io
        import zipfile
        from urllib.request import urlopen

        url = "https://raw.githubusercontent.com/JAugusto97/ToLD-Br/main/experiments/data/1annotator.zip"
        with urlopen(url, timeout=90) as response:
            archive = response.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            raw = DatasetDict({
                split: Dataset.from_list(list(csv.DictReader(io.StringIO(
                    bundle.read(f"1annotator/ptbr_{split}_1annotator.csv").decode("utf-8-sig")
                ))))
                for split in ("train", "validation", "test")
            })
        columns = ("text", "toxic")
    text_column, label_column = columns
    result = DatasetDict()
    for split, data in raw.items():
        result[split] = data.map(
            lambda row: {"sentence": str(row[text_column] or ""), "sentiment": int(row[label_column])},
            remove_columns=data.column_names,
        )
        if set(result[split]["sentiment"]) != {0, 1}:
            raise ValueError(f"{name}/{split} must contain both binary labels")
    return result


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment runner requires a CUDA GPU.")
    gpu = torch.cuda.get_device_name(0)
    if args.experiment == "figure4" and "T4" not in gpu:
        raise RuntimeError(f"Expected T4, got {gpu}")
    torch.set_num_threads(4)
    model_name = args.model
    local_only = args.kaggle_checkpoint
    if local_only:
        required = ("config.json", "vocab.txt", "bpe.codes")
        candidates = [
            folder for folder in {p.parent for p in Path("/kaggle/input").rglob("config.json")}
            if all((folder / name).is_file() for name in required)
            and any((folder / name).is_file() for name in ("pytorch_model.bin", "model.safetensors"))
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one complete PhoBERT checkpoint under /kaggle/input; found {candidates}")
        model_name = str(candidates[0])
    xlm = args.model == XLM_MODEL
    token = False if local_only or xlm or args.model == MODEL else None
    print(f"Loading model {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, local_files_only=local_only)
    raw = load_uit_vsfc() if args.dataset == "uit-vsfc" else load_binary_dataset(args.dataset)
    label_ids = list(range(3 if args.dataset == "uit-vsfc" else 2))
    def encode(batch):
        sentences = batch["sentence"] if xlm else [ViTokenizer.tokenize(x) for x in batch["sentence"]]
        encoded = tokenizer(sentences,
                            padding="max_length", truncation=True, max_length=128)
        encoded["labels"] = batch["sentiment"]
        return encoded
    data = {key: split.map(encode, batched=True, remove_columns=split.column_names)
            for key, split in raw.items()}
    if args.smoke:
        data = {key: split.select(range(min(len(split), 128))) for key, split in data.items()}
    print("DATA", gpu, {key: len(split) for key, split in data.items()}, flush=True)
    out = Path("/kaggle/working")
    part_suffix = "-" + args.figure4_part if args.experiment == "figure4" and args.figure4_part != "all" else ""
    if xlm:
        part_suffix += "-xlmr-base"
    if args.sampling_tokens != 200:
        part_suffix += f"-t{args.sampling_tokens}"
    reference = None
    if args.neutral_reference:
        if (args.experiment, args.seed, args.sampling_tokens, args.smoke) != ("table2", 42, 200, False):
            raise ValueError("Neutral control requires Table 2, seed 42, 200 tokens and full data")
        from neutral_control import load_reference, sample_neutral, fixed_clusters, representatives
        reference = load_reference(Path(args.neutral_reference))
        part_suffix += "-neutral32"
    result_dir = out / "results" / f"{args.dataset}-{args.experiment}{part_suffix}-seed{args.seed}"
    result_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "experiment": args.experiment, "seed": args.seed, "model": args.model,
        "epochs": 1 if args.smoke else 4, "learning_rate": 2e-5,
        "train_batch_size": 16, "eval_batch_size": 16, "max_length": 128,
        "fp16": True, "checkpoint_selection": "dev macro_f1",
        "gpu": gpu, "splits": {key: len(split) for key, split in data.items()},
        "smoke": args.smoke,
        "calibration_tokens": args.sampling_tokens,
        "neutral_token_quota": 32 if reference else None,
        "figure4_part": args.figure4_part if args.experiment == "figure4" else None,
        "fine_tuning_time_scope": "Trainer.train wall time, including epoch dev evaluation and checkpoint saving; excludes pruning and final dev/test prediction",
        "speedup_definition": "same-job same-seed dense fine_tuning_seconds / pruned fine_tuning_seconds",
    }
    (result_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print("RUN CONFIG", json.dumps(run_config), flush=True)
    from tempfile import mkdtemp, TemporaryDirectory
    work = Path(mkdtemp(prefix="uit-vsfc-"))
    work.mkdir(exist_ok=True)
    def save(path, value):
        (result_dir / Path(path).name).write_text(json.dumps(value, indent=2), encoding="utf-8")
        print("CALIBRATION", json.dumps({k:v for k,v in value.items() if k != "train_window_indices"}), flush=True)
    shared = None
    padding_masks = None
    calibration_seconds = 0.0

    def metrics(predictions, labels):
        predicted = predictions.argmax(-1)
        return {"accuracy": 100 * accuracy_score(labels, predicted),
                "macro_f1": 100 * f1_score(labels, predicted, labels=label_ids,
                                           average="macro", zero_division=0)}

    def trainer_for(model, name):
        settings = TrainingArguments(output_dir=str(work / name),
            per_device_train_batch_size=16, per_device_eval_batch_size=16,
            num_train_epochs=1 if args.smoke else 4, learning_rate=2e-5,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="macro_f1",
            fp16=True, report_to=[], seed=args.seed)
        trainer_class = TimingTrainer if args.figure4_part == "diagnose" else Trainer
        return trainer_class(model=model, args=settings, train_dataset=data["train"],
                       eval_dataset=data["validation"], data_collator=default_data_collator,
                       compute_metrics=lambda pred: metrics(pred.predictions, pred.label_ids))

    def transform(model, dataset, tokenizer, run_dir):
        nonlocal shared, calibration_seconds, padding_masks
        torch.cuda.synchronize()
        pruning_start = time.perf_counter()
        _, config = architecture(model)
        if ratio == 1:
            return model
        # Calibration uses pretrained BERT and training windows only; no labels/dev/test.
        if shared is None:
            set_seed(args.seed)
            count = min(3000, len(dataset))
            indices = random.sample(range(len(dataset)), count)
            calibration = [{k: v for k, v in dataset[i].items()
                            if k in tokenizer.model_input_names} for i in indices]
            model.cuda()
            start = time.perf_counter()
            arch, _ = architecture(model)
            loader = DataLoader(calibration, batch_size=16, shuffle=False, collate_fn=default_data_collator)
            positions = None
            if reference:
                labels = [dataset[i]["labels"] for i in indices]
                positions, audit = sample_neutral(calibration, labels, random.getstate())
                save(out / "neutral-sample.json", audit)
            attention, neurons = collect_hidden_states(arch, loader, selected_tokens=positions)
            order = random.sample(range(len(attention[0])), args.sampling_tokens)
            attention = [v[order] for v in attention]
            neurons = [v[order] for v in neurons]
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            _, ht = derive_head_tree(config, attention)
            _, nt = derive_neuron_tree(config, neurons)
            shared = attention, neurons, ht, nt
            save(out / "calibration.json", {"train_window_indices": indices, "sampled_tokens": args.sampling_tokens,
                "seconds": time.perf_counter() - start, "seed": args.seed})
            calibration_seconds = time.perf_counter() - pruning_start
            pruning_start = time.perf_counter()
        attention, neurons, ht, nt = shared
        seq_len = 128  # Actual padded length for this model family.
        hc = flops_per_head(seq_len, config["d_emb"], config["head_size"])
        nc = flops_per_neuron(seq_len, config["d_emb"])
        ac = hc * config["head_num"] * config["layer_num"]
        fc = nc * config["d_ffn"] * config["layer_num"]
        removed = (1 - ratio) * (ac + fc) / 6
        ta, tf = ac - removed, fc - 5 * removed
        allocation = "repo_lambda5"
        original_targets = [ta, tf]
        if ta < hc * config["layer_num"] or tf < nc * config["layer_num"]:
            ta, tf = ratio * ac, ratio * fc
            allocation = "proportional_retention_fallback"
        if method == "cs_pad8":
            old_heads, old_neurons, head_clusters, neuron_clusters = padding_masks
            hm, nm = old_heads.clone(), old_neurons.clone()
        elif reference:
            allocation = "fixed_old_random_layer_counts"
            head_clusters = fixed_clusters(ht, reference["head_mask"], config["head_num"])
            neuron_clusters = fixed_clusters(nt, reference["neuron_mask"], config["d_ffn"])
            rng = random.Random(args.seed)
            hm = representatives(head_clusters, attention, config["head_size"], method, rng)
            nm = representatives(neuron_clusters, neurons, 1, method, rng)
        else:
            _, hm = calculate_retained_head(seq_len, config, ta, ht, attention)
            _, nm = calculate_retained_neuron(seq_len, config, tf, nt, neurons)
        layers = config["layer_num"]
        if method == "mc" and not reference:
            rng = random.Random(args.seed)
            for mask, trees, cost, target in [(hm, ht, hc, ta), (nm, nt, nc, tf)]:
                _, clusters = _budget_clusters(trees, mask.shape[1], cost, target)
                mask.zero_()
                for layer, labels in enumerate(clusters):
                    groups = {}
                    for index, label in enumerate(labels):
                        groups.setdefault(label, []).append(index)
                    mask[layer, [rng.choice(group) for group in groups.values()]] = 1
        elif method == "random":
            rng = random.Random(args.seed)
            for mask in (hm, nm):
                for layer in range(layers):
                    count = int(mask[layer].sum())
                    mask[layer].zero_()
                    mask[layer, rng.sample(range(mask.shape[1]), count)] = 1
        actual = (hc * hm.sum().item() + nc * nm.sum().item()) / (ac + fc)
        if actual > ratio + 1e-6:
            raise ValueError("Mask exceeds FLOPs budget")
        # Preserve exact masks/cluster assignments for attribution, not just final scores.
        if not reference and method != "cs_pad8":
            _, head_clusters = _budget_clusters(ht, hm.shape[1], hc, ta)
            _, neuron_clusters = _budget_clusters(nt, nm.shape[1], nc, tf)
        elif reference and (abs(actual - reference["actual"]) > 1e-8
              or any(mask.sum(1).int().tolist() != [sum(row) for row in reference[key]]
                     for key, mask in [("head_mask", hm), ("neuron_mask", nm)])):
            raise RuntimeError("Control mask disagrees with old Random budget")
        if args.figure4_part == "padding" and method == "cs":
            padding_masks = (hm.clone(), nm.clone(), head_clusters, neuron_clusters)
        audit = {"method": method, "target": ratio, "actual": actual,
                 "allocation": allocation, "original_targets": original_targets,
                 "head_mask": hm.int().tolist(), "neuron_mask": nm.int().tolist(),
                 "head_clusters": [x.tolist() for x in head_clusters],
                 "neuron_clusters": [x.tolist() for x in neuron_clusters]}
        mask_dir = run_dir if args.figure4_part == "length-probe" else result_dir
        (mask_dir / f'mask-{method}-{ratio}.json').write_text(json.dumps(audit), encoding='utf-8')
        arch, _ = architecture(model)
        arch.prune(hm, nm)
        torch.cuda.synchronize()
        timing.update(actual=actual, pruning_seconds=time.perf_counter()-pruning_start+calibration_seconds)
        for layer in range(layers):
            heads = int(hm[layer].sum())
            neurons_kept = int(nm[layer].sum())
            if (arch.get_attn_q(layer).out_features != heads * config["head_size"]
                    or arch.get_ffn1(layer).out_features != neurons_kept
                    or arch.get_ffn2(layer).in_features != neurons_kept):
                raise RuntimeError(f"Pruned dimensions disagree with masks at layer {layer + 1}")
        if method == "cs_pad8":
            from speed_probe import pad_ffn
            pad_ffn(model, 8)
            widths = [arch.get_ffn1(layer).out_features for layer in range(layers)]
            if any(w % 8 or w - int(nm[layer].sum()) not in range(8) for layer, w in enumerate(widths)):
                raise RuntimeError("Unexpected padded FFN widths")
            timing.update(mask_actual=actual, actual=(hc * hm.sum().item() + nc * sum(widths)) / (ac + fc),
                          padded_ffn_widths=widths)
        print(f"PRUNED target={ratio:.1f} actual={actual:.6f} "
              f"FFN neurons per layer={nm.sum(1).int().tolist()}", flush=True)
        return model


    if args.experiment == "figure4" and args.figure4_part == "length-probe":
        import copy
        from speed_probe import measure_length_variants

        if xlm or args.sampling_tokens != 200 or args.smoke:
            raise ValueError("Length probe requires full UIT-VSFC, PhoBERT and 200 calibration tokens")
        train = data["train"]
        groups = {"short": [], "medium": [], "long": []}
        lengths = [sum(mask) for mask in train["attention_mask"]]
        for index, length in enumerate(lengths):
            group = "short" if length <= 8 else "medium" if length <= 15 else "long"
            groups[group].append(index)
        pool_size = min(3000, *(len(indices) for indices in groups.values()))
        if not pool_size:
            raise ValueError("Every length group must have training examples")
        set_seed(args.seed)
        dense = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(label_ids), attn_implementation="eager", token=token, local_files_only=local_only)
        batch = default_data_collator([train[i] for i in range(16)])
        variants = {"dense-1.0": dense}
        mask_info = {"dense-1.0": {"actual": 1.0}}
        for group, members in groups.items():
            # Retain the same pool size for all groups. Each ratio shares the group's activations.
            pool = train.select(sorted(random.Random(args.seed).sample(members, pool_size)))
            print("LENGTH GROUP", json.dumps({"group": group, "available": len(members),
                  "pool_size": pool_size, "min_tokens": min(lengths[i] for i in members),
                  "max_tokens": max(lengths[i] for i in members)}), flush=True)
            shared = None
            group_dir = result_dir / group
            group_dir.mkdir(exist_ok=True)
            for ratio in (.9, .8):
                method = "cs"
                timing = {}
                key = f"{group}-{ratio}"
                variants[key] = transform(copy.deepcopy(dense), pool, tokenizer, group_dir)
                contents = json.loads((group_dir / f"mask-cs-{ratio}.json").read_text(encoding="utf-8"))
                mask_info[key] = {"actual": timing["actual"],
                                  "neurons_per_layer": [sum(row) for row in contents["neuron_mask"]],
                                  "heads_per_layer": [sum(row) for row in contents["head_mask"]]}
                print("LENGTH MASK", json.dumps({"variant": key, **mask_info[key]}), flush=True)
        measure_length_variants(variants, batch, mask_info, result_dir, args.seed)
        return

    if args.experiment == 'figure4' and args.figure4_part in ('benchmark', 'layer11-probe'):
        isolate_layer11 = args.figure4_part == 'layer11-probe'
        from speed_probe import probe
        set_seed(args.seed)
        dense = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(label_ids), attn_implementation='eager', token=token, local_files_only=local_only)
        batch = default_data_collator([data['train'][i] for i in range(16)])
        import copy
        for ratio in ((.9,) if isolate_layer11 else (.9, .8)):
            method = 'cs'
            timing = {}
            pruned = transform(copy.deepcopy(dense), data['train'], tokenizer, work)
            if isolate_layer11 and pruned.roberta.encoder.layer[10].intermediate.dense.out_features != 115:
                raise RuntimeError('Expected the original 115-wide FFN at layer 11')
            probe(dense, pruned, batch, result_dir / f'probe-{ratio}', args.seed,
                  isolate_layer11=isolate_layer11)
            del pruned
        return

    runs = [("baseline", 1.)]
    runs += [(m, .6) for m in ("random", "mc", "cs")] if args.experiment == "table2" else [
        ("cs", r) for r in (.9,.8,.7,.6,.5,.4,.3,.2)]
    if args.experiment == "figure4" and args.figure4_part == "diagnose":
        runs = [("baseline", 1.), ("cs", .9)]
        print("DIAG ENV", json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(), "gpu": gpu}), flush=True)
    if args.experiment == "figure4" and args.figure4_part == "padding":
        runs = [("baseline", 1.), ("cs", .9), ("cs_pad8", .9)]
    if reference:
        runs = [("mc", .6), ("cs", .6)]
    baseline_time = None
    results = []
    checkpoint = work / "dense"
    for method, ratio in runs:
        print(f"START {method} FLOPs={ratio} seed={args.seed}", flush=True)
        set_seed(args.seed)
        timing = {"actual": ratio}
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(label_ids), attn_implementation="eager", token=token, local_files_only=local_only)
        if method != "baseline":
            model = transform(model, data["train"], tokenizer, work)
        # XLM-R checkpoints are large; retain only the active run's checkpoints.
        checkpoint_dir = TemporaryDirectory(dir=work) if xlm else None
        run_name = Path(checkpoint_dir.name).name if checkpoint_dir else f"{method}-{ratio}"
        trainer = trainer_for(model, run_name)
        if isinstance(trainer, TimingTrainer):
            print("DIAG SHAPES", json.dumps({"method": method,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "linear_weights": {n: list(m.weight.shape) for n, m in model.named_modules()
                                     if isinstance(m, torch.nn.Linear)}}), flush=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        train_output = trainer.train()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if isinstance(trainer, TimingTrainer):
            timing["diagnostic"] = trainer.timing_report(elapsed, train_output)
            print("DIAG TIMING", json.dumps({"method": method, **timing["diagnostic"]}), flush=True)
        if method == "baseline":
            baseline_time = elapsed
            if args.experiment == "figure4" and args.figure4_part == "all":
                trainer.save_model(str(checkpoint))
        scores = {}
        for split in ("validation", "test"):
            prediction = trainer.predict(data[split])
            scores["dev" if split == "validation" else split] = metrics(
                prediction.predictions, prediction.label_ids)
            predicted = prediction.predictions.argmax(-1)
            detail = {"gold": prediction.label_ids.tolist(), "prediction": predicted.tolist(),
                      "confusion_matrix": confusion_matrix(prediction.label_ids, predicted, labels=label_ids).tolist(),
                      "classification_report": classification_report(prediction.label_ids, predicted,
                          labels=label_ids, output_dict=True, zero_division=0)}
            (result_dir / f'predictions-{method}-{ratio}-{split}.json').write_text(
                json.dumps(detail), encoding='utf-8')
            print('CLASS REPORT', method, ratio, split, json.dumps(detail['classification_report']), flush=True)
        result = dict(method=method, seed=args.seed, target=ratio, fine_tuning_seconds=elapsed,
                      speedup=baseline_time / elapsed if baseline_time is not None else None, **timing, **scores)
        results.append(result)
        with (result_dir / "results.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")
        temporary = result_dir / "results.tmp.json"
        temporary.write_text(json.dumps({"config": run_config, "results": results}, indent=2),
                             encoding="utf-8")
        temporary.replace(result_dir / "results.json")
        print("DONE TABLE2" if args.experiment == "table2" else "DONE FIGURE4 RIGHT",
              json.dumps(result), flush=True)
        if (args.experiment == "figure4" and args.figure4_part == "all"
                and method == "cs" and ratio in (.2,.6)):
            print("DONE FIGURE4 LEFT", json.dumps(result | {"method":"ours"}), flush=True)
        del trainer, model
        if checkpoint_dir:
            checkpoint_dir.cleanup()
        gc.collect()
        torch.cuda.empty_cache()
    print(f"SAVED RESULTS seed={args.seed}: {result_dir}", flush=True)
    print("SUMMARY: method | seed | dev accuracy | dev macro-F1 | test accuracy | test macro-F1",
          flush=True)
    for result in results:
        print(f"SUMMARY {result['method']} | {args.seed} | "
              f"{result['dev']['accuracy']:.2f} | {result['dev']['macro_f1']:.2f} | "
              f"{result['test']['accuracy']:.2f} | {result['test']['macro_f1']:.2f}", flush=True)
    if args.experiment == "figure4" and args.figure4_part == "all":
        postprune(checkpoint, data, trainer_for, metrics, args.seed)


def postprune(checkpoint, data, trainer_for, metrics, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(data["train"]), generator=generator)[:128].tolist()
    calibration = DataLoader(data["train"].select(indices), batch_size=2,
                             collate_fn=default_data_collator)
    for method in ("kcm", "mask_tuning"):
        for ratio in (.6, .2):
            print(f"START FIGURE4 LEFT {method} FLOPs={ratio}", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, attn_implementation="eager").cuda().eval()
            label = method
            heads = None
            torch.cuda.synchronize()
            started = time.perf_counter()
            if method == "kcm":
                batches = [{k: v.cuda() for k, v in batch.items() if k != "labels"}
                           for batch in calibration]
                stats = kcm.collect_statistics(model, batches, scale_tokens=512, seed=seed)
                scores, _ = kcm.build_rankings(model, stats)
                attention, cost, count = kcm.flops_budget(model, 128)
                total = attention + cost * count
                retained = attention
                if ratio == .2:
                    label = "kcm_head_extension"
                    layers = model.config.num_hidden_layers
                    width = model.config.num_attention_heads
                    keep = max(1, int(ratio * width))
                    head_rng = torch.Generator().manual_seed(seed)
                    heads = torch.zeros(layers, width)
                    for layer in range(layers):
                        heads[layer, torch.randperm(width, generator=head_rng)[:keep]] = 1
                    retained = attention * keep / width
                    heads = heads.cuda()
                recipe = kcm.make_recipe(model, scores, stats,
                                         ratio + (attention - retained) / total, 128)
                actual = (retained + cost * sum(int(m.sum()) for m in recipe["masks"])) / total
                kcm.apply_recipe(model, recipe)
            else:
                hg, ng = mask_tuning.collect_gradients(model, calibration)
                heads, neurons, audit = mask_tuning.build_masks(model, hg, ng, calibration, ratio, 128)
                actual = audit["actual_relative_flops"]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            scores = {}
            from contextlib import nullcontext
            context = MaskNeurons(model, neurons.cuda()) if method == "mask_tuning" else nullcontext()
            with context, torch.inference_mode():
                for split in ("validation", "test"):
                    outputs, labels = [], []
                    for batch in DataLoader(data[split], batch_size=16, collate_fn=default_data_collator):
                        labels.extend(batch.pop("labels").tolist())
                        inputs = {k: v.cuda() for k, v in batch.items()}
                        if heads is not None:
                            inputs["head_mask"] = heads.cuda()
                        outputs.append(model(**inputs).logits.cpu().numpy())
                    scores["dev" if split == "validation" else split] = metrics(
                        np.concatenate(outputs), np.asarray(labels))
            print("DONE FIGURE4 LEFT", json.dumps(dict(method=label, target=ratio, actual=actual,
                  pruning_seconds=elapsed, **scores)), flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["uit-vsfc", "victsd", "told-br"], default="uit-vsfc")
    parser.add_argument("--experiment", choices=["table2", "figure4"], required=True)
    parser.add_argument("--model", choices=[MODEL, "vinai/phobert-base-v2", XLM_MODEL], default=MODEL)
    parser.add_argument("--kaggle-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--figure4-part", choices=["all", "right", "diagnose", "benchmark", "padding", "length-probe", "layer11-probe"], default="all")
    parser.add_argument("--neutral-reference")
    parser.add_argument("--sampling_tokens", type=int, default=200)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
