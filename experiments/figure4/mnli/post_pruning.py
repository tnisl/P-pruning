"""MNLI post-pruning baselines for Figure 4."""

import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


KWON_REPO = "https://github.com/WoosukKwon/retraining-free-pruning.git"
KWON_REVISION = "806ac5a6ff53b4978e5330d45a3de692493e4d0b"
TARGET = 0.6
MNLI_AVG_LENGTH = 39.05


def prepare_kwon(source):
    subprocess.run(["git", "clone", "--quiet", KWON_REPO, str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", "--detach", KWON_REVISION], check=True)
    # Keep the upstream damped LSMR objective while avoiding a CUDA-specific CuPy wheel.
    solver = source / "utils/linalg.py"
    original = solver.read_text()
    before = """        CU_A = cupy.asarray(A.cpu().numpy())
        CU_B = cupy.asarray(B.cpu().numpy())
        solution = lsmr(CU_A, CU_B, damp=1)
        X = cupy.asnumpy(solution[0])
        X = torch.from_numpy(X).to(A.device)"""
    if original.count(before) != 1:
        raise RuntimeError("Pinned Mask-Tuning LSMR source no longer matches")
    after = """        solution = lsmr(A.cpu().numpy(), B.cpu().numpy(), damp=1)
        X = torch.as_tensor(solution[0], device=A.device, dtype=A.dtype)"""
    solver.write_text(original.replace("import cupy\nfrom cupyx.scipy", "from scipy")
                      .replace(before, after)
                      .replace("    else:\n        solution = lsmr", "        return X + 1, bool(torch.isfinite(X).all())\n"
                               "    else:\n        solution = lsmr"))
    # The upstream helper assigns encoder.layers, while Hugging Face uses encoder.layer.
    arch = source / "utils/arch.py"
    arch.write_text(arch.read_text().replace("encoder.layers =", "encoder.layer =")
                    .replace("num_hidden_layers = neuron_mask.shape[0]", "num_hidden_layers = len(get_layers(model))"))
    # The upstream search also considers head-only candidates above the budget.
    # They cannot occur at 60% for BERT-base, but must be excluded at 20%.
    search = source / "prune/search.py"
    original = search.read_text()
    before = "        neurons_mac = max_mac - heads_mac"
    if original.count(before) != 1:
        raise RuntimeError("Pinned Mask-Tuning MAC search no longer matches")
    search.write_text(original.replace(before, "        if heads_mac > max_mac:\n            break\n" + before))


def mnli_loader(tokenizer, split, batch_size, limit, seed=None, labels=True):
    dataset = load_dataset("nyu-mll/glue", "mnli", split=split)
    if limit is not None and seed is not None:
        dataset = dataset.select(random.Random(seed).sample(range(len(dataset)), min(limit, len(dataset))))
    elif limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    columns = [name for name in dataset.column_names if name != "label" or not labels]
    dataset = dataset.map(lambda batch: tokenizer(batch["premise"], batch["hypothesis"],
                                                 truncation=True, max_length=128),
                          batched=True, remove_columns=columns)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=DataCollatorWithPadding(tokenizer))


@torch.no_grad()
def kcm_mask(model, loader, dense_heads, dense_neurons, ffn_budget, head_budget=None):
    """Use KCM R²D² for FFN ranking, with optional unlabeled attention pruning."""
    layers = model.bert.encoder.layer
    sums = torch.zeros_like(dense_neurons)
    head_sums = torch.zeros_like(dense_heads) if head_budget is not None else None
    valid_tokens = None

    def accumulate(index):
        def hook(_module, _inputs, outputs):
            sums[index].add_((outputs * valid_tokens[..., None]).sum(dim=(0, 1)))
        return hook

    def accumulate_heads(index):
        def hook(_module, inputs):
            # The output projection receives the concatenated head contexts.
            contexts = inputs[0].reshape(*valid_tokens.shape, dense_heads.shape[1], -1)
            magnitude = contexts.abs().mean(dim=-1)
            head_sums[index].add_((magnitude * valid_tokens[..., None]).sum(dim=(0, 1)))
        return hook

    handles = [layer.intermediate.register_forward_hook(accumulate(i)) for i, layer in enumerate(layers)]
    if head_sums is not None:
        handles.extend(layer.attention.output.dense.register_forward_pre_hook(accumulate_heads(i))
                       for i, layer in enumerate(layers))
    try:
        for batch in loader:
            batch = {key: value.to(dense_heads.device) for key, value in batch.items()}
            valid_tokens = batch["attention_mask"]
            model(**batch)
    finally:
        for handle in handles:
            handle.remove()

    scores = []
    for layer, activation_sum in zip(layers, sums):
        weight = layer.output.dense.weight.detach().float().T.contiguous()
        kernel = torch.exp(-torch.cdist(weight, weight).square() / 2)
        coeff = torch.full_like(kernel, 1 / len(kernel))
        for _ in range(100):
            updated = coeff * torch.sqrt(kernel / (kernel @ coeff).clamp_min(1e-12))
            delta = (updated - coeff).abs().sum() / coeff.sum().clamp_min(1e-12)
            coeff = updated
            if delta.item() <= 0.01:
                break
        normalized = activation_sum / activation_sum.sum().clamp_min(1e-12)
        scores.append(coeff.diag() * normalized)
    mask = torch.zeros_like(dense_neurons).flatten()
    mask[torch.cat(scores).topk(ffn_budget).indices] = 1
    heads = dense_heads
    if head_sums is not None:
        # Retain the strongest head in each layer if the budget permits it.
        heads = torch.zeros_like(dense_heads)
        if head_budget >= len(layers):
            heads.scatter_(1, head_sums.argmax(dim=1, keepdim=True), 1)
            extra = head_budget - len(layers)
        else:
            extra = head_budget
        if extra:
            available_scores = head_sums.masked_fill(heads.bool(), float("-inf")).flatten()
            heads.view(-1)[available_scores.topk(extra).indices] = 1
    return heads, mask.view_as(dense_neurons)


def run_post_pruning(*, method, checkpoint, output_dir, seed, calibration_examples, eval_limit, batch_size, smoke,
                     target=TARGET):
    if method not in {"kcm", "mask_tuning"}:
        raise ValueError(f"Unknown post-pruning method: {method}")
    if not 0 < target < 1:
        raise ValueError("FLOPs target must be between zero and one")
    with tempfile.TemporaryDirectory(prefix="figure4-kwon-") as tmp:
        source = Path(tmp) / "source"
        prepare_kwon(source)
        sys.path.insert(0, str(source))
        try:
            return _run(method, checkpoint, Path(output_dir), seed, calibration_examples,
                        eval_limit, batch_size, smoke, target)
        finally:
            sys.path.remove(str(source))


def _run(method, checkpoint, output_dir, seed, calibration_examples, eval_limit, batch_size, smoke, target):
    from efficiency.mac import mac_per_head, mac_per_neuron
    from prune.fisher import collect_mask_grads
    from prune.rearrange import rearrange_mask
    from prune.rescale import rescale_mask
    from prune.search import search_mac
    from utils.arch import MaskNeurons
    from utils.schedule import get_pruning_schedule

    is_kcm = method == "kcm"
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, attn_implementation="eager").cuda().eval()
    config = model.config
    if config.model_type != "bert" or config.num_labels != 3 or config.pruned_heads:
        raise ValueError("Figure 4 post-pruning needs a dense BERT checkpoint fine-tuned on MNLI")
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    sample_count = calibration_examples if smoke else (2000 if is_kcm else 2048)
    sample = mnli_loader(tokenizer, "train", batch_size, sample_count, seed=seed, labels=not is_kcm)
    validation = mnli_loader(tokenizer, "validation_matched", batch_size, eval_limit)
    dense_heads = torch.ones(config.num_hidden_layers, config.num_attention_heads, device="cuda")
    dense_neurons = torch.ones(config.num_hidden_layers, config.intermediate_size, device="cuda")
    head_cost = mac_per_head(MNLI_AVG_LENGTH, config.hidden_size, config.hidden_size // config.num_attention_heads)
    neuron_cost = mac_per_neuron(MNLI_AVG_LENGTH, config.hidden_size)
    dense_cost = dense_heads.numel() * head_cost + dense_neurons.numel() * neuron_cost
    budget = target * dense_cost
    head_budget = None

    torch.cuda.synchronize()
    started = time.perf_counter()
    if is_kcm:
        keep = math.floor((budget - dense_heads.numel() * head_cost) / neuron_cost)
        if keep < 1:
            # FFN-only KCM cannot reach this budget. Give attention about
            # the same retention fraction, leaving the remaining MACs for R²D².
            max_heads = math.floor((budget - neuron_cost) / head_cost)
            head_budget = min(max_heads, max(config.num_hidden_layers, math.floor(target * dense_heads.numel())))
            if head_budget < 1:
                raise ValueError("KCM extension requires a budget for at least one head and one FFN neuron")
            keep = math.floor((budget - head_budget * head_cost) / neuron_cost)
        heads, neurons = kcm_mask(model, sample, dense_heads, dense_neurons, keep, head_budget)
        teacher_heads, teacher_neurons = dense_heads, dense_neurons
    else:
        head_grads, neuron_grads = collect_mask_grads(model, dense_heads, dense_neurons, sample)
        teacher_target = get_pruning_schedule(target=target, num_iter=2)[0]
        teacher_heads, teacher_neurons = search_mac(config, head_grads, neuron_grads, MNLI_AVG_LENGTH, teacher_target)
        heads, neurons = search_mac(config, head_grads, neuron_grads, MNLI_AVG_LENGTH, target)
        heads = rearrange_mask(heads, head_grads)
        neurons = rearrange_mask(neurons, neuron_grads)
    heads, neurons = rescale_mask(model, config, teacher_heads, teacher_neurons, heads, neurons,
                                  sample, classification_task=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    if not torch.isfinite(heads).all() or not torch.isfinite(neurons).all():
        raise RuntimeError(f"Non-finite {method} mask after tuning")
    heads_kept = int(heads.count_nonzero())
    neurons_kept = int(neurons.count_nonzero())
    actual_cost = heads_kept * head_cost + neurons_kept * neuron_cost
    if actual_cost > budget + 1e-6:
        raise RuntimeError(f"{method} retained {actual_cost / dense_cost:.6f} FLOPs above target {target}")

    correct = total = 0
    with torch.inference_mode(), MaskNeurons(model, neurons):
        for batch in validation:
            labels = batch.pop("labels").cuda()
            logits = model(head_mask=heads, **{name: value.cuda() for name, value in batch.items()}).logits
            correct += int((logits.argmax(dim=-1) == labels).sum())
            total += labels.numel()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(heads.cpu(), output_dir / "head_mask.pt")
    torch.save(neurons.cpu(), output_dir / "neuron_mask.pt")
    if is_kcm and head_budget is not None:
        protocol = ("Low-FLOPs extension of KCM: unlabeled mean absolute attention head activation ranking; "
                    "Nova et al. FFN R2D2 and Kwon output reconstruction")
    elif is_kcm:
        protocol = "Reimplemented Nova et al. FFN-only R2D2 and Kwon output reconstruction"
    else:
        protocol = "Upstream Kwon Fisher mask search, rearrangement and output reconstruction"
    return {"pruning_seconds": seconds, "accuracy": correct / total,
            "relative_flops_target": target, "heads_kept": heads_kept, "neurons_kept": neurons_kept,
            "relative_flops_actual": actual_cost / dense_cost, "calibration_examples": sample_count,
            "kcm_attention_extension": head_budget is not None,
            "kwon_source_commit": KWON_REVISION, "mask_solver": "scipy_lsmr",
            "evaluation_backend": "BERT with tuned head and neuron masks",
            "protocol": protocol}
