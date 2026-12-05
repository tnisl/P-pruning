"""Build a temporary, Figure 5-only compatibility overlay over the fork sources."""
from pathlib import Path


def _copy_and_patch(root, overlay, relative, replacements):
    source = root / relative
    target = overlay / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    text = source.read_text()
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Expected patch anchor is absent in {relative}: {old!r}")
        text = text.replace(old, new, 1)
    target.write_text(text)


def build_overlay(root, overlay):
    """Copy only files needing experiment-specific compatibility and patch them."""
    root, overlay = Path(root), Path(overlay)
    _copy_and_patch(root, overlay, Path("finetune.py"), [
        ('''    data_cache_dir: Optional[str] = field(\n        default=None,\n        metadata={"help": "dataset cache directory."},\n    )''', '''    data_cache_dir: Optional[str] = field(\n        default=None,\n        metadata={"help": "dataset cache directory."},\n    )\n    max_train_samples: int = field(default=-1)\n    max_eval_samples: int = field(default=-1)'''),
        ('''    model = model_cls.from_pretrained(\n''', '''    if data_args.max_train_samples > 0:\n        train_dataset = train_dataset.select(range(min(data_args.max_train_samples, len(train_dataset))))\n    if data_args.max_eval_samples > 0 and hasattr(eval_dataset, "select"):\n        eval_dataset = eval_dataset.select(range(min(data_args.max_eval_samples, len(eval_dataset))))\n    if data_args.task_name in get_sequence_tasks():\n        test_dataset = eval_dataset\n\n    model = model_cls.from_pretrained(\n'''),
        ('''    training_args.evaluation_strategy = "epoch"''', '''    if hasattr(training_args, "eval_strategy"):\n        training_args.eval_strategy = "epoch"\n    else:\n        training_args.evaluation_strategy = "epoch"'''),
        ('    mask_dir: Optional[str] = field(', '    ffn_scales_path: Optional[str] = field(default=None)\n    mask_dir: Optional[str] = field('),
        ('    arch.prune(head_mask, neuron_mask)', '''    arch.prune(head_mask, neuron_mask)
    if model_args.ffn_scales_path is not None:
        from experiments.figure5.kcm_scaling import apply_ffn_scales
        factors = torch.load(model_args.ffn_scales_path, map_location="cpu", weights_only=True)
        apply_ffn_scales(arch, factors)'''),
    ])
    _copy_and_patch(root, overlay, Path("mask.py"), [
        ('parser.add_argument("--lambda_val", default=5, type=float)', 'parser.add_argument("--lambda_val", default=5, type=float)\nparser.add_argument("--seed", default=3407, type=int)\nparser.add_argument("--threshold_step", default=0.001, type=float)'),
        ('''    args = parser.parse_args()''', '''    args = parser.parse_args()\n    random.seed(args.seed)\n    torch.manual_seed(args.seed)'''),
        ('''    th_attn, head_mask = calculate_retained_head(seq_len, model_config, target_attn_FLOPs, attn_trees, ATTN_O_input)\n    th_ffn, neuron_mask = calculate_retained_neuron(seq_len, model_config, target_ffn_FLOPs, ffn_trees, FFN_2_input)''', '''    th_attn, head_mask = calculate_retained_head(seq_len, model_config, target_attn_FLOPs, attn_trees, ATTN_O_input, args.threshold_step)\n    th_ffn, neuron_mask = calculate_retained_neuron(seq_len, model_config, target_ffn_FLOPs, ffn_trees, FFN_2_input, args.threshold_step)'''),
        ('''    torch.save(neuron_mask, os.path.join(args.save_dir, "neuron_mask.pt"))''', '''    torch.save(neuron_mask, os.path.join(args.save_dir, "neuron_mask.pt"))\n    torch.save({"head_threshold": th_attn, "neuron_threshold": th_ffn}, os.path.join(args.save_dir, "thresholds.pt"))'''),
    ])
    _copy_and_patch(root, overlay, Path("src/mask/cluster.py"), [
        ('def calculate_retained_head(seq_len, config, target_FLOPs, trees, attn_input):', 'def calculate_retained_head(seq_len, config, target_FLOPs, trees, attn_input, threshold_step=0.001):'),
        ('    step = 0.0005', '    step = threshold_step'),
        ('for i, head_idx in enumerate(range(len(indices_in_cluster))):', 'for i, head_idx in enumerate(indices_in_cluster):'),
        ('def calculate_retained_neuron(seq_len, config, target_FLOPs, trees, ffn_input):', 'def calculate_retained_neuron(seq_len, config, target_FLOPs, trees, ffn_input, threshold_step=0.001):'),
        ('    step = 0.0005', '    step = threshold_step'),
    ])
    _copy_and_patch(root, overlay, Path("src/finetune/trainer.py"), [
        ('from datasets import load_metric\n', ''),
        ('metric = load_metric(task_name)', 'metric = evaluate.load(task_name)'),
        ('metric = load_metric("accuracy")', 'metric = evaluate.load("accuracy")'),
        ('tokenizer=tokenizer,', 'processing_class=tokenizer,'),
        ('tokenizer=tokenizer,', 'processing_class=tokenizer,'),
        ('tokenizer=tokenizer,', 'processing_class=tokenizer,'),
    ])
    _copy_and_patch(root, overlay, Path("src/finetune/eval.py"), [
        ('        trainer.log_metrics("eval", metrics)', '        trainer.log_metrics("eval", metrics)\n        trainer.save_metrics("eval", metrics)'),
    ])
    _copy_and_patch(root, overlay, Path("src/utils/data.py"), [
        ('load_dataset("glue", task_name, cache_dir=cache_dir)', 'load_dataset("nyu-mll/glue", task_name, cache_dir=cache_dir)'),
    ])
    return overlay
