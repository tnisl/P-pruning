import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--username", required=True)
parser.add_argument("--dataset", choices=["uit-vsfc", "victsd", "told-br"], default="uit-vsfc")
parser.add_argument("--experiment", choices=["table2", "figure4"], required=True)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--seed", type=int, default=None,
                    help="Explicit seeds create separate -seedN Kaggle jobs (default run: 2024).")
parser.add_argument("--figure4-part", choices=["all", "right", "diagnose", "benchmark", "padding", "length-probe", "layer11-probe"], default="all",
                    help="right runs only dense baseline and Dual-CP fine-tuning speedups.")
parser.add_argument("--backbone", choices=["phobert-v2", "xlmr-base"], default="phobert-v2")
parser.add_argument("--model-dataset", default="phamthinhzoro/uit-vsfc-phobert-base-v2")
parser.add_argument("--sampling-tokens", type=int, default=200)
parser.add_argument("--neutral-reference", type=Path)
parser.add_argument("--neutral-reference-notebook")
args = parser.parse_args()
xlm = args.backbone == "xlmr-base"
if args.dataset != "uit-vsfc" and (not xlm or args.experiment != "table2" or
                                   args.neutral_reference or args.neutral_reference_notebook):
    parser.error("ViCTSD and ToLD-Br require Table 2 with XLM-R-base")
if xlm and args.experiment == "figure4" and args.figure4_part != "right":
    parser.error("For Figure 4, XLM-R-base requires right mode")
if args.neutral_reference and args.neutral_reference_notebook:
    parser.error("Choose one neutral reference source")
neutral_control = bool(args.neutral_reference or args.neutral_reference_notebook)
if neutral_control:
    if xlm:
        parser.error("The neutral calibration control uses the existing PhoBERT Random mask")
    if (args.experiment, args.seed, args.sampling_tokens, args.smoke) != ("table2", 42, 200, False):
        parser.error("Neutral control requires Table 2, seed 42 and 200 tokens")
    if args.neutral_reference and not args.neutral_reference.is_file():
        parser.error("Pass the old 200-token job's mask-random-0.6.json")
if args.sampling_tokens < 1:
    parser.error('--sampling-tokens must be positive')
here = Path(__file__).resolve().parent
experiments = here.parents[1]
source = experiments / "shared/pruning/extended/src"
adapters = experiments / "figure2/vlogqa/postprune"
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
    bundle.write(here / "run.py", "run.py")
    bundle.write(here / "speed_probe.py", "speed_probe.py")
    if neutral_control:
        bundle.write(here / "neutral_control.py", "neutral_control.py")
    if args.neutral_reference:
        bundle.write(args.neutral_reference, "old-random-mask.json")
    bundle.write(adapters / "kcm.py", "kcm.py")
    bundle.writestr("mask_tuning.py", (adapters / "mask_tuning.py").read_text().replace(
        "classification_task=False", "classification_task=True"))
    for root, name in [(source, "src"), (adapters / "compat", "compat")]:
        for file in root.rglob("*.py"):
            bundle.write(file, f"{name}/{file.relative_to(root).as_posix()}")
seed = 2024 if args.seed is None else args.seed
slug = (f"{args.dataset}-{args.experiment}"
        + ("-" + args.figure4_part if args.experiment == "figure4" and args.figure4_part != "all" else "")
        + ("-xlmr-base" if xlm else "")
        + (f"-t{args.sampling_tokens}" if args.sampling_tokens != 200 else "")
        + ("-neutral32" if neutral_control else "")
        + (f"-seed{seed}" if args.seed is not None else "")
        + ("-smoke" if args.smoke else ""))
diagnostics = {'benchmark': 'benchmark', 'padding': 'padding', 'length-probe': 'length_groups', 'layer11-probe': 'layer_ablation', 'diagnose': 'timing'}
folder = "jobs/" + ("xlmr" if xlm else "phobert")
if args.dataset == "uit-vsfc" and args.experiment == "figure4" and args.figure4_part in diagnostics:
    folder = "diagnostics/" + diagnostics[args.figure4_part]
elif args.dataset != "uit-vsfc":
    folder = "jobs"
job = experiments / args.experiment / args.dataset / folder / slug
job.mkdir(parents=True, exist_ok=True)
payload = base64.b64encode(buffer.getvalue()).decode()
model = "FacebookAI/xlm-roberta-base" if xlm else "vinai/phobert-base-v2"
cli = ["run.py", "--experiment", args.experiment, "--model", model,
       "--seed", str(seed), "--sampling_tokens", str(args.sampling_tokens)]
if args.dataset != "uit-vsfc":
    cli += ["--dataset", args.dataset]
if not xlm:
    cli.append("--kaggle-checkpoint")
if args.smoke:
    cli.append("--smoke")
if args.experiment == "figure4":
    cli += ["--figure4-part", args.figure4_part]
if args.neutral_reference:
    cli += ["--neutral-reference", "/tmp/uit_vsfc_source/old-random-mask.json"]
if args.neutral_reference_notebook:
    cli += ["--neutral-reference", "/kaggle/input"]
deps = (experiments / "figure2/vlogqa/requirements.txt").read_text().splitlines() + ["scikit-learn"]
(job / "run.py").write_text(f'''import base64, io, os, runpy, subprocess, sys, zipfile
from pathlib import Path
os.environ.update(USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="0")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{deps!r}], check=True)
root = Path("/tmp/uit_vsfc_source")
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
    bundle.extractall(root)
sys.path.insert(0, str(root))
sys.argv = {cli!r}
runpy.run_path(str(root / "run.py"), run_name="__main__")
''')
(job / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.username}/{slug}", "title": slug, "code_file": "run.py",
    **({"kernel_sources": [args.neutral_reference_notebook]} if args.neutral_reference_notebook else {}),
    "language": "python", "kernel_type": "script", "is_private": True,
    "dataset_sources": [] if xlm else [args.model_dataset], "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4"
}, indent=2))
print(job.relative_to(experiments.parent))
print(f"Seed {seed}; Kaggle job: {args.username}/{slug}")
