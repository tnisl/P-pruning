"""Package the self-contained QNLI or SST-2 baseline as a Kaggle script."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--task", choices=("qnli", "sst2"), required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    slug = f"p-pruning-{args.task}-baseline"
    job = here / args.task / "baseline" / "jobs" / slug
    job.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(here / args.task / "baseline" / "run.py", job / "run.py")
    metadata = {
        "id": f"{args.username}/{slug}", "title": slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "model_sources": [], "kernel_sources": [],
    }
    (job / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(job)


if __name__ == "__main__":
    main()
