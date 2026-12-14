"""Prepare KCM/official Mask-Tuning sweeps; never submits a job."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--username", required=True)
parser.add_argument("--method", choices=["both", "mask_tuning", "kcm"], default="both")
args = parser.parse_args()
folder = Path(__file__).resolve().parent
source = folder.parents[2] / "shared" / "pruning_source"
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(source.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".md"}:
            archive.write(path, path.relative_to(source).as_posix())
payload = buffer.getvalue()
bootstrap = f'''import base64, io, zipfile
from pathlib import Path
root = Path("/kaggle/working/local_source")
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(payload).decode()!r}))).extractall(root)
SOURCE_SHA256 = {hashlib.sha256(payload).hexdigest()!r}
METHOD = {args.method!r}
'''
(folder / "run.py").write_text(bootstrap + (folder / "runner.py").read_text(encoding="utf-8"), encoding="utf-8")
suffix = {"both": "postprune", "mask_tuning": "mask-tuning", "kcm": "kcm"}[args.method]
slug = f"p-pruning-qnli-{suffix}"
metadata = {
    "id": f"{args.username}/{slug}", "title": slug,
    "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
    "model_sources": [], "kernel_sources": [f"{args.username}/p-pruning-qnli-baseline"],
}
(folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Prepared", metadata["id"], "method:", args.method)
