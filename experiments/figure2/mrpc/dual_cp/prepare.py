"""Package existing repo code for a private MRPC Dual-CP sweep."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--username", required=True)
parser.add_argument("--seed", type=int, default=2024, help="Fixed training seed (default 2024)")
parser.add_argument("--relative-flops", nargs="+", type=float, default=[.9,.8,.7,.6,.5,.4,.3,.2])
args = parser.parse_args()
if any(not 0 < ratio < 1 for ratio in args.relative_flops):
    parser.error("Relative FLOPs must be in (0, 1); unpruned baseline is a separate run.")
folder = Path(__file__).resolve().parent
source = folder.parents[2] / "shared" / "pruning_source"
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(source.rglob("*.py")):
        if "__pycache__" not in path.parts:
            archive.write(path, path.relative_to(source).as_posix())
payload = buffer.getvalue()
bootstrap = f'''import base64, io, zipfile
from pathlib import Path
root = Path("/kaggle/working/local_source")
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(payload).decode()!r}))).extractall(root)
SOURCE_SHA256 = {hashlib.sha256(payload).hexdigest()!r}
REQUESTED_SEED = {args.seed!r}
REQUESTED_RATIOS = {args.relative_flops!r}
'''
(folder / "run.py").write_text(bootstrap + (folder / "runner.py").read_text(encoding="utf-8"), encoding="utf-8")
metadata = {
    "id": f"{args.username}/p-pruning-mrpc-dual-cp-flops",
    "title": "P-pruning MRPC Dual CP FLOPs", "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [], "competition_sources": [], "model_sources": [],
    "kernel_sources": [f"{args.username}/p-pruning-mrpc-seed2026"] if args.seed == -1 else [],
}
(folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Prepared", metadata["id"], "seed:", "retained after old-vs-new test comparison" if args.seed == -1 else args.seed)
