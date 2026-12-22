"""Download only RE2 metric files from the specified RCAEval snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17"
BASE = f"https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/{REVISION}"


def download(case, root):
    name = case["id"]
    path = root / name.split("_")[0] / (name + ".parquet")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Unexpected existing file, leaving untouched: {path}")
        return
    with urlopen(f"{BASE}/{name}/metrics.parquet", timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != case["sha256"]:
        raise ValueError(f"Checksum mismatch: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--system", choices=["ss", "ob", "tt", "all"], default="all")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("cases.json").read_text())
    for system, cases in manifest.items():
        if args.system in ("all", system):
            for case in cases:
                download(case, args.data)
