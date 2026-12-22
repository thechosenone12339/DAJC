"""Compare seed-23 branch and merged event lists against the research archive."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--system", default="all", choices=["tt", "ob", "ss", "all"])
    args = parser.parse_args()
    reference = Path(__file__).with_name("reference-events.json")
    expected = json.loads(reference.read_text())
    for key in (["ss", "ob", "tt"] if args.system == "all" else [args.system]):
        actual = json.loads((args.output / f"{key}-23" / "events.json").read_text())
        target = {k: v for k, v in expected.items() if k.startswith("re2" + key + "_")}
        if len(target) != 60 or actual != target:
            bad = [k for k in sorted(set(actual) | set(target)) if actual.get(k) != target.get(k)]
            raise SystemExit(f"{key}: event mismatch for {bad}")
        print(f"{key}: {len(target)} cases match on both branches and merged alerts")
