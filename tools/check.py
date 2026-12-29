"""Run CPU checks from an installed source checkout, writing only to a temporary directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true", help="include the local Chromium task")
    args = parser.parse_args()
    for group in ("tests", "infra"):
        run("-m", "unittest", "discover", "-s", group)
    run("results/summarize.py")
    run("infra/serve.py", "--dry-run")
    run("training/launch.py", "--mode", "full")
    if args.browser:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run("examples/chart.py", "--record", root / "chart.jsonl")
            trace = [json.loads(line) for line in (root / "chart.jsonl").read_text().splitlines()]
            if not trace or not all(t["sash_version"] == "web-v3" and not t["recovery_enabled"] for t in trace):
                raise RuntimeError("Unexpected Web defaults")
            run("examples/chart.py", "--check-recall")
            run("examples/recovery.py")
            run("tools/check_live.py")
    print("PASS | CPU checks completed")


if __name__ == "__main__":
    main()
