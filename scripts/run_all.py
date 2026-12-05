#!/usr/bin/env python3
"""One command: download -> build -> train -> evaluate -> export -> demo.

Runs the stages in separate processes so a 1 GB machine never holds two big
arrays at once. Total time on one CPU: about 5 minutes.
"""
import subprocess, sys

PYTHON = sys.executable
STAGES = [
    [PYTHON, "scripts/download_data.py"],
    [PYTHON, "scripts/build_dataset.py", "--stage", "cases", "--splits", "train"],
    [PYTHON, "scripts/build_dataset.py", "--stage", "cases", "--splits", "validate,test", "--append"],
    [PYTHON, "scripts/build_dataset.py", "--stage", "matrix"],
    [PYTHON, "scripts/build_dataset.py", "--stage", "docs"],
    [PYTHON, "scripts/train.py", "--stage", "fit"],
    [PYTHON, "scripts/train.py", "--stage", "eval"],
    [PYTHON, "scripts/make_reports.py"],
    [PYTHON, "scripts/export_model.py"],
    [PYTHON, "scripts/build_demo.py"],
]


def main():
    for cmd in STAGES:
        print("\n$", " ".join(cmd[1:]), flush=True)
        r = subprocess.run(cmd)
        if r.returncode:
            sys.exit(f"stage failed: {' '.join(cmd)}")
    print("\nDone. Open demo/index.html, or reports/metrics.json for the numbers.")


if __name__ == "__main__":
    main()
