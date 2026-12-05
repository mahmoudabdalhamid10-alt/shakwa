#!/usr/bin/env python3
"""One command: download -> build -> train every candidate -> pick -> demo.

Each stage runs in its own process so a small machine never holds two big
arrays at once. The training stages are time-boxed and resumable, so this
driver keeps handing them the remaining time until they report done.
"""
import subprocess
import sys

PYTHON = sys.executable


def run(cmd, repeat_until_done=False):
    print("\n$", " ".join(cmd[1:]), flush=True)
    while True:
        r = subprocess.run(cmd)
        if r.returncode == 0:
            return
        if r.returncode != 3 or not repeat_until_done:
            sys.exit(f"stage failed: {' '.join(cmd)}")


def main():
    run([PYTHON, "scripts/download_data.py"])
    run([PYTHON, "scripts/build_dataset.py", "--stage", "cases",
         "--splits", "train,validate,test"])
    run([PYTHON, "scripts/build_dataset.py", "--stage", "matrix"])
    run([PYTHON, "scripts/build_dataset.py", "--stage", "docs"])
    run([PYTHON, "scripts/bench.py", "prep", "--stage", "subsets"])
    run([PYTHON, "scripts/bench.py", "prep", "--stage", "old"])
    run([PYTHON, "scripts/bench.py", "prep", "--stage", "aug"])
    for model, train in (("lr_old", "old"), ("peb", "aug"), ("mlp", "aug"), ("lgbm", "aug")):
        run([PYTHON, "scripts/bench.py", "fit", model, "--train", train, "--minutes", "1.5"],
            repeat_until_done=True)
        run([PYTHON, "scripts/bench.py", "predict", model])
    run([PYTHON, "scripts/bench.py", "report", "--models", "lr_old,peb,mlp,lgbm",
         "--ensemble"])
    run([PYTHON, "scripts/finalize.py"])
    run([PYTHON, "scripts/text_layer.py"])
    run([PYTHON, "scripts/make_reports.py"])
    run([PYTHON, "scripts/build_demo.py"])
    print("\nDone. Open demo/index.html, or reports/metrics.json for the numbers.")


if __name__ == "__main__":
    main()
