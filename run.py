"""Solve one ARC task with the frozen v0.6 cascade."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "model" / "frozen"))

import predict_v6


def inference_task(task):
    return {"train": task["train"], "test": [{"input": pair["input"]} for pair in task["test"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--all-candidates", action="store_true")
    args = parser.parse_args()
    task = json.loads(args.task.read_text(encoding="utf-8"))
    print(json.dumps(predict_v6.predict(inference_task(task), args.all_candidates), indent=2))


if __name__ == "__main__":
    main()
