"""Check the frozen manifest, task data, registries and archived benchmark."""

import ast
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from math import isclose
from statistics import mean

from data.setup import install_tasks

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "archived" / "public_v06"
MODEL = ROOT / "model" / "frozen"
REGISTRY = ROOT / "math" / "registry"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sources(summary):
    hashes = summary["model_sha256"]
    manifest = load(MODEL / "sha256.json")
    assert len(hashes) == 25
    paths = {path.stem: path for path in MODEL.glob("*.py")}
    assert len(paths) == 20
    assert set(manifest) == {"requirements.txt", *(path.name for path in paths.values())}
    for name, expected in manifest.items():
        assert hashlib.sha256((MODEL / name).read_bytes()).hexdigest() == expected, name
        if name.endswith(".py"):
            assert expected == hashes[name], name

    # Walk the frozen module imports, including inherited dependencies.
    remaining = ["predict_v6"]
    reachable = set()
    archived_modules = {Path(name).stem for name in hashes}
    while remaining:
        name = remaining.pop()
        if name in reachable:
            continue
        reachable.add(name)
        source = ast.parse(paths[name].read_text(encoding="utf-8"))
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                remaining.extend(alias.name for alias in node.names if alias.name in archived_modules)
            elif isinstance(node, ast.ImportFrom) and node.module in archived_modules:
                remaining.append(node.module)
    assert reachable == paths.keys()


def verify_scores(summary):
    records = load(ARCHIVE / "records.json")
    with (ARCHIVE / "predictions.jsonl").open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream]
    unscored = {row["task"]: row for row in predictions}
    files = {path.stem: path for path in (ROOT / "data" / "evaluation").glob("*.json")}
    assert len(predictions) == len(unscored) == len(records) == len(files) == 400
    assert {row["task"] for row in records} == unscored.keys() == files.keys()
    counts = dict(top1=0, top2=0, oracle=0, grid_top1=0, grid_top2=0, query_grids=0)
    fallback_only = nonfallback_correct = 0
    for record in records:
        task = record["task"]
        rows = record["rows"]
        target = [pair["output"] for pair in load(files[task])["test"]]
        flags = [row["pred"] == target for row in rows]
        assert flags == [row["correct"] for row in rows], task
        assert [
            {key: value for key, value in row.items() if key != "correct"}
            for row in rows
        ] == unscored[task]["rows"], task
        for key, success in zip(("top1", "top2", "oracle"), (any(flags[:1]), any(flags[:2]), any(flags))):
            assert record[key] == success, (task, key)
            counts[key] += success
        fallback = len(rows) == 1 and rows[0]["name"] == "fallback"
        assert record["fallback_only"] == fallback, task
        fallback_only += fallback
        nonfallback_correct += not fallback and any(flags[:2])
        counts["query_grids"] += len(target)
        for limit, key in ((1, "grid_top1"), (2, "grid_top2")):
            counts[key] += sum(
                any(row["pred"][index] == grid for row in rows[:limit])
                for index, grid in enumerate(target)
            )
    assert counts == dict(top1=73, top2=79, oracle=81, grid_top1=77, grid_top2=83, query_grids=419)
    assert all(summary[key] == value for key, value in counts.items())
    assert (fallback_only, nonfallback_correct) == (291, 79)
    analysis = load(ARCHIVE / "timing_and_coverage.json")
    assert 400 - fallback_only - counts["oracle"] == analysis["wrong_nonfallback"] == 28
    assert counts["oracle"] - counts["top2"] == analysis["ranking_failures"] == 2
    assert isclose(mean(record["cpu_seconds"] for record in records), analysis["cpu"]["mean"], abs_tol=1e-12)
    assert max(record["peak_rss_kib"] for record in records) / 1024 == analysis["peak_worker_rss_mib"]
    assert not summary["errors"]


def verify_registries():
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(
            [sys.executable, str(ROOT / "math" / "build_registry.py"), "--output", output],
            check=True,
        )
        field_catalog = Path(output) / "field_configurations_104720.csv"
        assert hashlib.sha256(field_catalog.read_bytes()).hexdigest() == (
            "ecca93f1100d4e6ad195c27728cfb9d7a3ca35b0fbb9eff2c5943ec79b2f3e1f"
        )
        with field_catalog.open(newline="") as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == 14 * 44 * 5 * 17 * 2
    with (REGISTRY / "primitive_expressions_7609.csv").open(newline="") as stream:
        assert len({row["expression_python_tuple"] for row in csv.DictReader(stream)}) == 7609
    counts = load(REGISTRY / "catalog_counts.json")
    assert counts["field_families"] == 44
    assert counts["object_partitions"] == 42
    assert counts["functional_generator_keys_example"] == 57


def main():
    summary = load(ARCHIVE / "results.json")
    verify_sources(summary)
    install_tasks()
    verify_scores(summary)
    verify_registries()
    print("Verified all 20 published inference-source hashes, requirements, 800 ARC tasks and the mathematical registries.")
    print("Archived evaluation verified: top-one 73/400, top-two 79/400, oracle 81/400, grid top-two 83/419.")
    print("Verified 109 non-fallback tasks, 79 correct at top-two, 291 fallback-only, 28 non-fallback tasks with no correct candidate, 2 ranking failures.")


if __name__ == "__main__":
    main()
