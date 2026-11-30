"""Install the bundled ARC-AGI-1 task files without changing their bytes."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent


def task_inventory():
    partitions = json.loads((DATA / "splits.json").read_text())["partitions"]
    hashes = json.loads((DATA / "task_sha256.json").read_text())
    assert [len(partitions[p]) for p in ("training", "validation", "audit", "evaluation")] == [
        280, 80, 40, 400
    ]
    paths = {
        f"{'evaluation' if partition == 'evaluation' else 'training'}/{task}.json":
        DATA / partition / f"{task}.json"
        for partition, tasks in partitions.items()
        for task in tasks
    }
    assert len(paths) == 800 and paths.keys() == hashes.keys()
    return paths, hashes


def install_tasks():
    paths, hashes = task_inventory()
    with ZipFile(DATA / "arc-agi-1-tasks.zip") as archive:
        assert len(archive.namelist()) == 800 and set(archive.namelist()) == set(paths)
        for name, target in paths.items():
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != hashes[name]:
                raise ValueError(f"Corrupt archived task: {name}")
            target.parent.mkdir(exist_ok=True)
            if target.exists() and target.read_bytes() != raw:
                raise ValueError(f"Existing task differs from the bundled original: {target}")
            if not target.exists():
                target.write_bytes(raw)
    return paths


if __name__ == "__main__":
    print(f"Verified and installed {len(install_tasks())} byte-identical ARC task files.")
