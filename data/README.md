# ARC-AGI-1 task data

The 800 JSON tasks in `arc-agi-1-tasks.zip` come from François Chollet's [ARC-AGI-1 repository](https://github.com/fchollet/ARC-AGI) under [Apache License 2.0](ARC_DATA_LICENSE). They were verified byte for byte against [upstream snapshot 3990304](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data) and the archived benchmark's original upstream archive. The bundle contains only task files. The [upstream README](ARC_DATA_README.md) accompanies the dataset.

Run `python data/setup.py` from the repository root to check every file against [the SHA-256 inventory](task_sha256.json) and install the task directories offline. The release splits the 400 upstream training tasks into development (280), validation (80) and audit (40). The 400 upstream public evaluation tasks stay together. Split membership is fixed in [splits.json](splits.json).
