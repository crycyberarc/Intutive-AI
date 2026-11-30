# Frozen v0.6 inference source

The 20 Python files here are the static import closure of `predict_v6.py`. The verifier walks local imports and checks every file against its original archived SHA-256. The original benchmark snapshot also contained five inactive utilities outside this closure. All 25 original hashes were verified locally during release preparation.

`predict_v6.py` calls the inherited `predict_v5` controller with recursion disabled, then adds six conditional inference stages. Its inherited dependencies include `search.py`, which the controller imports at startup, and `rewrite.py`, which `higher.py` imports. Use `run.py` at the repository root to solve a task with v0.6.
