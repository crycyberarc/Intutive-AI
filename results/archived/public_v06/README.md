# Frozen public benchmark records

These files come from the original 400-task ARC-AGI-1 public run. The evaluation labels were used for scoring after candidate generation. Prior development consulted public evaluation tasks, so these are exploratory reproducibility records.

- `predictions.jsonl` holds the unscored predictions. `records.json` adds exact-match flags and task outcomes.
- `results.json` holds the original score summary and hashes for the 25-file benchmark snapshot. The public inference closure ships 20 of those files.
- `timing_and_coverage.json` preserves the timing, hardware and coverage fields from the original analysis.

The archived result was 73/400 top-one, 79/400 top-two and 81/400 oracle, with 83/419 at top-two on individual query grids. The archived four-worker run measured 349.23 s elapsed, 3.405 process CPU-s per task on average and 223.8 MiB peak RSS for a single worker. See the [repository README](../../../README.md) for current commands and scoring definitions.
