# Intutive AI

**Frozen model** · cognoARC-FAM v0.6

**Method** · Task-adaptive fuzzy-symbolic machine learning with constraint-guided mathematical program induction

Intutive AI infers a mathematical transformation from a few demonstrated input–output grids. It searches for candidate programs, fits task-specific rules, and uses the surviving programs to predict new grids. It has zero permanent trainable neural weights. Its learning comes from fitting mathematical rules and small task-specific estimators to the demonstrations.

## How a fuzzy rule is discovered

| Concept | Question the solver asks |
|---|---|
| **Abstraction** | What mathematical property should I examine? For example, how much foreground surrounds each pixel? |
| **Fuzzy field** | How strongly does each pixel exhibit that property? A Gaussian field gives higher values where more nearby pixels are foreground. |
| **Mask** | Which pixels should I select? Apply a fitted threshold to turn the field into a yes-or-no selection. |
| **Transformation** | What should I do with the selected pixels? For example, paint them azure and leave the other pixels alone. |

The solver tries combinations of abstractions and transformations, fits thresholds and rules to the demonstrations, and rejects programs that fail exact reconstruction. It ranks the available surviving predictions using manually designed complexity costs. Other branches infer objects, geometry, relations, logical predicates and functions that generate colours. The [inference guide](math/docs/03_V06_INFERENCE_AND_LEARNING.md) explains the 18-stage cascade and its early exits.

### Mathematical inventory

| Quantity | Count |
|---|---:|
| Field families | 44 |
| Colour interpretations | 14 |
| Spatial scales | 5 |
| Standard thresholds | 17 |
| Membership polarities | 2 |
| Parameterized fuzzy configurations | 104,720 |
| Object definitions (partition configurations) | 42 |
| Functional colour-generator configurations in the registry | 57 |
| Primitive expressions | 7,609 |
| Inference stages | 18 |

**14 × 44 × 5 × 17 × 2 = 104,720.** Each configuration combines a colour interpretation, a field family, a spatial scale, a threshold and a polarity. The configurations reuse the same 44 implemented mathematical families. Generate the full field catalog with `python math/build_registry.py --output generated-registry`. The [field atlas](math/docs/01_MATHEMATICAL_FIELD_ATLAS.md), [primitive grammar](math/docs/02_PRIMITIVES_AND_COMPOSITION.md), [complexity formulas](math/COMPLEXITY_COSTS.md) and [registry guide](math/docs/05_SOURCE_AND_REGISTRY_GUIDE.md) document their definitions.

### Analytical threshold fitting

For a fixed field and a mask that selects `field ≥ threshold`, let **L** be the maximum field value among forbidden pixels and **U** the minimum field value among required pixels. Including every required pixel and excluding every forbidden pixel imposes **L < threshold ≤ U**.

Each demonstration supplies its own interval. The common interval uses the largest lower bound and the smallest upper bound. The solver discards incompatible fields and checks feasible thresholds. For the Gaussian example, no standard threshold falls inside the interval, so the solver uses the midpoint. With a fixed precomputed field, bound calculation requires **O(N)** work for **N** pixels, compared with **O(KN)** when naively testing **K** thresholds. The bound applies to threshold fitting for one field.

## Worked examples

The [three worked examples](examples/README.md) show actual intermediate arrays and frozen candidate outputs.

| ARC task | Discovered rule | Complexity |
|---|---|---:|
| `e88171ec` | Threshold a Gaussian foreground field at 0.8884139487790005 and paint the selected pixels azure. | 5.90 |
| `21f83797` | Paint the interior of the box around the red input pixels blue. Paint rows or columns with foreground count one red. | 8.25 |
| `c7d4e6ad` | Select grey cells and assign each the first foreground colour in its row. | 8.05 |

## Archived ARC-AGI-1 public results

| Metric | Result |
|---|---:|
| Overall top-one task accuracy | 73/400 · 18.25% |
| Overall top-two task accuracy | 79/400 · 19.75% |
| Oracle task accuracy | 81/400 · 20.25% |
| Individual-grid top-two accuracy | 83/419 · 19.81% |
| Non-fallback tasks | 109 |
| Top-two accuracy conditional on non-fallback | 79/109 · 72.48% |
| Identity fallback-only tasks | 291 |
| Non-fallback tasks with no correct candidate | 28 |
| Ranking failures (correct candidate below top two) | 2 |
| Candidate selection efficiency | 79/81 · 97.53% |
| Mean process CPU time per puzzle | 3.405 s |
| Peak worker resident memory | 223.8 MiB |
| Permanent trainable neural parameters | 0 |

A task counts as solved when one candidate exactly matches all of its query grids. Top-one checks the first candidate, top-two checks the first two, and oracle checks every candidate the cascade actually returned. Individual-grid accuracy scores each query grid separately. Selection efficiency is top-two successes divided by oracle successes. The 291 identity-only tasks account for most misses, making candidate generation the dominant observed bottleneck.

See the [archived records](results/archived/public_v06/) for predictions, scores, timing and provenance. The [fresh 400-task reproduction](results/reproduction.json) records a separate full run of these frozen sources. Peak RSS is per worker. The archived wall time was 349.23 s with four workers.

## Reproduce locally

From the repository root, use Python 3.12 or 3.13. The commands below use a POSIX shell.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python data/setup.py
python verify.py
```

Solve one task, then reconstruct the three examples and compare fresh candidate lists with the archived predictions.

```sh
python run.py data/evaluation/e88171ec.json
python model/trace_examples.py --rerun
```

Run the complete public benchmark.

```sh
python model/benchmark.py --split evaluation --workers 4
```

The runner passes only demonstrations and query inputs to inference. Scoring happens after prediction. It writes a timestamped directory under `results/fresh/`. In its `results.json`, `top1`, `top2` and `oracle` are task counts out of `tasks`. Divide `grid_top2` by `query_grids` for individual-grid performance. `cpu.mean` measures mean process CPU seconds per task, `wall_seconds` is concurrent prediction wall time, and `peak_worker_rss_mib` is the maximum single-worker RSS. Check `errors` before interpreting the scores.

## Research scope

The solver conducts bounded mathematical program search with engineered priors and hand-designed complexity costs. The release contains all 20 Python modules in the frozen v0.6 import closure. Their bytes match the original 25-file benchmark snapshot. The other five files were inactive experimental entrypoints and offline utilities.

Public ARC evaluation tasks informed previous development. The archived result and any fresh rerun on that split are exploratory. This project evaluates ARC task solving and makes no general-AGI claim. Controlled ablations on independent evaluation tasks are needed to establish the contribution of fuzzy fields apart from the object, logical and other branches.

The bundled ARC-AGI-1 data are distributed under Apache License 2.0. See [dataset provenance and attribution](data/README.md). The authors have assigned no open-source license to the original solver in this release.
