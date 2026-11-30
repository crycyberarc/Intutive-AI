# Source map and registry guide

All frozen files are byte-for-byte copies of the public benchmark archive. This pack adds documentation, inventory scripts and a non-destructive verifier; it does not change solver behavior.

| Source module | Main responsibility | Status in v0.6 |
|---|---|---|
| base.py | Grid/seed/field cache; basic transformations; pilot masks; fallback; old ranker/split utilities | Inference active; old ranker not used |
| compose.py | Object partitions, properties, selectors, relational/Boolean masks; primitive grammar | Active |
| structural.py | Grid, panel, dynamics, period, transport, line and palette-related helpers | Active |
| learned.py | Tile selection, panel categorical maps, shallow pixel trees, continuous fuzzy composition | Active |
| advanced.py | 24 expanded fields, threshold constraint inference, typed grid ops, palette fitting | Active |
| higher.py | Graph bridging, object-local features/trees, tensor templates and quotient panels | Active |
| multicolor.py | Separate colour masks, feasible threshold bank and conflict-free composition | Active |
| algebra.py | Dimension formula, relative crop, spatial transport | Active |
| general.py | Region equivalence, tensor compositions, sparse set cover | Active quotient and cover stages |
| morphisms.py | Object-to-object frames and symbolic substitution | Active frames stage, including symbolic substitution |
| relations.py | Graph equivalence, reflection, lattice and coordinate algebra | Active relations stage |
| stencil.py | Local object stencils and context painting | Conditional active |
| logic.py | Structural feature bank and bounded Boolean formula induction | Conditional active |
| induction.py | Template stamp plus experimental local and aggregate rules | Conditional active template; other branches disabled |
| region.py | Region descriptors and symbolic output mapping | Conditional active |
| functional.py | Colour-valued generator bank plus sparse predicates | Conditional active |
| predict_v5.py | Inherited pipeline | Active controller |
| predict_v6.py | Final pipeline, top-two cost ranking | Active entrypoint |
| search.py | Budgeted depth-three recursive grid program search | Imported, disabled |
| rewrite.py | Local rewrite helpers imported by higher.py | Inherited dependency |

The published static import closure contains 20 modules and 193 function definitions, including nested helpers. The original benchmark snapshot had 25 Python files. Static import is not dynamic reachability. The registry script generates the field catalog and mathematical inventories without reading any ARC tasks. Run `python math/build_registry.py --output generated-registry` from the repository root.

- `field_configurations_104720.csv`: generated CSV with every nominal expanded role/field/scale/threshold/polarity tuple; threshold stored as rational and floating value.
- `original_13440.csv`, `pilot_1148.csv`: original field catalog and active pilot subset.
- `primitive_expressions_7609.csv`: all exact `compose.PRIMS` Python tuples, static cost, type.
- `object_partitions.csv`, `object_selectors.csv`: full finite partition and selector banks.
- `logical_feature_keys.csv`, `functional_generator_keys.csv`, `region_feature_keys.csv`: schema keys observed on a fixed synthetic 5×5 grid, not solved ARC tasks. Counts 475/57/58 respectively; these are schema keys, not independent abstractions or weights.
- `catalog_counts.json`: exact registry counts.

Candidate descriptions in the archived benchmark are concise labels, and the frozen code and task demonstrations provide the reproducible specification. Several catalogs overlap and count different units.
