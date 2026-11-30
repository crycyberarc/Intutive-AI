# How the finalized v0.6 model actually reasons

## 1. Formal task and objective

For one task, let D={(X_i,Y_i)} be the provided demonstrations and Q=(X*_1,…,X*_m) the query inputs. The solver generates a bounded collection of transformations T from its hand-engineered and task-fitted grammar. A typical accepted transformation satisfies T(X_i)=Y_i for every demonstration. Predictions are the tuple (T(X*_1),…,T(X*_m)). Not all code paths perform a separate explicit render-and-compare check: some learn deterministic mappings that imply support consistency; the identity fallback is deliberately unverified. The solver does not solve a global optimization over the entire grammar.

Candidates are ordered by manually assigned costs, which approximate preference for shorter/simpler programs. Costs are not calibrated probabilities or rigorous universal-code lengths. `votes` records some duplicate-output support counts, but v0.6 sorts by cost, not votes. The problem is underdetermined: many distinct support-consistent programs can produce different queries. Exact demonstration fit is a filter, not proof of the intended rule.

## 2. Exact inference order

Entry point: `frozen_model/predict_v6.py:predict(task, all_candidates=False)`.

```
support = task['train']
queries = [p['input'] for p in task['test']]
rows = predict_v5.predict(task, recursive=False, all_candidates=True)
for stage in [stencil, context, logic, template, region, functional]:
    if any(row.name != 'fallback' for row in rows): break
    rows = solve_stage(support, queries, rows)
rows = stable_sort_by_cost(rows)
return rows if all_candidates else rows[:2]
```

The `predict_v5` path runs `base` → `compose` → `structural` → `learned` → `advanced` → `higher` → `multicolor` → `algebra` → `general:quotient` → `general:cover` → `morphisms:frames` → `relations:relations`. Their outputs are merged by query prediction bytes and shape. The depth-three `search` branch is disabled. Many inherited stages run even when prior candidates exist. The six v0.6 stages run only until a non-fallback candidate appears, regardless of whether that candidate will be correct. Thus a wrong early candidate can prevent later, potentially correct reasoning. This is a deliberate compute/coverage tradeoff, not oracle routing.

The base model always proposes the identity fallback (cost 10), though a lower-cost equivalent prediction can replace its description. A task solved by identity may therefore have no separate fallback-labelled row. Equivalent program outputs are deduplicated per task. The entrypoint may return one rather than two distinct predictions; benchmark scoring uses up to two. Candidate descriptions are often incomplete: for example a stencil description logs table size but not the fitted table; local tree descriptions omit split thresholds. To reproduce the reasoning, rerun the frozen solver on the same support inputs.

## 3. Six new inference stages

### A. Object-centred stencil induction — `stencil.py`, stage `stencil`

1. Build an object partition and object records (mask, bounding box, local patch, dominant colour).
2. Compute every changed support pixel and assign it to its nearest object according to box distance, centre Manhattan distance, or mask Manhattan distance. Ties use array order.
3. Encode changes in local coordinates relative to upper-left box corner or integer centre. A change is (Δrow,Δcol,colour code). The colour code can be literal, background, source dominant or an object-local palette index.
4. Choose object descriptor: shape, exact patch, canonical palette patch, box size+area, or colour+box shape. Fit one table mapping descriptor to a consistent set of relative changes across all support pairs.
5. Reject inconsistent tables, more than 24 descriptors, more than 180 total patch instructions, or nonempty rewrite patterns seen in fewer than two demonstrations. The object count must be within bounds. Replay on support exactly.
6. For query objects, find the descriptor and apply its stencil at the appropriate anchor; unknown keys do nothing. Out-of-bounds offsets are skipped and conflicting writes invalidate the query.

Cost = 7.8 + 0.03 × total patch instructions + 0.1 × table entries. This is a local learned rewriting system, not training a global network. Repeated evidence is not identical to a complete leave-one-demonstration-out experiment.

### B. Context-conditioned painting — `stencil.py`, stage `context`

`induction.local_masks` provides 15 local masks: inside, erode, hole, box, border, center, diagonal, antidiagonal, cross, mask, empty, corners, hstripe, vstripe and checker. `object_context` constructs object properties, ranks and min/max flags plus dominant colour, area parity and aspect sign. Fit a mapping from one or two context properties to a literal or relative paint value (or no change). Require a consistent table, at most 15 entries, repeated support for nontrivial rules, exact reconstructed demonstrations. Query unknown context is a no-op. Cost = 7.2 + .3 × number of context features + .07 × table entries. The stage added training solutions but no new public successes in the observed v0.6 comparison.

### C. Sparse logical program synthesis — `logic.py`

Use 475 feature keys on the reference grid (catalog in `registry/logical_feature_keys.csv`). The feature bank comprises colour and frequency rank; absolute/reverse/parity coordinates and edge distances; neighbour colours/equalities; role membership, directional visibility, counts, distances and holes; and object-local descriptors, ranks, coordinates, depth, symmetry and centres for several partitions and mask/box modes.

For each changed output colour c, define required pixels P_c={X≠Y, Y=c} and forbidden pixels N_c={Y≠c} across all support grids. A logical atom is a comparison f(p)=t, f(p)≥t or f(p)≤t. Threshold candidates are unique feature values (quantile reduction to at most 17 when the number of unique values exceeds 32); binary features use equality. Encode truth sets as Python integer bitsets.

A conjunction is pure when its intersection with N_c is empty and it covers some P_c in at least two distinct demonstrations. Retain pure atoms, selected pairs and triples. The bounded pool ranks atoms by coverage/(1+α·contradictions)^0.65 under four α choices, retaining up to 85 per ranking. For triples the code bounds the pair and atom lists (70,160). Greedily cover required pixels with a disjunction of pure conjunctions. For each colour, at most five clauses and 12 literals in total are allowed; the full rendered support is checked exactly and conflicting query writes rejected.

This amounts to synthesizing a small disjunctive-normal-form classifier over structural features rather than fitting a dense network. The search is heuristic and does not guarantee finding all valid formulae. Cost = 7.5 + .25 × total literals across all output colours.

### D. Relational template transfer — `induction.py`, stage `template`

Select exactly one source object using a partition and selector; choose a set of destination anchor objects using another partition; transform the source patch by D4; stamp it above/below/left/right/centred (combinations of axis alignment) relative to each nonoverlapping anchor. The frozen template search uses five alignments (centre, above, below, left, right), keep/erase source, and original colour, target colour or remove-anchor style. The renderer also supports starting blank, but this option is not enumerated in this stage. The frozen template branch does not request palette fitting. Source and destination roles are rediscovered per query. This is a bounded object correspondence and reuse mechanism. The same induction module contains experimental local transforms, line automata and aggregation, but these are not selected by the frozen v0.6 cascade.

### E. Hierarchical region symbolism — `region.py`

Partition each axis by equal splits, fixed cell widths, separator lines of a given colour, regular one-cell separators, or no split. Retain partition specifications that match the demonstrated output dimensions. Convert each subgrid to a descriptor vector: occupancy, size, palette and dominant/rare colour, component counts, connected hole count, symmetry, central/corner colour, parity, literal colour counts/presence, shape/palette frequency and position, plus relative ranks/extrema. The reference region feature schema has 58 keys.

Learn a categorical map from one property or pairs of selected core properties to one output colour per region. Reject conflicting values, more than 12 table entries, and keys not observed in two distinct demonstrations; reject unseen query keys. Alternatively infer a one-dimensional threshold on a region statistic for binary output colours; require both sides in each demonstration. This turns a grid into a higher-level grid of region symbols. Costs: 6.5 + .3×number of properties + .07×table entries, or 6.8 for the threshold variant.

### F. Functional abstraction discovery — `functional.py`

Generalize a fixed-colour rule into a rule that selects a colour-valued function G(p). The generator bank contains 57 keys: ten literal colours, three semantic colour roles, 24 directional shifts (8 directions × 3 distances), eight nearest-visible rays, three reflections, transpose (square only), two metric nearest-foreground maps, and six row/column first/last/dominant-foreground maps. Invalid sites carry sentinel 10, which cannot be written to a valid output. See `registry/functional_generator_keys.csv`.

For each generator, P_G={X≠Y and G=Y}, N_G={G≠Y}. Find logical predicates A using the same structural feature bank such that A∩N_G=∅, A∩P_G covers required changed cells and has evidence from ≥2 demonstrations. Include all surviving literal generators and at most 16 nonliteral generators ranked by coverage; choose one- or two-atom predicates through bounded pools (top 60 per scoring regime). Accept up to six clauses and 12 atoms total across the final set. Greedy cover must cover every changed cell. Replay on each support and reject contradictions, invalid colours and query overlaps.

```
Y(p) = G_j(X,p) if clause A_j(X,p) holds; otherwise X(p).
```

If multiple rules write the same cell, they must agree. Cost = 7.7 + .25×total literals + .1×number of clauses. This is the key shift from predicting where to paint to inducing both where and what to compute.

## 4. Regularization and computational controls

- Structural priors: role-relative instead of only fixed colours, object frames, finite transformation grammar, shared rules across support examples.
- Task-local learning only: threshold intervals, finite tables, shallow trees, sparse predicates and relative stencils. No learned weights survive a puzzle.
- Exact reconstruction gates, multi-demonstration evidence, explicit depth/size budgets, and heuristic complexity costs prevent many forms of overfitting. Some learned branches use partial held-out demonstration checks; others use repeated support only.
- Caching scene fields, masks, partitions, descriptors; deduplicating output signatures; bitwise truth-set computations; dimension and palette pruning; capped pools; conditional v0.6 cascade.
- Fallback is identity, not a learned error-recovery system. No global theorem guarantees completeness or perfect generalization.

The model's 104,720 implicit field configurations are not a count of trainable parameters, executable programs searched per puzzle, or all possible program expressions. There is no single finite number of instantiated task-fitted programs because thresholds, tables and program combinations vary by task. The export inventories finite static catalogs exactly and preserves observed candidate names, not every rejected intermediate program.
