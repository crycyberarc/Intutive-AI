# Complexity cost in the frozen solver

The cost is an engineered scalar prior over program families. It is not an estimated runtime, a neural loss, a count of bits or a proven minimum-description length. All demonstrated outputs must match exactly before an accepted program is ranked. The fallback does not require this consistency. The formulas are manually authored, not learned by a global optimizer; costs were part of development on ARC training and validation data in earlier versions. Frozen v0.6 sorts surviving distinct predictions by `cost` in ascending order (stable order on ties).

| Source | Implemented formula | Meaning |
|---|---|---|
| `base.py:solve` | `0.5` | direct basic grid transform |
| `base.py:solve` | `1.5 + 0.1 * number_of_changed_palette_entries` | basic transform plus a consistent palette map |
| `base.py:solve` | `2 + 0.5*(field != seed) + 0.25*polarity + 0.3*is_literal_colour + 0.15*(scale-1) + 0.2*(action in {crop_keep,binary})` | field-based rule |
| `compose.py:cost` | `2.5 + 0.3*is_literal_colour` | field atom in compositional search |
| `compose.py:cost` | `2.5 + 0.3*is_literal_colour + 0.4*(merge>0) + 0.5*(selector != all) + 0.5*(transform != id)` | object atom |
| `compose.py:cost` | `4.5` | relational atom |
| `compose.py:cost` | `0.7 + cost(left) + cost(right)` | binary composition (additional render costs may apply in solve) |
| `advanced.py:solve` | `5.6 + 0.15*scale + 0.2*polarity` | advanced-field candidate |
| `learned.py:solve` | `6 + 0.18*tree.node_count` | fitted shallow decision tree |
| `logic.py:solve` | `7.5 + 0.25*total_literals` | sparse Boolean program |
| `functional.py:solve` | `7.7 + 0.25*total_literals + 0.1*number_of_rules` | conditional colour-valued functions |
| `functional.py:solve` inner coverage | `1 + 0.5*clause_literals + 0.15*is_literal_generator` | greedy clause selection cost, distinct from final candidate rank |
| `base.py:solve` | `10.0` | identity fallback |

Other stage-specific costs are embedded in the source. The original `source_static_assignments.csv` and `source_call_sites.csv` are included for a full audit. Do not invent a single universal cost formula. Deduplication is stage-dependent: base/compose may replace a duplicate by a cheaper representation; many later branches keep an existing prediction unchanged. Later v0.6 stages are invoked only if all candidates remain fallback, and therefore a cheaper later-stage rule may never be explored. The fixed prior and order are essential to reproduction.

## Worked examples from the actual public benchmark
- `e88171ec`: advanced field `(fg, gaussian, 2, 0.8884139487790005, 0, paint, 8)`: `5.6 + 0.15*2 = 5.9`. Exact reconstruction, ranked first.
- `21f83797`: 3 Boolean predicate literals: `7.5 + 0.25*3 = 8.25`.
- `c7d4e6ad`: 1 functional rule with 1 literal, row-first foreground colour gated by `colour == 5`: `7.7 + 0.25 + 0.1 = 8.05`.

These are actual ranking values, not theoretical information measures. Threshold distance from 0.5 is not part of the advanced field's cost, although it affects which catalog thresholds are tried. Our 97.53% selection efficiency is conditional on the generated pool: 79/81 oracle-reachable tasks. It is not evidence of a globally optimal ranking function.
