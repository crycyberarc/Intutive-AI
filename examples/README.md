# Worked examples

These panels reconstruct the accepted rules using the frozen field, feature and generator implementations. They show the first unseen input for each task. [Reconstructed arrays](reconstructed_arrays.json) also include demonstrations, exact values, fitted bounds and reference outputs used for scoring. Run `python model/trace_examples.py --rerun` from the repository root to regenerate the arrays in memory and compare the complete fresh candidate lists with the archive.

## Gaussian fuzzy inference · e88171ec

![Input, foreground seed, Gaussian membership, selected mask and predicted output](gaussian.png)

The most common colour supplies the background. The seed is one on foreground pixels. The scale-2 Gaussian field uses σ = 1 and zero padding. Darker brown indicates stronger membership, and teal indicates selected pixels.

| Demonstration | Required pixels | Largest forbidden value | Smallest required value |
|---|---:|---:|---:|
| 1 | 12 | 0.8881527768721684 | 0.8886751206858325 |
| 2 | 4 | 0.852817188557817 | 0.9320694427865663 |
| 3 | 8 | 0.8470277179939245 | 0.9152901271688677 |

The common interval is **(0.8881527768721684, 0.8886751206858325]**. It contains none of the 17 catalogue thresholds, so the solver fits the midpoint **0.8884139487790005**. It paints azure (8) wherever the field reaches the threshold. Complexity is **5.90**, from 5.6 + 0.15 × 2.

## Sparse logical synthesis · 21f83797

![Input, box distance, row and column counts, predicates and predicted grid](logic.png)

For each pixel the solver computes the foreground count in its row (R) and its column (C). It also computes edge distance E inside the bounding box of an input colour group, with −1 outside. In this task, the red input pixels form that group. The figure shows the feature values and the masks from the accepted predicates.

It tests comparisons as candidate predicates. Bounded conjunction search can combine literals within a clause, and the coverage procedure can combine clauses with OR. In this task, all accepted clauses contain one literal. The solver paints blue (1) where E ≥ 1 and red (2) where R = 1 or C = 1. The two colour selections do not conflict. Complexity is **8.25**, from 7.5 + 0.25 × 3.

## Functional abstraction discovery · c7d4e6ad

![Input, grey selection predicate, row-first colour generator and predicted output](functional.png)

The predicate checks whether the input colour is grey (5). The generator takes the first non-background colour in a row and broadcasts it across the row. A row with no foreground produces an invalid sentinel, shown in light grey in the generator panel. The solver evaluates predicate–generator pairs by asking whether the selected cells explain the demonstrated changes and whether every generated write agrees with the target. It writes generator values on grey cells and preserves other input cells. Complexity is **8.05**, from 7.7 + 0.25 + 0.10.
