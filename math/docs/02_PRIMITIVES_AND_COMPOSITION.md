# Primitive operators, typed abstractions and composition

## 1. The actual representation system

The solver has a de facto typed architecture, not a single formally implemented typed DSL. `Grid`/`Scene` are containers that cache several alternate views of the same grid. The following types describe the actual code interfaces:

| Type | Carrier | Typical producer / consumer |
|---|---|---|
| Grid | integer H×W array | task input, output, crop, D4, tensor, palette LUT |
| Seed / mask | Boolean H×W array | colour roles, fields, object selections, set algebra |
| Field | scalar H×W array | distances, morphology, DCT, statistics |
| Object collection | list of Boolean masks | connected-component partition, colour grouping |
| Object record | mask, box, local patch, dominant colour | frame pairing, local rewrite |
| Relation | predicate over two objects / coordinates | proximity, alignment, matching |
| Label field | integer H×W class labels | graph components, stripes, lattice |
| Region collection | ordered panels/blocks/objects | region quotient, symbolic maps |
| Scalar / descriptor | real, integer or tuple | area, count, signature, coordinate, palette |
| Learned rule | table, threshold, tree, conjunction list | per-task fit from support pairs |
| Candidate | one list of predicted grids plus name, cost, votes, features | deduplication and top-two selection |

Composition is constrained by data types and validity checks (grid dimensions 1–30, colour values 0–9 in later stages). Not every conceivable type-to-type composition is supported. Source functions include helpers, not only operators.

## 2. Object formation: 42 alternative partitions

`compose.PARTS` = thirteen roles (`fg`,`rare`,`common`, and ten literal colours) × three configurations (4-connected, 8-connected, 4-connected after one dilation) plus (`colors`,4,0), (`colors`,8,0), (`color_groups`,4,0). `colors` labels each foreground colour separately. `color_groups` treats all pixels of a given foreground colour as one object even if disconnected. Dilation-assisted grouping uses the dilated connected components but intersects with the original mask, so bridges influence grouping without adding pixels to the returned object. Empty roles return no objects. Some definitions are identical on a given input. See `registry/object_partitions.csv`.

## 3. Object descriptor dictionary: 20 properties

| Property | Definition used in compose.Scene.properties |
|---|---|
| area | Number of pixels in object |
| height, width | Tight bounding-box extents |
| density | Occupied fraction of bounding box |
| holes | Number of filled-hole pixels, not number of holes |
| perimeter | Number of inner-boundary pixels |
| sym_h, sym_v | Fraction of local mask cells unchanged by respective reflection |
| top, left | Inclusive bounding-box start coordinates |
| bottom, right | Exclusive bounding-box end coordinates |
| center | Euclidean distance of object centroid from grid centre |
| degree | Number of other centroids at Manhattan distance ≤3 |
| nearest | Minimum centroid Manhattan distance (0 for singleton) |
| shape_freq | Frequency of exact bounding-box mask signature |
| color_freq | Frequency of identical colour-set tuple among objects |
| row_degree, col_degree | Number of other objects whose row/column bounding intervals overlap |
| color_count | Number of distinct colours of object |

45 selectors: all; min/max for each of the 20 properties (ties retain all); positive holes; degree zero; horizontal symmetry one; vertical symmetry one. Selection returns indices, not a fitted distribution. Some downstream programs require exactly one selected object.

## 4. Object-to-mask transformations

`compose.obj_transform` implements ten transformations (and `Scene.get` handles identity): bounding box; bounding-box outline; fill holes; holes only; inner boundary; dilation; horizontal/vertical reflection in bounding box; 180° rotation; rounded centroid point. `Scene.get` unions transformed masks of selected objects. This is a generic object-map and reduce operation: M = ∪_{i∈selected} T(O_i).

## 5. Pair relations

`compose.Scene.get` tests seven relation IDs on pairs: same centroid row, same column, aligned (row OR column), diagonal (equal absolute offsets), equal area, near (Manhattan centroid distance ≤3), all. Rendering is one of selected objects, combined box or discretized centroid line (background pixels only in this branch). Pair enumeration is capped at 35 objects. `structural.connect` has additional same-colour, axis, same-colour axis, diagonal and different-colour relations, with first/last/split/fixed colour painting along line segments. These are simple graph-like relations, not general graph isomorphism algorithms.

The explicit v0.2 expression bank is exactly 7,609 tuples: 574 positive-polarity field masks, 6,930 object expressions and 105 relation expressions. These are disjoint syntactic buckets within the bank, but not semantically unique on arbitrary inputs. The full expressions and their static costs are exported in `registry/primitive_expressions_7609.csv`.

The binary composer constructs intersection, union, XOR and directed set difference. It compresses Boolean masks to bitsets, checks feasibility using bit operations, retains one low-cost representative per first-support mask, and considers at most 80 relevant masks for pairs. This pruning can discard expressions that agree on the first support but diverge on later supports or queries.

## 6. Grid-valued primitives

| Family | Operators | Implementation |
|---|---|---|
| D4 | identity, rotations 90/180/270, horizontal/vertical reflection, transpose, anti-diagonal transpose | base.basic codes 0–7 |
| Scale / tile | repeated rows/columns, tiled grids, integral subsampling, mirror expansion, Kronecker-style masked repeat/tile | base.basic, structural.expansion, general.tensor |
| Compress | collapse consecutive identical rows/columns; remove blank rows/cols; crop foreground | structural.expansion |
| Palette transduction | fit one deterministic input-colour→output-colour lookup; unseen colours default to identity | base.solve, advanced.fit_palette, learned.solve |
| Panels | split by equal divisions, regular separators, solid-colour separators; select min/max occupancy, overlay in either order, logical combinations, compare pixel values | structural.panels/panelop |
| Symmetry completion | copy known values into cells of missing role using one or several D4 operations | structural.symfill |
| Periodic fill/crop | infer period along an axis from agreement of observed entries; fill missing cells or crop period | structural.period |
| Object transforms | stamp or move, gravity until collision/boundary, reflect/rotate patch, bounding-box fill/outline, matching-template completion, directional rays, property-conditioned recolour | structural.obj |
| Nearest colour | nearest foreground via distance-transform indices and bounded fill radius | structural.nearest |
| Stripe dynamics | fill row/column, span first-to-last, extend endpoints, pack to either edge, fill between equal-colour markers | structural.stripes |
| Histogram & aggregation | role counts, sorted counts, bar chart, packed colours, ordered object colour/size vectors or packed object patches | advanced.apply |

`structural.solve` uses output shape and object-count gates to limit expensive operators. The numerical code treats ARC colours as categorical except explicit count/lookup encodings; a colour index is not a physical intensity.

## 7. Generalized composition engines

### 7.1 Typed grid programs (`advanced.grid_ops`, `advanced.apply`, `advanced.solve`)

Enumerate a constrained bank of crop, panel selection, object selection, D4, expansion, stripe, histogram and aggregation operators. Verify direct programs and palette LUTs. Retain up to ten first-stage grid candidates based on target dimension discrepancy, deduplicate their support outputs, and test a second operator. Output-colour mappings are inferred jointly across demonstrations. This is bounded length-two program search, not arbitrary recursion.

### 7.2 Multi-panel categorical maps (`learned.tileparts`, `learned.select_tile`, `learned.solve`)

A panel index may be treated as a categorical source. Encode each aligned pixel tuple as a base-2 number for foreground membership, or base-10 number for raw colours, and learn a deterministic map from code to output colour (up to 16 table entries; at most four panels for this branch). Separate panel-selection rules use location, rarity, number of colours and foreground mass, followed by D4 and palette map.

### 7.3 Regional quotients (`general.signature`, `general.regions`, `general.choose`)

Represent a region by a signature: exact shape+bytes; shape+foreground mask; first-occurrence palette canonicalization; minimum mask signature over D4; or shape+sorted colour-frequency multiset. Equality of signatures defines an equivalence relation. Regions may be panels, fixed blocks or full/isolated/interior object patches. Select rare/common classes, smallest/largest area or colour diversity, apply D4 and fit palette. This is a quotient-like computation, not general category theory.

### 7.4 Tensor products (`general.tensor`, `higher.solve`)

Create R by repeating each pixel and T by tiling the whole grid. Combine using R as a mask for T, T as a mask for R, XOR of foreground, equality or difference. Scaling may depend on palette size, foreground count or per-colour counts. Higher-stage tensor templates learn consistent small patches indexed by input colour roles and output scaling. Block templates are fitted from demonstrations, not persistent weights.

### 7.5 Relative geometry (`algebra.solve`, `general.object_mask`, `morphisms.render`)

A bounding-box frame (u,U,j,J) yields relative offsets, width/height-scaled translations, reflection across box sides, projected boundary pixels, outline at a given metric distance, and corner markers. `algebra.solve` crops with small independent boundary offsets and optional D4/palette transform. Transport moves, stamps or isolates selected roles along eight directions. Frame mapping chooses nonoverlapping destination objects by nearest, row, column, largest, shape or colour preference, then aligns transformed source patches to destination centre, corners or adjacent sides. The renderer supports identity, integer fit and doubling, but the frozen frame search fixes orientation to 0, scale to identity and original colours. This is greedy correspondence, not general optimal transport.

### 7.6 Dimension and coordinate algebra (`algebra.dim_bank`, `relations.dimension`, `relations.coord_bank`)

Candidate output dimensions are functions of input height/width, palette sizes, role area, bounding-box size, component counts (4/8), connected hole counts, occupied rows/columns or constants. `algebra.solve` tests m·q(X)+o for m∈{1,2,3}, o∈{−1,0,1}, chiefly to generate constant-colour grids. `relations.dims` tests input-derived dimensions with offsets −2…2 and a constant. `coord_bank` generates row/column coordinates, reverse coordinates, sum/difference, distance to edge/corner, diagonal distances, max/min, row/column reflection distances, moduli 2–6 and Boolean diagonal, boundary, triangular predicates. A deterministic lookup maps coordinate classes to output colours. These are finite expression grammars, not general symbolic algebra solvers.

### Symbolic block substitution (`morphisms.patch_classes`, `morphisms.solve`)

When support outputs share integral expansion factors, learn a deterministic output patch for each input pixel class: literal colour, foreground, colour+coordinate parity, colour+same-colour degree, or colour+component size. Reject conflicting patch mappings or unknown query classes, cap tables at 12 keys. This branch executes at the beginning of the default `frames` call, despite its separate `symbols` stage option.

### 7.7 Graph and lattice reconstruction (`relations.graph_labels`, `graph_render`, `lattice`, `reflect_about`)

Equivalence labels arise from connected components, complement components, axis segments, stripes with equal dominant colour, or nearest seed row/column. Propagate a source colour inside a class or to its projection, span, boundary, holes or non-source pixels. Infer a reflection axis from min/max/mid seed positions. For a 2-D periodic lattice, map coordinate (i,j) to (i mod a,j mod b); observed unmasked values must agree within each class and every target class must be known. Test periods ordered by increasing cell area and select first feasible period. This is bounded lattice inference, not Fourier-only reconstruction.

### 7.8 Sparse geometric cover (`general.mask_atoms`, `general.solve` stage cover)

Generate seed, shift, ray and object-relative masks. On support grids retain masks that only paint permissible target-colour cells. Choose masks greedily by newly covered required pixels relative to cost; verify final joint rendering and reject incompatible query overlaps. This approximates weighted set cover; no claim of exact minimum solution. `multicolor.solve` independently fits fields/object predicates for 2–5 changed colours; considers up to three candidates per colour and rejects contradictory writes.

## 8. Task-local statistical learning

- `learned.feats` + `learned.solve`: decision trees on local coordinates, parity, mirror colours, neighbours, role membership, local density/counts, holes, distances and optionally object features. Depth 1–5, Gini/entropy, min leaf 2, exact reconstruction of support pixels, leave-one-demo-out test permitting at most one failure when there are at least two demonstrations (single demonstration is not tested). No persistent weights.
- `higher.object_features` + `higher.solve`: local mask/box coordinates, component properties, relative geometry and selected advanced fields. Trees depth 2–6, min leaf 2, exact support fit and analogous held-out checks. Learned trees are local to each puzzle.
- Historical learned global rankers were tested but frozen v0.6 uses only hand-set complexity scores. No persistent ranking coefficients are loaded.

The next atlas covers the six v0.6 stages. The original source and full AST indices are included to make every option, loop and branch discoverable, including experiments not enabled by default.
