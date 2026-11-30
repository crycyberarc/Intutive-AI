# Mathematical field atlas — frozen FAM v0.6

This is a source-grounded reference, not a proposal. All 44 named field families are implemented in `frozen_model/base.py:Grid.field` (20) or `frozen_model/advanced.py:Scene.advanced` (24). Use `registry/source_function_index.csv` for line ranges. The source is authoritative for details such as boundary padding, tie-breaking and numerical precision.

## 1. Notation and generation grammar

A grid is X: Ω → {0,…,9}, Ω={0,…,H−1}×{0,…,W−1}. Let p=(i,j) be a pixel, b the most frequent colour (smallest index wins a tie), and S_r a Boolean seed mask for a role r. Foreground means X≠b, not necessarily X≠0. `rare` and `common` are the least/most frequent *present non-background* colours, or b if no foreground exists. The other roles are `bg` and the ten literal colours. Let s be a positive integer spatial scale, F_{r,f,s}(p) a scalar field, t the threshold and π∈{0,1} a polarity. The mask is

```
M(r,f,s,t,π)(p) = [ F(r,f,s)(p) ≥ t ] XOR π.
```

Here brackets indicate a 0/1 truth value. The expanded grammar is 14 × 44 × 5 × 17 × 2 = 104,720 tuples, s∈{1,2,3,4,5}, t=k/18 for k=1,…,17. This is a catalog of parameterizations, not a set of independent concepts. Some fields ignore s, some are already Boolean, and absent roles or particular grids produce equivalent or empty masks. The original catalog is 14 × 20 × 3 × 8 × 2 = 13,440, using thresholds .125,.25,.375,.5,.625,.75,.875,.99; its actively selected pilot is 1,148 tuples. The current solver retains that base pilot and also lazily searches the expanded catalog, rather than evaluating all configurations. Task-dependent fitted thresholds may fall outside the catalog's discrete set.

Let a=1_{S_r}, B(a) its tight axis-aligned bounding box; E_s and D_s are discrete erosion and dilation (default cross connectivity), Fill(a) is binary hole filling. d_2, d_1, d_∞ are Euclidean, taxicab, chessboard distances; U_s is the square uniform averaging filter of side 2s+1. N(v)=v/max(10⁻⁹,max(v)) where used by `advanced.norm`. For objectwise definitions, O is a connected component of a, A=|O|, h,w its bounding-box dimensions. Labels on background receive zero for object properties. `holes` sometimes means hole pixels and elsewhere connected hole count: do not conflate them.

## 2. Original 20 field families

| Field ID | Exact mathematical mechanism (notation above) | What it exposes |
|---|---|---|
| seed | a(p) | Direct colour/role membership. |
| near | exp(−d₂(p,S_r)/s), zero if seed empty | Soft proximity. |
| density | U_s(a), constant-zero padding | Local occupancy. |
| row | Mean of a over the row, broadcast across columns | Horizontal mass distribution. |
| col | Mean over the column, broadcast across rows | Vertical mass distribution. |
| diag | Average over sites with i−j constant | Main-diagonal occupancy. |
| anti | Average over sites with i+j constant | Anti-diagonal occupancy. |
| boundary | a AND NOT E_s(a) | Inner boundary thickness. |
| inside | Fill(a) AND NOT a | Enclosed background. |
| box | 1_{B(a)}, zero for empty seed | Rectangular envelope. |
| size | A / largest component area | Relative component mass. |
| fill | A/(hw) | Component density in its box. |
| aspect | h/(h+w) | Shape elongation. |
| touch | 1 if component box touches the grid boundary | Boundary incidence. |
| entropy | −q log₂(max(q,10⁻¹⁰)) − (1−q)log₂(max(1−q,10⁻¹⁰)), q=U_s(a) with nearest padding | Local Bernoulli uncertainty; not full multicolour entropy. |
| mirror_h | a(i,W−1−j) | Horizontal reflected seed. |
| mirror_v | a(H−1−i,j) | Vertical reflected seed. |
| rot180 | a(H−1−i,W−1−j) | Half-turn symmetry. |
| border | a(p)·d_edge(p)/max(1,max d_edge), where d_edge=min(i,j,H−1−i,W−1−j) | Relative interior position. |
| diversity | a(p)/10 times the number of present colours seen by a square max filter of side 2s+1 | Local colour richness on seed. |

For `size`, `fill`, `aspect`, `touch`, the source chooses four-connected components at s=1 and eight-connected otherwise. Original fields are cached by (r,f,s) within each Grid object; threshold masks are cached separately by the full tuple.

## 3. Additional 24 field families

| Field ID | Exact mathematical mechanism | What it exposes |
|---|---|---|
| taxicab | exp(−d₁(p,S_r)/s) | Manhattan neighbourhoods. |
| chess | exp(−d∞(p,S_r)/s) | Square neighbourhoods. |
| interior_depth | N(d₂(p, complement of zero-padded a))^(1/s), remove pad | Interior thickness. |
| gaussian | Gaussian convolution of a, σ=s/2, constant padding | Smoothed membership. |
| contrast | abs(a−U_s(a)) (SciPy uniform filter default boundary mode) | Local contrast. |
| opening | D_s(E_s(a)) via binary_opening | Remove small structures. |
| closing | E_s(D_s(a)) via binary_closing | Bridge small gaps. |
| hole_depth | N(d₂ of Fill(a) AND NOT a)^(1/s) | Depth inside enclosed regions. |
| component_rank | Fraction of component areas ≤ A | Empirical area rank. |
| eccentricity | 1−λ_min/max(λ_max,10⁻⁹), eigenvalues of centered coordinate scatter matrix | Anisotropy proxy; not classical ellipse eccentricity. |
| compactness | min(1,4πA/max(1,P)^2), P=number of inner-boundary pixels | Isoperimetric-style proxy; not continuous perimeter. |
| hole_ratio | hole pixels / max(1,filled area) | Enclosure fraction. |
| isolation | min(1, nearest centroid Euclidean distance/max(H,W)); 1 for singleton | Component isolation. |
| harmonic | v₀=a; v_{k+1}=max(a,K*v_k) for 2s steps, K four-neighbour average, zero padding | Bounded diffusion, not a solved harmonic PDE. |
| spectral | Orthonormal 2-D DCT; zero modes beyond row or col index s; inverse DCT, clip to [0,1] | Low-frequency shape reconstruction. |
| autocorr | Mean of eight zero-padded shifts of a by s along compass directions | Neighbour recurrence proxy; not conventional autocorrelation integral. |
| row_gap | Site between occupied cells of same row, excluding occupied cells | Horizontal gaps. |
| col_gap | Transpose version of row_gap | Vertical gaps. |
| ray_count | Mean of eight Boolean ray visibility masks within min(max(H,W),6s) steps | Directional visibility. |
| opposite_ray | Mean of intersections of the four opposite-direction ray pairs | Bidirectional support. |
| local_agreement | a times fraction of eight shifted colours at distance s equal to X(p); zero-filled shifts | Local colour agreement. |
| local_surprise | a·(1−U_s(a)) with constant padding | Rarity/contrast proxy, not −log probability. |
| voronoi_margin | 1/(1+exp(clip((d_a−d_b)/s,−60,60))), b here is foreground outside seed; absent alternative gets distance max(H,W) | Soft competition between seed and other foreground. |
| convex_span | OR over intersections of opposite directional visibility | Discrete span proxy, not a convex hull. |

For the five componentwise advanced fields, connectivity is four-neighbour for odd s and eight-neighbour for even s. The advanced branch returns zero for empty seeds. These distinctions are important when interpreting the mathematical names. The model does not implement persistent homology, homology groups, category-theoretic universal properties, general optimal transport or a general graph Laplacian solver merely by using related terminology.

## 4. From field to transformation

`base.render`/`compose.render` and `advanced.solve` convert membership to grid predictions. Paint: Y(p)=c on M and X(p) otherwise. Keep: Y(p)=X(p) on M and b otherwise. Binary: Y(p)=c on M and b otherwise. Crop: return X restricted to the bounding box of M, optionally mask out background before cropping and optionally apply a D4 operation. `paint_bg` restricts painting to input background.

For a desired positive set P_i and forbidden set N_i in each support pair, a non-inverted threshold must satisfy

```
lo = max_i max_{p∈N_i} F_i(p)
hi = min_i min_{p∈P_i} F_i(p)
lo < t ≤ hi.
```

This is exact separation for those constraints. Inverted masks swap positive and negative sets. The implementation uses sentinel bounds for empty sets; chooses up to two grid thresholds closest to .5, or an admissible midpoint if needed. It verifies the rendered grid against every support output. A successful support fit is necessary, not sufficient for generalization. The threshold search is incomplete because only a limited number of thresholds are chosen. Scales, fields and roles may be pruned by observed output structure.

## 5. Continuous fuzzy composition

`learned.combine` combines two clipped memberships a,b before thresholding: product ab; mean (a+b)/2; probabilistic union a+b−ab; disagreement |a−b|; implication 1−a+ab; ratio a/(a+b+10⁻⁷). In contrast, `compose.Scene.get` provides Boolean AND, OR, XOR and ordered difference after thresholding. These are different operator spaces. The fuzzy branch deduplicates first-support fields, ranks them by mean separation of target/non-target pixels, retains at most 24 fields, tests pairs, polarities and exact support threshold intervals.

## 6. Machine-readable inventories

The registry contains the full 104,720 rows, the older 13,440 rows and 1,148 pilot rows, with the exact parameter values and source mapping. IDs are stable within this export, not internal solver IDs. No benchmark answers are needed to build the catalog. Run `python tools/build_registry.py` from the pack to regenerate it. The CSVs are plain text and can be searched without executing code.
