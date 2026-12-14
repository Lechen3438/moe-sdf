# Signed distance fields with local experts

## What the model represents

Problem 2 of the Fall 2026 Data Mining project list (physical pages 2–3) asks for a scalar field, an attention-weighted mixture of tangent-plane corrections and a faster alternative. We take the denominator of Eq. 3 over the **K selected experts**. The printed upper limit L would require keys for all candidates, although the problem supplies only K keys. We reserve L for the candidate count. A point inside a solid has negative distance. A surface point has value zero. The true distance may lose differentiability at points with several nearest surface points.

**Regular field (Eq. 1).** B0 is an MLP fitted to coordinates of one object. It has four hidden layers of width 96, Softplus activations with beta 20 and one linear output in the primary study. BM uses the closest integer width to the trainable count of S1, found by constructing and counting the actual reference network without advancing the training RNG. The archived reduced study matched D0. Neither baseline uses a latent code.

[Park et al.](https://arxiv.org/abs/1901.05103) learn continuous signed distances with shape codes. Here each fitted network represents only one object. The gradient-norm penalty follows the geometric regularization principle of [Gropp et al.](https://proceedings.mlr.press/v119/gropp20a.html) with explicit distance labels. The task specifies local tangent corrections. The model families, bandwidth rules, landmark construction and evaluation protocol below are design choices for this project.

**Local experts (Eqs. 2–3).** The input provides positions $p_j$ and outward unit normals $n_j$. They are fixed buffers. The expert at anchor $j$ contributes

$$
t_j(x) + r_j(x) = n_j^\top(x-p_j) + f_\theta([x,x-p_j,p_j,n_j,e_j]).
$$

A shared network with three hidden layers predicts the residual, conditioned on the anchor geometry and its learned 16-dimensional embedding. The two-layer query network produces a $d$-dimensional vector. The keys $k_j$ are learned. The output is a convex combination of the corrected planes,

$$
s(x)=\sum_{j=1}^{K}a_j(x)\big(t_j(x)+r_j(x)\big),\qquad
a(x)=\operatorname{softmax}_j\left(q(x)^\top k_j/\tau + g_j(x)\right).
$$

B1 sets $g_j=0$. Explicit attention normalizes across all K keys before splitting expert residuals into blocks. Blocking bounds each intermediate allocation. Backpropagation may retain activations from several blocks.

## Distance modulation

A Gaussian multiplier before renormalization is equivalent to adding this log gate to each content score.

$$
g_j(x)=-\frac{\|x-p_j\|^2}{2\ell_j^2},\qquad
\ell_j=0.02+\operatorname{softplus}(\rho_j).
$$

A common scale of 0.2 is fixed for DF and SFix. D0, P0, P1 and S1 learn one scale starting at this value. Equal content and equal bandwidth give smaller weight to a more distant expert. Content scores can override distance.

For S2, L2 and L2I, $\ell_j$ starts at 0.75 times the mean of the three nearest other anchor distances, clipped initially to $[0.08,0.8]$. The earliest development runs used a multiplier of 1.0. The optimizer starts the scale group at five times the base learning rate. A shared-to-adaptive contrast therefore tests **scale parametrization, initialization and learning rate together**. Pairwise initialization uses $O(K^2)$ distances once, separately from cache construction. DC also tests a rational-quadratic log gate $-\beta\log(1+\|x-p_j\|^2/(2\beta\ell_j^2))$ with $\beta=1$ on the exact path only.

The follow-up S3 uses the same K trainable scales and group learning rate as S2. It sets each $\rho_j$ to $\log(\exp(0.2-0.02)-1)$, eliminating the pairwise initialization. All scales start at 0.2. The initial field agrees with S1 at the same seed. During fitting the scales receive distinct gradients from their own anchor positions, keys and residuals. A [regression test](../tests/test_protocol.py) checks the initialization, matched non-gate parameters and scale gradients. SNoPlane disables only the tangent term in S1, including during packed evaluation.

### Pluggable routers in spacing units

The [router module](../src/moe_sdf/modulation.py) computes $a(x)=\operatorname{softmax}_j(q^\top k_j/\tau-\varphi_j(x)+m_j(x))$ for conditional experts with exact softmax. Its lengths are multiples of $r_K$, the median distance from an anchor to its nearest other anchor. A scale is $\ell=\ell_{\min}+\operatorname{softplus}(\rho)$ with $\ell_{\min}=0.1\,r_K$, or a sigmoid between two bounds when a maximum is set. These variants use the base learning rate for the scales unless `gate_lr_scale` is set, as in [modulation_rate.yaml](../configs/experiments/modulation_rate.yaml).

| ID | Penalty $\varphi_j$ | Initial scale |
|---|---|---|
| MI / MF | $\lVert x-p_j\rVert^2/(2\ell^2)$, learned / fixed | $r_K$ |
| MP | $\lVert x-p_j\rVert^2/(2\ell_j^2)$ | Nearest-anchor distance $r_j$, clipped to $[0.5,2]\,r_K$ |
| MA / MAP | $t_j^2/(2\ell_t^2)+h_j^2/(2\ell_n^2)$ with shared / per-anchor scales | $r_K$ / clipped $r_j$ for both |
| MM | $g(\lVert x-p_j\rVert)-g(0)$ for a monotone network $g$ with 16 hidden units | $g(r_K)-g(0)=0.5$ |
| MK | As MI, keeping the 16 nearest anchors per query | $r_K$ |
| I0 | As MF with a zero content score and zero residual | $r_K$ |

Here $h_j=n_j^\top(x-p_j)$ is the offset along the normal and $t_j^2=\lVert x-p_j\rVert^2-h_j^2$ is the squared tangential offset. Softplus weights and activations make $g$ nondecreasing by construction. The mask $m_j$ is $-10^9$ for excluded anchors and never excludes the nearest one. MK still evaluates every expert, so it measures the accuracy cost of sparsity and gives no speedup. I0 blends tangent planes with Gaussian weights and has no parameter that receives a nonzero gradient. It is the zero-training reference.

MI differs from D0 in its initial scale, lower bound and distance arithmetic. Use MI as the reference when reading the other router variants.

Every penalty except the monotone network has an exact inner-product form $\tilde q^\top\tilde k_j+c_j$ up to a term shared by all experts. The anisotropic case uses $\tilde q=[q/\sqrt\tau,\ x,\ \operatorname{vec}(xx^\top)]$ and $\tilde k_j=[k_j/\sqrt\tau,\ 2M_jp_j,\ -\operatorname{vec}(M_j)]$ with $M_j=(I-n_jn_j^\top)/(2\ell_t^2)+n_jn_j^\top/(2\ell_n^2)$ and $c_j=-p_j^\top M_jp_j$. [Tests](../tests/test_modulated_attention.py) check these identities to $10^{-10}$ in FP64. The cached L variants do not consume them yet.

Each evaluation writes `diagnostics.json` next to the checkpoint and stores the same values under `routing.diagnostics`. It reports attention entropy and effective expert count, the weight on the nearest 1, 4 and 16 anchors, the weight beyond $3\,r_K$, the Gini coefficient of mean expert usage, the number of experts with mean usage below $10^{-4}$, and the scales divided by $r_K$. Fits of the earlier model IDs record the same fields from now on. [Development results](modulation.md#development-results) cover five files.

## Choosing K anchors

Each sampler sees the same 50,000 surface candidates drawn by triangle area. Random selects distinct indices uniformly without replacement. Farthest point sampling (FPS) starts from a seeded uniform index. It repeatedly maximizes the squared distance to the nearest selected point. A mask excludes chosen indices even when positions coincide. Ties go to the lowest index.

[Qi et al.](https://arxiv.org/abs/1706.02413) use iterative FPS to select representative points for local neighborhoods in point sets. Our anchors act as expert locations. The centroidal update below further constrains each selected point to a surface candidate with a corresponding normal.

The geometry-aware variant (CVT) begins with FPS and runs four rounds of constrained centroidal Voronoi relaxation. Let $d_h(i)$ be the mean of $1-\operatorname{clip}(n_i^\top n_j,-1,1)$ over the nearest $h$ other candidates. The score estimates normal variation. Thin structures and creases can confound it.

$$
\kappa_i=d_{48}(i)\exp(-4d_8(i)),\quad
v_i=\operatorname{clip}\left(\frac{\kappa_i}{\max(P_{95}(\kappa>10^{-6}),10^{-6})},0,1\right).
$$

If no candidate is active, the scale is one. For each cell we form a mean normal with weights $1+0.5\alpha v_i$. Where possible we keep candidates in its nonnegative hemisphere, recompute the weighted position centroid and snap to the nearest unused candidate in that cell. A fallback retains an unused previous index or selects the first unused index. Setting $\alpha=0$ skips relaxation. The original 300-update archive used normal-weighted farthest selection instead. The two historical P1 labels describe different implementations.

FPS takes $O(LK)$ time and $O(L)$ working distance storage. Normal neighborhoods and cell assignments use [SciPy cKDTree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html). The implementation scans assignments per cell and can sort the candidates in a cell. Both search and relaxation are measured offline. A separate 10,000-point audit estimates coverage. The detail score is the fraction of candidates with $v_i\geq0.8$ within 0.1 of an anchor. It is undefined for shapes without such candidates.

## Making a separable field

The conditional model needs one nonlinear residual evaluation per expert. For the S and L variants, replace it by $r_j(x)=b(x)^\top u_j$, with a learned $D$-dimensional basis $b$ and per-anchor coefficients $u_j$. S1 retains exact softmax. It serves as a control for the expressive restriction.

For a **packed exact** query, expand the distance square. The dot product of $[q(x),x,\|x\|^2]$ with $[k_j/\tau,p_j/\ell_j^2,-1/(2\ell_j^2)]$ plus bias $-\|p_j\|^2/(2\ell_j^2)$ gives the full logit. For common bandwidths the last query term cancels in softmax. The weighted sum of the vectors $[u_j,n_j,-n_j^\top p_j]$ contracts with $[b(x),x,1]$. This avoids constructing a three-coordinate displacement for every pair. It still computes K logits per query. [Tests](../tests/test_math.py) check predictions and input gradients against direct evaluation with and without the tangent term.

### Positive features for augmented vectors

For the shared Gaussian let $v=[q/\sqrt{\tau},x/\ell]$ and $w_j=[k_j/\sqrt{\tau},p_j/\ell]$. A factor depending only on the query cancels, leaving $\exp(v^\top w_j)\exp(-\|p_j\|^2/(2\ell^2))$. Without a gate, only the content coordinates remain. For a standard Gaussian vector $\omega_i$, use

$$
\phi_i(v)=R^{-1/2}\exp(\omega_i^\top v-\|v\|^2/2).
$$

The Gaussian moment-generating function gives the exponential dot product in expectation **before normalization**. The factor $\exp(-\|p_j\|^2/(2\ell^2))$ multiplies the key features. L1 uses independent Gaussian rows. L1O constructs orthogonal blocks by QR decomposition, correcting column signs and multiplying each direction by an independent chi-distributed length. The row marginals are Gaussian. Approximation accuracy at finite R is measured empirically.

For adaptive bandwidths set $\bar\ell=K^{-1}\sum_j\ell_j$. Dropping a common query factor gives an augmented inner product of dimension $d+4$.

$$
v=\left[q/\sqrt{\tau},x/\bar\ell,\frac{\|x\|^2}{\sqrt{2}\bar\ell}\right],\qquad
w_j=\left[k_j/\sqrt{\tau},\frac{\bar\ell p_j}{\ell_j^2},\frac{\bar\ell}{\sqrt{2}}\left(\bar\ell^{-2}-\ell_j^{-2}\right)\right].
$$

The remaining key factor uses $\ell_j$. L2I uses independent rows and L2 uses orthogonal blocks. Only $\bar\ell$ survives the export. Comparing L1O against L1, and L2 against L2I, changes the projection family at a fixed gate specification.

### L3 spatial landmarks

Narrow spatial kernels can give high-variance estimates when the spatial coordinates enter the same random exponential as the content. We use a different factorization for a shared learned bandwidth. Completing the square yields

$$
\int_{\mathbb R^3}
 e^{-\|x-c\|^2/\ell^2}e^{-\|p-c\|^2/\ell^2}\,dc
 =\left(\frac{\pi\ell^2}{2}\right)^{3/2}e^{-\|x-p\|^2/(2\ell^2)}.
$$

Draw R scrambled [Sobol points](https://docs.pytorch.org/docs/2.15/generated/torch.quasirandom.SobolEngine.html) in three dimensions. Transform each coordinate by the inverse CDF of the density below. It is uniform over the normalized object extent with exponential tails outside, so every spatial location has support.

$$
h(t)=\tfrac12\exp[-\max(|t|-0.9,0)/0.1],\qquad \pi(c)=\prod_{a=1}^3 h(c_a).
$$

Use orthogonal features for content alone. Pair the $i$th content row with one spatial center $c_i$. With $v=q/\sqrt\tau$ and $w_j=k_j/\sqrt\tau$, the finite query and key features are

$$
Q_i(x)=\phi_i(v)\exp(-\|x-c_i\|^2/\ell^2),\qquad
P_{ji}=\phi_i(w_j)\exp(-\|p_j-c_i\|^2/\ell^2)/\pi(c_i).
$$

Constants shared by all experts cancel. Move the $-\|c_i\|^2/\ell^2$ term from the query to the key, then drop query-only factors. The hot query log feature reduces to $\omega_i^\top v + 2x^\top c_i/\ell^2$. One row stores $d$ content coordinates and three center coordinates. This is a finite quadrature approximation. The centers are independent of K. They are unrelated to the surface anchors.

### L4 learned spatial centers

Treat the R spatial centers of L3 as parameters. Write $c_i^0$ for the starting Sobol position and $c_i$ for its current value. In both Gaussian factors above, replace the location by $c_i$. Keep the weight $1/\pi(c_i^0)$ and the content projection row fixed. This gives the same normalized predictions as L3 at initialization. The differentiated query-position term and all pairwise terms contribute to the gradient on the centers. Updated centers can move toward useful spatial locations or away from them. They have no mesh membership constraint.

The fitted features define a learned positive kernel. Once the data guide the locations, the argument for a fixed quadrature approximation no longer describes the estimator. We test its quality as a learned field. L4 adds $3R$ parameters relative to L3, which is 384 at rank 128. The original centers remain in the trainable state to preserve the weights. The [packed export](../src/moe_sdf/attention.py) replaces the original coordinates by the fitted ones. The query path and inference storage are identical to those for L3. [Tests](../tests/test_math.py) compare the gradients with a direct unshifted sum after the centers move and verify both snapshots.

### Aggregation, stability and cache lifetime

Let $P_{ji}$ and $Q_i$ denote the chosen positive key and query features. Build one table with R rows.

$$
[z_i,U_i,N_i,-c'_i]=\sum_j P_{ji}[1,u_j^\top,n_j^\top,-n_j^\top p_j].
$$

A single table multiplication gives the frozen prediction

$$
s_R(x)=\frac{Q(x)^\top(Ub(x)+Nx-c')}{\max(Q(x)^\top z,\epsilon)}.
$$

We subtract each feature column's largest key log value and add it to the corresponding query log value. We also subtract the query row maximum. These operations preserve relative weights. Every key column and query row then has a unit component, so the rescaled denominator is at least one for finite inputs. The guard is $10^{-8}$. In the frozen derivative path the derivative of the query maximum is retained to reduce roundoff from large common offsets. The second-order training path retains the original stop-gradient convention for that shared offset.

Each training forward rebuilds differentiable aggregates. Frozen evaluation checks tensor identity, version, device, dtype and scalar settings. Parameter reloads and ordinary in-place updates trigger rebuilding. A standalone schema-1 `FrozenField` stores its fingerprint, query and basis networks, scale, features, offsets and table. Re-export after changing the source. Direct storage manipulation can bypass PyTorch version counters.

The design follows the associative reduction of [Katharopoulos et al.](https://proceedings.mlr.press/v119/katharopoulos20a.html) and positive random features of [Choromanski et al.](https://arxiv.org/abs/2009.14794). The orthogonal block construction draws on [Yu et al.](https://arxiv.org/abs/1610.09072). The SDF decomposition, packed comparison and spatial landmark estimator are project implementations. The frozen study separates errors relative to exact softmax from numerical disagreement between two computations of the same finite kernel.

### Normalizing the cache at export

There is a second way to evaluate the same finite kernel. Let $o_i$ be the stored log offset and $A_i$ the centered row of the aggregate excluding its mass $z_i$. Here $z_i\geq 1$. Let $h_i(x)$ be the query log feature after removing all terms common to the R features. The response vector before the basis and tangent contraction is

$$
\frac{\sum_i\exp(h_i(x)+o_i)A_i}{\sum_i\exp(h_i(x)+o_i)z_i}
=\sum_i \operatorname{softmax}_i(h(x)+o+\log z)\frac{A_i}{z_i}.
$$

We fold the temperature and spatial scales into the projection matrix, store $o+\log z$ as its bias and predivide the rows by their masses. For L3, the input to this matrix is simply $[q(x),x]$. The adaptive augmented map adds the squared norm. The final softmax runs over **R feature rows**, independent of K. The [implementation](../src/moe_sdf/attention.py) uses the same packed operations as the exact baseline, with a different number of rows and different weights.

`PackedKernel` stores a schema-2 snapshot. **L3P** denotes this deployment of a trained L3 in timing tables. At $R=128$ it stores 79,168 FP32 tensor bytes, saving one mass per feature and the shared scale relative to the 79,684-byte reference. Both representations use $O(KR(d+D))$ work during export with a fixed-size spatial augmentation. The [deployment audit](../results/packed_export_summary.csv) compares the outputs of 150 trained fields, including derivatives on the entire held-out split. A double precision export builds its table from the original weights in FP64 before any aggregation.

## Optional geometric bound

Every reference solid is contained in its centered bounding box with half-extents $e$. Define $d=|x|-e$. The box SDF is

$$
s_B(x)=\|\max(d,0)\|_2+\min(\max_i d_i,0).
$$

For nested closed solids the larger one has a smaller or equal signed distance everywhere. Outside the box the nearest point of the object is at least as far away. Inside both solids the complement of the box is at least as far away. Between the surfaces the signs give the inequality immediately. Hence $s_B\leq s_\mathrm{true}$ and projecting $\hat s$ to $\max(\hat s,s_B)$ cannot increase pointwise absolute error under exact labels. It can only remove false positive occupancy outside the box. It cannot recover a missed interior. Sampled zero sets, Chamfer and normals have no corresponding guarantee. The operation uses three extra FP32 values (12 bytes) per object and may introduce creases. All primary comparisons use raw predictions.

## End-to-end cost

| Operation | Cost for B queries or one preparation |
|---|---|
| Coordinate network | $O(B C_\mathrm{reg})$ |
| Conditional experts | $O(BK(d+C_\mathrm{res})+B C_q)$ |
| Packed exact attention | $O(BK(d+D)+B C_{bq})$ |
| Frozen feature table build | $O(KR(d+D+9))$ |
| Cached queries, including the field contraction | $O(BR(d+D+9)+B C_{bq})$ |

$C_{bq}$ counts the basis and query networks. Dense matrix multiplication costs about two floating-point operations per input–output coefficient and example. For L3 with $d=D=32$ and $R=128$, the feature projection and table multiply account for approximately $2R[(d+3)+(D+5)]=18,432$ operations per point, before nonlinearities, network layers and final contractions. Packing S1 requires about $2K[(d+3)+(D+4)]$ operations per point for its two matrix products at query time. The table and offsets occupy $R(D+6)$ scalars. A regular training checkpoint also stores optimizer state. A full expert model retains $O(K(d+D+6))$ geometry and coefficients.

Only the frozen hot path has cost independent of K at fixed feature dimensions. Sampling, adaptive initialization and training remain separate. Total deployment time is preparation plus snapshot construction or loading plus Q batch calls. For a common anchor set and already fitted models, the estimated batch crossover is $\max(0,T_\mathrm{cache}-T_\mathrm{pack})/(t_\mathrm{exact}-t_\mathrm{cached})$ when the denominator is positive. Otherwise we report no sustained speed advantage.
