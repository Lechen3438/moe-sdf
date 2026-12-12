# Signed distance fields with local experts

## From the assignment to a fitted field

Problem 2 of the Fall 2026 Data Mining project list (physical pages 2–3) defines a scalar network in Eq. 1, local tangent corrections in Eq. 2 and content attention in Eq. 3. We interpret the printed upper limit L in the denominator of Eq. 3 as K, the number of keys. L counts candidates. Signed distances are negative inside. A distance field can lose differentiability where the closest point is ambiguous.

B0 fits a coordinate MLP with Softplus (beta 20) and a scalar linear output per shape. There is no latent code, skip or Fourier encoding. BM chooses the integer width giving the closest parameter count to D0 at the configured depth. For each fixed point and outward unit normal, the conditional model uses

$$t_j=n_j^\top(x-p_j),\quad r_j=f([x,x-p_j,p_j,n_j,e_j]),\quad s(x)=\sum_j a_j(t_j+r_j).$$

The input has 12 geometric components and 16 embedding components in the normalized frame. The shared residual network has three hidden layers. The two-layer query network produces d coordinates. Content keys and embeddings are trainable. The global weights are

$$a=\mathrm{softmax}_j\left(q(x)^\top k_j/\tau-\|x-p_j\|^2/(2\ell^2)\right),\quad\ell=\ell_{\min}+\mathrm{softplus}(\rho).$$

The unmodulated control omits the second term. The fixed control freezes the initial scale. The shared learned scale starts at 0.2 with floor 0.02. Beyond a single shared bandwidth (`D0`), `D1`, `S2` and `L2` learn an adaptive per-expert scale vector $\ell_j=\ell_{\min}+\mathrm{softplus}(\rho_j)$ initialized at 0.75 times each anchor's mean distance to its three nearest neighboring anchors (clamped to $[0.08,0.8]$) and optimized with a dedicated $5\times$ learning-rate group so dense detail regions and wide planar walls adapt within finite step budgets. `DC` replaces the Gaussian decay on the exact softmax path with a monotonic rational-quadratic / Cauchy gate $-\beta\log(1+\|x-p_j\|^2/(2\beta\ell_j^2))$ ($\beta=1$), preserving local quadratic curvature while avoiding exponential far-field gradient vanishing. At equal content scores and identical scale, a more distant expert receives no more weight. We normalize the whole logit vector before evaluating blocks of residuals. The exact path holds batch-by-K scores and bounds the largest hidden activation with the two chunk sizes. Autograd may retain activations across blocks.

## Sampling

Surface sampling chooses faces by area and positions uniformly within faces. Random draws distinct pool indices without replacement. FPS starts with a seeded uniform index. Each update tracks the closest squared distance and excludes selected indices. Ties favor the lowest index. For geometry-aware sampling (`P1`), a `cKDTree` over 48 neighbors estimates regional normal variation while suppressing ambiguous 1D knife-edge creases via an inner 8-neighbor coherence factor:

$$\kappa_i=\bar d_{48}(i)\exp(-4\bar d_8(i)),\quad \tilde\kappa_i=\mathrm{clip}\left(\kappa_i/\max(P_{95}(\{\kappa>10^{-6}\}),10^{-6}),0,1\right).$$

Normalizing over active ($\kappa_i>10^{-6}$) candidates avoids 95th-percentile collapse on piecewise-planar CAD meshes where most points lie inside flat triangles. Starting from Euclidean FPS (`alpha = 0` recovers exact FPS), four iterations of curvature-weighted ($w_i=1+0.5\alpha\tilde\kappa_i$), normal-coherent centroidal Voronoi medoid relaxation snap each anchor to the medoid candidate in its surface cell, tightening global coverage while concentrating anchors around curved features without clustering onto unstable $90^\circ$ edges. Coverage uses independent audit points. Detail coverage is the fraction of candidates with normalized variation at least 0.8 lying within 0.1 of an anchor.

## Separable residual and kernel derivation

The conditional residual requires K nonlinear evaluations. Our alternative uses a shared basis b and learned coefficients u with $r_j=b(x)^\top u_j$. The exact separable softmax control isolates this restriction. For the distance-modulated field set

$$v=[q/\sqrt\tau,x/\ell],\quad w_j=[k_j/\sqrt\tau,p_j/\ell].$$

Expanding the squared distance gives the kernel $\exp(v^\top w_j)\exp(-\|p_j\|^2/(2\ell^2))$ times a query-only factor that cancels. Without a gate use only the content coordinates and unit spatial factors. For IID standard Gaussian rows of a fixed projection use

$$\phi_i(v)=R^{-1/2}\exp(\omega_i^\top v-\|v\|^2/2),\quad \psi_j=\phi(w_j)\exp(-\|p_j\|^2/(2\ell^2)).$$

The Gaussian moment generating function yields the exponential dot product in expectation before normalization. For per-expert learned scales $\ell_j$ (`L2`), centering around the reference mean $\bar\ell=\mathrm{mean}_j(\ell_j)$ cancels $-\|x\|^2/(2\bar\ell^2)$ across experts and yields an exact $(d+4)$-dimensional inner-product factorization:

$$v=\left[q/\sqrt\tau,\,x/\bar\ell,\,\|x\|^2/(\sqrt 2\bar\ell)\right],\quad w_j=\left[k_j/\sqrt\tau,\,\bar\ell p_j/\ell_j^2,\,\frac{\bar\ell}{\sqrt 2}\left(\bar\ell^{-2}-\ell_j^{-2}\right)\right],$$

with key factor $\psi_j=\phi(w_j)\exp(-\|p_j\|^2/(2\ell_j^2))$. Only the scalar $\bar\ell$ is stored in `FrozenField`, so the exported inference state remains strictly independent of $K$ even with heterogeneous per-expert bandwidths. `L0` and `L1` use IID Gaussian projections, whereas `L2` uses Haar-orthogonal random feature blocks scaled by independent $\chi_m$ norms (`feature_type: orf`), preserving exact standard-Gaussian row marginals while reducing softmax approximation variance ([Performers](https://arxiv.org/abs/2009.14794)). The associative reduction follows [Katharopoulos et al.](https://proceedings.mlr.press/v119/katharopoulos20a.html). The SDF decomposition and distance augmentation are design choices for this project.

Construct a single table of R rows with columns

$$[z,U,N,-c]=\sum_j \psi_j[1,u_j^\top,n_j^\top,-n_j^\top p_j].$$

Then the hot field is

$$s(x)=\frac{\phi(v)^\top(Ub(x)+Nx-c)}{\max(\phi(v)^\top z,\epsilon)}.$$

The explicit finite-feature route forms every weight and independently sums tangent corrections. Comparison against the cached route tests algebra. Comparison against exact softmax with identical parameters tests approximation.

## Stability and lifetime

For feature i subtract the maximum key log feature over j, store that offset and add it to the corresponding query log feature. Their product is unchanged. Subtracting one further maximum per query rescales all its terms equally. Every key column now has maximum one and every query has a unit component. For finite inputs the rescaled denominator is at least one, so a floor of 1e-8 is inactive. Subtracting independent per-key constants would corrupt relative weights. Reporting uses these rescaled denominators. Small scales amplify projection variance even with stable arithmetic.

Training rebuilds the table with gradients. Frozen inference checks tensor identities, version counters, device, dtype and scalar settings. Use ordinary PyTorch mutations and reload APIs. Direct storage edits can bypass version counters. The exported schema-1 FrozenField includes a SHA-256 fingerprint, basis, query, scale, projection, column offsets and table. Its state has no K axis. Re-export after modifying the source. Spatial gradients flow through query features and basis.

## Cost model

For fixed widths and query batch B, regular evaluation costs O(B Creg). Conditional evaluation costs O(BK(d + Cres)) plus the query network. Separable softmax costs O(BK(d + D) + B Cbq). Cache construction costs O(KR(d + D + 8)). The frozen query costs O(BR(d + D + 8) + B Cbq). The table and offsets contain R(D + 6) scalars. The training model retains O(K(d + D + 6)) expert state. A dense layer with input I and output O uses about 2IO floating-point operations per example. Multiply the conditional residual cost by K and the table contraction by about 2R(D + 5) per query. Feature exponentials, activation costs and memory traffic also affect timing.

Total inference time is preparation plus cache build plus Q times hot latency. With identical anchors the crossover in batches is build time divided by the exact-minus-cached time difference when positive. The benchmark stores null when the difference is nonpositive. Training and sampling retain their K dependence.

