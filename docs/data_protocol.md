# Geometry, labels and evaluation

## Experimental unit

The task is to fit a compact signed distance field to a **known object**. Each model is trained separately for each file and seed. Test queries are withheld from fitting and checkpoint selection. The 50 primary, 20 replication, 30 normal-control and 20 landmark designs have distinct source IDs and exclude the development designs. This protocol measures representation and interpolation on each supplied surface. It cannot establish transfer to a new object without refitting.

We distinguish the source surface, the supervised coordinates and the held-out coordinates. The surface supplies candidate anchors and outward normals to the expert models. Regular MLPs get the same supervised coordinates and distances. A separate postprocessing comparison gives **every** model three input half-extents. It has its own scores.

## Data source and design audit

We use the [pinned Thingi10K release](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6) described by [Zhou and Jacobson](https://arxiv.org/abs/1605.04797). The metadata contains 9,997 files. We keep 4,301 entries marked solid, oriented, single-component, vertex-manifold and edge-manifold, with no reported boundary edges, duplicated faces, degenerate faces or self-intersections. This filter favors clean meshes.

The [original manifest](../manifests/thingi10k.json) used the three lowest numeric file IDs in each of five face-count bands. The first became a development file and the other two became evaluation files. Its ten evaluation files represent **three Thing IDs**. One of these designs also supplied development files. Two-sided vertex Hausdorff distance between normalized development file 36086 and evaluation file 36090 is $2.85\times 10^{-7}$. Allowing axis permutations and sign flips also matches 36373 within $3.36\times10^{-7}$ and reveals a reflected pair, 37278 and 37280. These are correlated examples. No test-query labels were used to fit another model. The [design audit](../results/design_audit.json) records the exact checks.

We retain those experiments as historical controls. The [primary manifest](../manifests/thingi10k_confirm.json) uses the following deterministic rule.

1. Read the two metadata files `geometry_data.csv` and `input_summary.csv` at the pinned revision. Exclude every Thing ID represented among all 15 earlier files.
2. In each band, sort eligible files by the SHA-256 digest of `confirm-v1/` followed by the file ID. Process bands in increasing face count.
3. Reject repeated Thing IDs, locally invalid meshes and matches to previous normalized geometry summaries. The summary consists of sorted bounding-box extents, area and volume, compared with absolute and relative tolerance $10^{-5}$. This conservative screen can miss related shapes and can reject distinct ones.
4. Take the first ten admitted objects per band. Seven candidates were skipped for repeated design IDs. Save every input SHA-256 and the excluded IDs before fitting.

All 50 selected meshes have different source designs, no prior design ID, and passed the [local admission audit](../results/thingi10k_confirm_audit.json). Each row below contributes ten primary designs. The two in the middle column also define the ten-object secondary comparison. The bands measure triangulation density only approximately and carry no semantic label.

| Faces | Secondary subset | Other primary files |
|---|---|---|
| 12–99 | 311329, 1505020 | 120755, 1282328, 472114, 80748, 98413, 1344043, 73428, 1582409 |
| 100–499 | 168075, 72225 | 64821, 113342, 280278, 44110, 136243, 144106, 60276, 84975 |
| 500–1,999 | 58069, 82471 | 73158, 374397, 226954, 958472, 74455, 375275, 61792, 107445 |
| 2,000–4,999 | 697227, 97473 | 84032, 269129, 1082149, 240294, 111048, 97503, 53405, 501149 |
| 5,000–19,999 | 98480, 72581 | 57500, 76710, 1454387, 1063862, 124039, 51010, 60515, 1129081 |

### Replication designs

The [follow-up protocol](followup.md) retains the same screens. The [replication manifest](../manifests/thingi10k_replication.json) uses a different deterministic hash order and excludes the preceding 65 file IDs, their source design IDs and their geometry summaries. Four candidates repeated an existing design and one had a degenerate face. The [20 accepted objects](../results/thingi10k_replication_audit.json) are an independent sample for the follow-up comparisons.

| Faces | Replication file IDs |
|---|---|
| 12–99 | 51647, 233197, 59942, 90223 |
| 100–499 | 89911, 80939, 45409, 83006 |
| 500–1,999 | 1501590, 59705, 77926, 1382595 |
| 2,000–4,999 | 520648, 669978, 65281, 68203 |
| 5,000–19,999 | 814761, 38261, 822696, 178195 |

### Common surface supervision

The [30-design manifest](../manifests/thingi10k_normals.json) excludes all 85 earlier files and their design IDs and geometry summaries. After the [development search](normal_control.md) we selected six designs per band using the salt `normal-control-v1/`. Eleven candidates were excluded for repeated design IDs. The first two entries in each row define the ten-design time control. Each arm fits the same 30 designs. The normal arm also has a resolution check on all 30 with seed 0. A [development reweighting check](../results/tuning_by_design.csv) tests the effect of two development files sharing a design.

| Faces | File IDs |
|---|---|
| 12–99 | 90279, 123044, 76684, 54162, 723891, 99276 |
| 100–499 | 40179, 289646, 347938, 229598, 214251, 53439 |
| 500–1,999 | 1626828, 276932, 55354, 271550, 97733, 129932 |
| 2,000–4,999 | 1458699, 119918, 238638, 636806, 215990, 43689 |
| 5,000–19,999 | 59079, 1036658, 1512169, 1356640, 67857, 105859 |

### Landmark comparison

The [landmark manifest](../manifests/thingi10k_centers.json) uses the salt `adaptive-centers-v1/` and excludes all 115 preceding files, their source designs and matching geometry summaries. Seven candidates repeated a design and one failed the nondegeneracy check. The [comparison](landmarks.md) at 64 and 512 anchors uses four new designs per band. A five-second control at 512 uses the first two in each row. The first design in each row also appears in the [matched views](../reports/figures/example_centers.png).

| Triangles | Time control and fixed updates | Fixed updates only |
|---|---|---|
| 12–99 | 1716284, 49423 | 237735, 250739 |
| 100–499 | 68659, 92952 | 90435, 65779 |
| 500–1,999 | 112928, 84319 | 619539, 130972 |
| 2,000–4,999 | 1228193, 399899 | 78733, 104737 |
| 5,000–19,999 | 1146169, 255172 | 129988, 80603 |

## Mesh and query preparation

[The loader](../src/moe_sdf/data.py) merges coincident vertex positions at 12 decimal places and removes unreferenced vertices. It checks nonempty finite geometry, degeneracy, unique faces, watertightness, orientation consistency, edge and vertex manifoldness, positive signed volume and a single body. We rely on source metadata for self-intersection screening. All primary files use the strict path.

Center the axis-aligned bounding box at the origin and divide positions by the longest input extent divided by 1.8. Every surface fits in $[-0.9,0.9]^3$. Distances are in normalized units. Multiply a prediction by the stored scale to recover input units. Evaluation occupies $[-1,1]^3$.

Each shape uses data seed 42. [Area-weighted surface sampling](https://trimesh.org/trimesh.sample.html#trimesh.sample.sample_surface) generates 50,000 anchor candidates, their face normals and 10,000 separate audit points. Of 200,000 labeled coordinates, 160,000 start on independently sampled surface points and receive isotropic Gaussian noise. The standard deviation is chosen uniformly from 0.005, 0.02 and 0.05. Noisy points are clipped to the cube. The other 40,000 locations are uniform. Independent within-stratum shuffles give 160,000 training, 20,000 validation and 20,000 test queries. A further 20,000 uniform points measure volume occupancy.

Inside is negative, outside positive. The unsigned magnitude is the nearest-triangle distance. [libigl](https://libigl.github.io/tutorial/#signed-distance) supplies the pseudonormal sign. For the confirmation set we cross-check all signs using fast winding numbers and evaluate full winding numbers at disagreements, retaining the original magnitude. The inside threshold is 0.5 on the winding number. Among 10 million supervised and held-out labels, 10 signs on 113342 and two on 697227 changed. None of one million independent occupancy labels changed. This is a consistency audit. Two methods can still agree on an incorrect label.

For the replication designs the same sign check changed 11 of 4 million labels and none of 400,000 independent volume labels. The replication sample receives separate summary statistics and intervals.

For the [30-design control](../results/thingi10k_normals_audit.json) the audit corrected five of six million signed distances and two of 600,000 independent occupancy labels. Both training objectives use these same arrays. The additional normal targets are the outward face normals paired with the candidate points. The independent surface audit and the held-out coordinates are excluded from these targets.

The [last 20 designs](../results/thingi10k_centers_audit.json) had 35 sign disagreements in four million distance labels, of which 31 were corrected. Five of 400,000 occupancy signs changed. In the four independent cohorts together, 59 of 24 million distance signs and seven of 2.4 million occupancy signs changed.

## Metrics

- **Distance.** Report mean absolute error and RMSE overall, near the surface ($|s|\leq0.02$), farther away and on each sign side. Near in these tables refers to the true distance, independent of the query-generation stratum.
- **Occupancy.** Predict inside when $s<0$. Zero counts as outside. Compute sign agreement and intersection over union from the separate probes. File 168075 contains only 13 interior probes, so its IoU is sensitive to small count changes. The design audit lists counts for every object.
- **Meshes.** Evaluate a 64³ scalar grid in chunks and extract the zero level with [Marching Cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes). Both surfaces contribute 10,000 area samples with reproducible seed 112. Chamfer is the arithmetic mean of the two directional mean nearest-neighbor **Euclidean** distances. F-scores use 0.5% and 1% of the reference box diagonal. Normal agreement averages the signed dot product and, separately, its absolute value over both directions. Tests verify orientation on an analytic sphere.
- **Topology and failures.** A missing crossing is an extraction failure. A surface with boundary edges can still be extracted and measured. Report extraction failures and the number of watertight meshes separately. Failed extractions contribute zero to the closed fraction and have no invented Chamfer or F-score. Absolute surface averages condition on success. Paired comparisons include only matched successes for that metric.
- **Routing.** Take 512 evenly spaced indices across the held-out array so both the noisy and uniform strata are represented. Sum attention at anchor distances up to 0.2, from above 0.2 through 0.5, and above 0.5. Historical routing samples came from the first query block.

## Resolution and postprocessing

The primary scores use the original field. A second set takes the maximum of the prediction and the known box SDF. It uses exactly the same coordinates. See the [bound and its limitations](method.md#optional-geometric-bound).

The thinnest dimension of 168075 is about 0.02755. At resolution 64, the nearest two sample planes along that axis lie at $\pm1/63$, so the full grid skips the whole box interior. After observing this failure we evaluated an **exploratory padded grid** for every model. Its radius on axis $i$ is $\min(1,1.1e_i)$ for input half-extent $e_i$. The box-projected field is positive outside this domain. The number of network evaluations stays at 64³. Vertices are transformed back to the original normalized coordinates before geometry metrics. No parameters change. This check changes the spatial grid, so its mesh results stay separate from the initial comparison.

The ten-design resolution check evaluates frozen B0, S1, S2, L2 and L3 seed-0 fits at 64³ and 256³. It uses 100,000 samples per surface for **both** resolutions to isolate the grid effect. The padded 64³ check also uses 100,000 samples in this comparison.

The 30-design check uses the same grids, padding and sample counts for B0, S1, S3 and L3 with normal supervision. It has 120 distinct fitted fields and five extractions per field. Each grid contrast pairs the same field and measures closure on all fits. Surface distances use only paired successful extractions.

The landmark check uses B0 and three 512-anchor methods on 20 additional designs. It has 80 fields and 400 extraction records. The [normal-supervision contrasts](../results/normal_resolution_models.csv) and [landmark contrasts](../results/centers_resolution_models.csv) compare methods at 256³ on raw fields. The 100,000 samples per surface are separate from the smaller primary evaluation. These estimates use seed 0 only.

## Uncertainty

Average seeds within each design, then average designs. SD is the across-design sample standard deviation. Pair on dataset, file ID and training seed, intersect valid pairs for the metric, then average the seed differences for each design. The percentile interval resamples designs with replacement within each face-count band 5,000 times, keeping each band's count fixed and using seed 41. The intervals describe variability in this selected sample. The exploratory contrasts have no multiplicity adjustment. Report each cohort and its subsets separately.
