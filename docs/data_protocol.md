# Geometry and data protocol

## Sources and selection

[Thingi10K](https://github.com/Thingi10K/Thingi10K) provides a [versioned geometry mirror](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6). The metadata file supplied 9,997 rows. Screening retained 4,301 solid, single-component, oriented, vertex- and edge-manifold entries with zero reported boundary edges, repeated faces, degenerate faces and self-intersections. Of the 5,696 rejected entries, multiple defects can overlap. To limit cost and fix complexity bands we selected the three lowest numeric file IDs per band before fitting. Each first ID is for development. All 15 downloaded objects passed local admission.

| Triangles | Development | Main |
|---|---|---|
| 12–99 | 37322 | 37620, 37622 |
| 100–499 | 36069 | 36082, 36372 |
| 500–1,999 | 36086 | 36090, 36373 |
| 2,000–4,999 | 37272 | 37278, 37280 |
| 5,000–19,999 | 34785 | 37275, 37284 |

The collection and its geometry issues are described by [Zhou and Jacobson](https://arxiv.org/abs/1605.04797). Source files remain local. File IDs identify the underlying works. The sample favors clean meshes and can include related designs. Complexity here means triangle count.

The course links the [ShapeNet paper](https://arxiv.org/abs/1512.03012) and names ShapeNet without prescribing a version or subset. We chose ShapeNetCore v2 for its mesh files. The [official distribution page](https://huggingface.co/ShapeNet) directs researchers to request access for each repository. The [ShapeNetCore v2 request](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) asks for a full name, advisor or PI, affiliation and acceptance of the use conditions. After approval extract the category archives so that the root contains SYNSET/SHAPE_ID/models/model_normalized.obj. The selector uses lexicographic IDs for airplane, car, chair, lamp and table. For each category it logs rejected objects and takes the first three passing objects, first for development. Insufficient valid objects stop selection. The checked-in manifest has zero selected shapes. Any new cohort requires a fresh frozen manifest before fitting. See [Chang et al.](https://arxiv.org/abs/1512.03012).

## Admission and labels

The adapters read triangle positions and connectivity. Coincident positional indices are merged at 12 decimal places to join seams. Unreferenced vertices are discarded. Default strict admission (`strict_mesh: true`) requires finite vertices, unique nondegenerate faces, closed consistent winding, positive volume, a single body and manifold edges and vertices. Because raw ShapeNetCore v2 objects frequently consist of multi-part assemblies or open thin shells, `scripts/select_shapenet.py --allow-winding` and `strict_mesh: false` provide an explicitly audited `winding_number` track: degenerate and duplicate triangles are removed, interior volume is verified via `libigl` fast winding number probes, and exact triangle distances are signed with `SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER`, recording `track`, `sign_backend`, `body_count` and `quality_checks` in metadata without silent repair.

Translate by the bounding-box center and divide coordinates and distances by the longest side divided by 1.8. Inside is negative. The mesh oracle uses double-precision closest-triangle distances with libigl pseudonormal signs, then stores float32 labels. The unit tests check distances on a translated, scaled triangulated sphere and reject an open mesh. Synthetic controls use analytic sphere and box distances. The open plane patch is a local tangent and sign test only.

Each real shape has 50,000 area-sampled candidates, 10,000 independent surface audit points and 200,000 labels. Near-surface draws comprise 80% with isotropic noise of standard deviation 0.005, 0.02 or 0.05 chosen uniformly, clipped to the cube. The rest are uniform in the cube. Each stratum is shuffled independently with the seeded generator and split 80/10/10. An additional 20,000 uniform points support sign and IoU. Data seed 42 is independent of optimizer seed. Processed NPZ files include the mesh, transforms, source and manifest hashes, split indices, samples and backend. The audit records timing and status.

## Evaluation

Held-out query errors include MAE and RMSE overall, within absolute distance 0.02, outside that band and on each sign side. Occupancy uses strictly negative values. Marching Cubes samples the same cube per method, using a shared resolution within a protocol. A missing zero crossing produces a mesh failure. Open extractions are still scored and flagged. Two area-uniform samples give Chamfer as the average of the two directional mean Euclidean nearest-neighbor distances. F thresholds are 0.5% and 1% of the normalized reference bounding-box diagonal. Normal consistency averages both directions and reports signed and absolute dot products.

Only validation MAE chooses checkpoints. Development shapes use validation metrics for ablations. The main test set supplies final scores. Seeds are averaged within object before computing the mean and sample SD across objects. A paired bootstrap resamples objects 5,000 times using seed 41. The small cohort and related designs limit population inference.

