# Limits of the evidence

- The real evaluation covers ten selected Thingi10K objects. ShapeNetCore v2 access is pending. No cross-dataset estimate is available.
- Per-object fitting gives the experts access to anchors and normals. The regular field receives the supervised coordinates. Evaluation measures representation of known geometry.
- The CPU matrix uses a reduced budget and coarse extraction grid. Small mean distance error can hide missing holes, sign errors and open surfaces. See the complex case in the report.
- Finite positive features can give poor locality at small scales. Accurate cache algebra does not control this approximation. The separable basis also restricts expressiveness.
- Concurrent workers, validation overruns, small timing samples and memory allocator reuse limit hardware extrapolation. No CUDA throughput or peak VRAM was measured. Projected CPU hours are a rough workload indicator.
- Checkpoints, meshes, licensed inputs and processed arrays remain local. Reproduce them with the documented scripts. Only load full Python inference objects from trusted runs.

