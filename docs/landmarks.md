# Can spatial features adapt to an individual surface?

The finite-rank model L3 retains a single shared Gaussian bandwidth. Its Sobol centers cover the query cube without adapting to the occupied region. A thin object may occupy very little of that volume. The alternative L4 starts at the identical field and optimizes the three coordinates of each center. The content projections, initial quadrature weights and network sizes stay fixed across this comparison. The learning rate is inherited from L3, with no new search. The updated center coordinates take the place of the old ones in each frozen feature row.

## Study design

- Check the code on the five development files at the normal-arm setting of L3, including the same three training seeds. Fit L4 at 0.008. Keep this design regardless of the development result.
- Select four unused designs in each face-count band. Apply the same admission criteria and geometry checks, excluding all 115 earlier files and their design IDs. Sort candidates within each band by SHA-256 of `adaptive-centers-v1/` followed by file ID. Audit signed distances and uniform volume probes before fitting.
- For each of these 20 designs use the tuned normal objective, 1,000 updates and seeds 0, 1 and 2. Fit B0 once per design and seed. Fit S3, L3 and L4 at both 64 and 512 anchors, using 128 feature rows in both cached models. Keep the learning rates from the normal control without any changes at the larger anchor count. Reuse the same initial expert parameters, projections, candidate sets and query draws for L3 and L4.
- The primary contrast is L4 minus L3 on raw held-out MAE at 512 anchors. It asks whether the same size cache can fit a field more accurately. Also report the contrast at 64, compare the three expert methods with B0 and with one another, and pair the two anchor counts within each method. Use the same 5,000 stratified bootstrap draws and design-level aggregation as the other comparisons.
- Measure the displacement of learned centers, the total fitted tensor sizes and the packed inference sizes. Verify the two export formulas after fitting. A finite learned feature model need not approximate the original softmax more closely, even if the fitted distance field improves.

The two anchor counts describe different resource regimes. At 64 anchors the exact model has fewer rows than the cache. At 512 it has four times as many. Each packed landmark model uses the same two matrix multiplications with exactly 128 rows. Timing rows for a fixed-size implementation describe its computational path. Changes in fitted accuracy are measured on real objects.

## Secondary time control

The comparison at 512 anchors also receives a five-second control. Use the first two designs per band and seed 0, the normal objective and the same rates as above. The timed comparison rotates the first method across designs and uses the elapsed-fraction schedule. Its purpose is to check the effect of unequal training costs. The fixed-update comparison remains primary.

## Frozen mesh check

Use the standard five extraction conditions on the 20 seed-0 fields per model. Use the regular network and the 512-anchor setting for all three expert methods. Measure surface distances on 100,000 area samples per surface and report paired differences on the 256³ raw grid. The first design in each band provides the matched qualitative views. These extractions play no role in fitting or model selection.

## Development sensitivity

After freezing the held-out experiments, run a [one-factor sweep](../configs/experiments/sensitivity.yaml) on the original five development meshes. Use the same normal loss, 64 anchors, 1,000 updates and three seeds as in the development check. For S3 vary the initial bandwidth, the normal-variation weight in the sampler, and the tangent term separately. Setting the weight to zero returns the initial FPS sample. For L4 vary the rank, basis width and projection seed separately. Changing the projection seed changes the orthogonal content rows and the initial spatial centers together. Refit both defaults to check reproducibility. These repeated fits are paired controls. None of the results changes a held-out configuration.

## Post hoc control for deployment cost

Comparing exact attention and a cache with the same 512 anchors gives them very different query costs. After the fixed-update study, add S3 at 128 anchors with identical settings, designs, seeds and supervision. Compare it with L4 at 512 anchors and 128 feature rows. Also include the fixed-center cache and the two existing S3 budgets as references. Preserve the original seven choices and their comparisons. This exploratory check matches the number of rows evaluated. It does not match the number of anchors, training cost, parameter count or attention formula. Exact S3 also needs the squared query norm. Time each of the eight seed-0 fields on identical coordinates within each design.
