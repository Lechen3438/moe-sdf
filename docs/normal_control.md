# Equal access to surface normals

The experts use surface positions and normals in addition to labeled distances. The coordinate MLP sees only the labeled distances in the primary experiment. This study asks whether the advantage survives two changes to that comparison, equal tuning budgets and explicit surface supervision for all four architectures.

## Design fixed before tuning

1. Use B0, S1, S3 and L3 at 64 anchors where applicable, rank 128, 1,000 updates and seeds 0–2. Keep the primary architecture and sampling settings. Use exactly the original five development objects for selection.
2. In the distance arm keep the original distance and Eikonal loss. In the normal arm add 0.01 times mean one minus the cosine between the input gradient and a unit face normal. Sample 64 points per update, with replacement from the same 50,000 area-weighted surface positions. A separate generator with seed 2000 + training seed keeps all supervised and Eikonal coordinates matched across arms and methods. Each arm has the same number of updates. The normal arm requires more computation.
3. For **each model and each arm** compare base Adam learning rates 0.001, 0.002 and 0.004. Keep the per-scale multiplier and the cosine floor fixed. Average validation MAE across seeds within each file and then across files. Choose the rate with the smallest mean, favoring the lower rate in an exact tie. Record all development scores. Use the same rates on all subsequent objects. The two arms estimate the effect of adding normal supervision **with retuning**.
4. Freeze those eight choices before selecting an additional 30 designs. Exclude all 85 earlier files, their source designs and normalized geometry summaries. Keep the first six admitted designs in each of the five face-count bands ordered by SHA-256 of `normal-control-v1/` followed by file ID. Preserve the accepted IDs, source hashes and exclusions. Audit every label under the same protocol as the primary cohort.
5. Fit every specified model, arm and seed on all 30 designs. Report the two sets of test results separately. Each arm uses validation only to select a checkpoint from five visits. Do not select between arms with test error.

The primary comparison is **S3 versus B0 in the normal arm** on raw held-out MAE. Secondary comparisons include S1 and L3 against B0, S3 and L3 against S1, and the matched change from distance to normal supervision for each architecture. Pair by source and seed, average within designs and use the same 5,000 within-band bootstrap draws. Include IoU, surface scores, timing and failures. A shared auxiliary loss brings information to both families. The expert models still retain fixed geometric inputs at inference.

## Development amendment before drawing the 30 designs

In the first development grid the **highest** candidate learning rate gave the lowest distance-arm validation MAE for all four architectures. To probe that boundary, extend both arms by the same three rates, 0.006, 0.008 and 0.016. The six-rate grid is final. Keep the original files, seeds, objective and selection rule. Publish all six validation scores per architecture and arm, including poor outcomes. This decision uses the five development files only. The 30 additional designs have yet to be selected.

After fixing the chosen rates, repeat the five-second training control in each arm on the first two new designs in each band with seed 0. Use the selected rate for each method, elapsed-fraction cosine decay, and a separate sequence of results for each budget. These timed outcomes have no role in selection.

The thinnest primary example motivated a separate mesh diagnostic. For every new design, rescore the four seed-0 fields in the normal arm at 64³ and 256³ on the original cube, with and without the box constraint. Include the padded 64³ grid with the same constraint. Use 100,000 samples per surface throughout. Examine extraction success, watertightness and paired changes in Chamfer distance. The raw field remains the basis of the model comparison.
