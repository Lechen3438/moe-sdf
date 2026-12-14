# Follow-up protocol

The primary comparison of 50 designs was complete when these questions were written. It revealed a discrepancy between the frequent wins and the mean error of S2. File 113342 had a particularly large S2 error on all three training seeds. We keep it in every applicable comparison.

## What changes

Use the original 50 designs for three diagnostic fits, each with seeds 0, 1 and 2. The [control configuration](../configs/experiments/controls.yaml) inherits the primary training budget, data, initialization seed and sampler. Join to the original models by input hash, design, seed and split.

- **SFix** freezes the shared Gaussian scale at 0.2. Compare SFix with S0 for distance dependence and S1 with SFix for learning the shared scale.
- **SNoPlane** zeroes the tangent contribution of S1 during both training and evaluation. This is a control only. Compare S1 with SNoPlane.
- **S3** uses the same trainable scale per expert, group learning rate, optimizer and capacity as S2. Initialize all scales at 0.2 instead of using a multiple of the local spacing. This removes the quadratic nearest-neighbor initialization and lets the scales diverge during training. Compare with S2 to isolate initialization, and with S1 as a practical alternative.

A second strategy fits **both** S1 and S2. For each object and seed, choose the checkpoint with lower validation MAE. Break ties in favor of S1. Use the test metrics of that one checkpoint and charge both fits. The choice does not use test scores. This is a check of a more expensive selection procedure. It is ineligible for the single-fit ranking.

## Independent replication

Before fitting the three additional controls, freeze a new [replication configuration](../configs/experiments/replication.yaml) with six models on **20 additional designs**. The dataset selection is the same as for the primary comparison with three changes.

1. Exclude every design and normalized geometry summary from the 15 historical files and the 50 primary files.
2. Order candidates in each of the same five face-count bands by SHA-256 of `replication-v1/` followed by the file ID.
3. Keep the first four accepted designs per band. Preserve all input IDs, skipped candidates and checksums. No exclusion depends on training or prediction quality.

The main follow-up contrast is **S3 minus S2 in raw test MAE**. Other comparisons ask whether S3 improves on S1, whether the validation choice helps against each constituent, whether the exact and cached methods improve on B0, and whether L3 improves on L2. Report raw occupancy IoU, successful mesh scores and closure as secondary checks. Use the same 1,000-update budget, three training seeds and within-band design bootstrap. Keep the new sample separate. Report the outcome even if the changes do not help.

This document fixes the analysis for the follow-up. The original 50-design observations motivated the questions. A separate sample reduces the risk of fitting an explanation to a single unusual design. It does not establish performance on other source collections.

## Separate exploratory capacity check

The 512-anchor experiment revealed a distance gap between the rank-128 cache and exact attention on the initial **ten-design subset**. This subsequent check varies only the rank of L3 at 512 anchors, adding ranks 256 and 512 with all three seeds. Rank 256 uses less frozen storage than packed S1. Rank 512 has a similar storage budget. Each new timing run repeats its own packed S1 comparator. Do not use results across ranks as evidence for constant query cost with respect to K. The fixed-rank scan tests that claim. The 20 replication designs play no part in this capacity check.
