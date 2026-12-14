# Review of the first merged extension

[Pull request 1](https://github.com/Lechen3438/moe-sdf/pull/1) added adaptive local scales, orthogonal feature blocks, centroidal sampling and a longer comparison. The review started from [the merged revision](https://github.com/Lechen3438/moe-sdf/tree/aed7b42d25adc05e02a818de07f7fbbf4dd8d5d6). It retains those models and their measured records.

## Findings that affect the conclusion

| Finding | Evidence | Change |
|---|---|---|
| Related files made the original sample look larger than it was. | [Design audit](../results/design_audit.json) finds three designs among ten evaluation files. A development and evaluation pair differs by less than 0.0000003 in symmetric vertex distance after normalization. | Use 50 other designs with one file per Thing ID and a separate geometry check. Keep the original experiments as historical evidence. |
| A planning command could replace measured results. | [Original matrix writer](https://github.com/Lechen3438/moe-sdf/blob/aed7b42/src/moe_sdf/matrix.py#L96-L102) treated the main experiment differently during dry runs. | Every dry run now targets a separate plan. A regression test checks that published bytes stay intact. |
| The report mixed incompatible scopes. | The [300-update table](../results/reduced_summary.csv) ranks B0 first by MAE. In the [1,000-update three-seed comparison](../results/converged_multi_summary.csv), S2 reaches 0.00798 against 0.01228 for B0. The [old summarizer](https://github.com/Lechen3438/moe-sdf/blob/aed7b42/src/moe_sdf/report.py#L525-L532) included reduced runs in the main output. | Separate all protocols. Name the primary endpoint and report uncertainty, valid extractions and closure. |
| Sampling the first 512 queries missed a stratum. | The [old routing probe](https://github.com/Lechen3438/moe-sdf/blob/aed7b42/src/moe_sdf/evaluation.py#L170-L175) read the beginning of an array ordered by query type. | Spread the same probe count across the entire held-out array. |
| Saved settings could disagree with the actual layers. | The [model constructor](https://github.com/Lechen3438/moe-sdf/blob/aed7b42/src/moe_sdf/models.py#L260-L273) changed gate and feature choices after the runner recorded the input settings. | Resolve variants before fitting and checkpointing. Compare resolved settings and the manifest on resume. Version anchor caches when scoring changes. |
| One comparison changed two factors. | L2 changes both the bandwidth policy and projection family relative to L1. | Add L1O and L2I to complete the two-by-two design. Run a fixed-weight feature comparison for pure approximation error. |
| Pairing could compare different training seeds after a failure. | [Original paired statistics](https://github.com/Lechen3438/moe-sdf/blob/aed7b42/src/moe_sdf/report.py#L106-L120) averaged seeds separately on each side. | Intersect valid object-seed pairs for each metric first. Bootstrap design means within face-count bands. |

## Additional controls

The archived L1 three-seed MAE of 0.01265 exceeds B0's 0.01228. The archived L2 estimate is lower, but its [paired interval](../results/converged_paired.csv) includes zero. These results do not support a blanket win for every gated field. The primary study compares the methods again on distinct designs.

The updated timing reference packs exact logits and values into matrix products. This removes an avoidable allocation from the comparator. The spatial landmark model targets loss of locality in the original finite features. A separate geometric bound is applied to every model, with raw scores retained. The [mesh audit](data_protocol.md#resolution-and-postprocessing) also shows how uniform spacing can miss a thin object even when a field has negative values.

For verification, run `python -m pytest -q` and `python scripts/check_results.py`. To independently replay one full training job from the source mesh, run `python scripts/replay_fit.py`.
