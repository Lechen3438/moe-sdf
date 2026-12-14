# Did the final model improve on the earlier release?

Yes. With 1,000 updates on the original ten files, mean absolute distance error (MAE) fell from **0.007975 to 0.001893**. The final model improved on every file. Most of the gain came from training at a higher learning rate and using more surface anchors. Changing the initialization alone made little difference on these files.

## What the labels mean

S2 and S3 both blend local surface predictions using exact softmax weights. Each anchor learns a distance scale that controls how far its prediction reaches. **S2** starts each scale at 0.75 times the average distance to its three nearest neighbors, clipped to the allowed range. **S3** starts every scale at 0.2. The scales can diverge during training. The number after `@` gives the anchor count. These labels identify model variants. A complete experiment also specifies the training loss, learning rate and budget.

The reference is the best mean MAE in the [earlier three-seed experiment](https://github.com/Lechen3438/moe-sdf/blob/aed7b42d25adc05e02a818de07f7fbbf4dd8d5d6/results/converged_multi_summary.csv). The [original per-fit scores](../results/converged_multi.json) are preserved byte for byte. The comparison uses raw fields throughout, before any bounding-box adjustment.

## Same ten files, same test queries

Each row uses the same files, seeds 0–2, 1,000 updates, 512 distance samples per batch, and 20,000 held-out distance queries per file. We select checkpoints on validation MAE. Each row after the repeat changes one setting from the preceding row. Lower MAE and Chamfer distance are better. Higher volume intersection over union (IoU) is better.

| Cumulative change | Anchors | MAE ↓ | Volume IoU ↑ | Chamfer ↓ | Closed meshes |
|---|---:|---:|---:|---:|---:|
| Earlier release, S2 | 64 | 0.007975 | 0.8068 | 0.02017 | 15/30 |
| Repeat the earlier settings | 64 | 0.007974 | 0.8071 | 0.02016 | 15/30 |
| Initialize all scales equally, S3 | 64 | 0.007935 | 0.8111 | 0.01996 | 15/30 |
| Raise the base learning rate from 0.001 to 0.008 | 64 | 0.003534 | 0.9303 | 0.01554 | 20/30 |
| Add surface-normal loss with weight 0.01 | 64 | 0.003445 | 0.9358 | 0.01532 | 22/30 |
| Increase the anchor count | 512 | **0.001893** | **0.9679** | **0.01444** | **29/30** |

At 64 anchors, changing the initialization alone reduced MAE by 0.5% and improved six files. The full 64-anchor training recipe reduced MAE by 56.8%. Increasing the anchor count then brought the reduction to **76.3%** relative to the published score. These changes are conditional on their order. The larger model does more work in each step.

The [original ten files](../manifests/thingi10k.json) belong to **three source designs**. One design also appears in the development split. The table gives each file equal weight after averaging its seeds, as in the original study. Giving the three designs equal weight instead yields 0.0072145 and 0.0017179, a 76.2% reduction. The small number of related designs makes this a descriptive comparison.

[All stages, including the compact models](../results/comparison_original.csv) · [Per-file scores and design IDs](../results/comparison_files.csv) · [Query construction](data_protocol.md)

## Cross-check on 20 distinct designs

We applied the earlier settings to the same 20 designs as the [landmark study](landmarks.md). None shares a source design with the original files. These are additional comparisons on an existing evaluation set. Each field is fitted to one known surface, so these scores measure reconstruction at unseen coordinates on that surface.

| Recipe | Anchors | MAE ↓ | Volume IoU ↑ | Chamfer ↓ | Designs with lower MAE than the earlier recipe |
|---|---:|---:|---:|---:|---:|
| Earlier S2 | 64 | 0.009448 | 0.7980 | 0.02018 | — |
| Final S3 | 64 | 0.004390 | 0.8985 | 0.01578 | 20/20 |
| Final S3 | 512 | **0.002408** | **0.9429** | **0.01386** | 20/20 |

The 512-anchor fit reduced MAE by **74.5%**. The mean paired change was −0.007040 with a 95% bootstrap interval of [−0.008175, −0.005951]. We averaged the three matched seeds within each design, then resampled designs within the five face-count bands 5,000 times. No training seeds are counted as independent designs.

For a separate check, we also trained S2 with the **same** rate, normal targets and 512 anchors as S3. Its MAE was 0.002726. Under those settings S3 improved MAE by 11.7% and won on 16 of 20 designs. In the compact family, L4 at 512 anchors reached 0.003845 against 0.011390 for the earlier 64-anchor L2 recipe.

[Model means](../results/comparison_independent.csv) · [Original recipe on the 20 designs](../results/earlier_recipe.json) · [Earlier settings](../configs/experiments/earlier_recipe.yaml) · [Matched settings](../configs/experiments/architecture_check.yaml)

## Reproduce a pair

After [installation](../README.md#start-here), these commands retrieve one verified mesh and compare each refit with its own recorded results. The original published score remains separate from the repeat.

```bash
python scripts/replay_fit.py --study original_budget --shape-id 37620 --model S2 --k 64
python scripts/replay_fit.py --study original_final --shape-id 37620 --model S3 --k 512
```

The supplementary matrices use the [same training implementation](https://github.com/Lechen3438/moe-sdf/tree/0a009f5131adccbbc4ebac6c40c8c28089d0307b/src/moe_sdf) as the frozen release. Their summaries are separate from the primary study ledger. Run `python -m moe_sdf.comparison` to format the three supplementary tables from the saved per-fit records. The [reproduction commands](../README.md#optional-version-comparison) include all five additional matrices.
