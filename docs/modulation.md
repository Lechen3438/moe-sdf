# Distance-modulated attention

This page covers the first extension in Problem 2, which asks how attention should depend on the distance from a query to each expert. It lists what the repository measures today, what the router module adds and what remains to be run. [Formulas](method.md#distance-modulation) · [Router module](../src/moe_sdf/modulation.py) · [Tests](../tests/test_modulated_attention.py)

## Measured so far

These results use the built-in Gaussian gates and come from the completed held-out studies. The router variants did not exist when they were run.

| Question | Result | Source |
|---|---|---|
| Does a distance gate reduce attention on far experts? | With 64 anchors, weight on anchors more than 0.5 units away fell from 80.5% without a gate to 17.6% with one shared learned scale (S1). | [Primary study](../results/main_summary.csv) |
| Does it improve accuracy? | S1 reached mean test MAE 0.00879 against 0.01025 for the coordinate MLP on the same 50 designs. | [Primary study](../results/main_summary.csv) |
| Does one scale per anchor help? | S3 reached 0.00848 on the 50 designs and 0.00924 on 20 more. It beat the shared scale on 41 of 50 and 17 of 20 designs. | [Controls](../results/controls_paired.csv) |
| Does a spacing-based initial scale help? | The lead of S3 over the spacing-based initialization on the 20-design replication remains uncertain. | [Follow-up](followup.md) |

The adaptive gate changes its initialization and learning rate as well as its parameter count. [Limits of the evidence](limitations.md#what-the-comparisons-isolate) explains what that contrast can and cannot show.

## Added by the router module

The module implements the gate as a separate component for conditional experts with exact softmax. Earlier model IDs keep their code path and their resolved settings.

| ID | Gate | Question it answers |
|---|---|---|
| MI / MF | Shared Gaussian scale, learned / fixed, starting at the anchor spacing | Does learning the scale matter? |
| MP | One Gaussian scale per anchor | Do scales follow local spacing or curvature? |
| MA / MAP | Separate tangential and normal scales, shared / per anchor | Does the gate become narrow along the surface and wide along the normal? |
| MM | Monotone network of distance | How much does a Gaussian shape cost? |
| MK | Shared Gaussian restricted to the 16 nearest anchors | How much accuracy does sparse routing lose? |
| I0 | Fixed Gaussian blend of tangent planes, no learned content or residual | How far does geometry alone go without training? |

Lengths are multiples of the median nearest-anchor distance $r_K$, so one setting carries across anchor counts. The module also provides distance and nearest-anchor masks, the augmented query and key vectors that a cached linear path needs, and routing diagnostics. Every evaluation now writes `diagnostics.json` with attention entropy, effective expert count, weight on the nearest 1, 4 and 16 anchors, weight beyond $3\,r_K$, the Gini coefficient of expert usage, the count of unused experts and the learned scales over $r_K$.

## Check it

```bash
python -m pytest -q tests/test_modulated_attention.py
moe-sdf run-matrix --config configs/experiments/modulation_smoke.yaml --dry-run
```

The tests cover normalization, reduction to plain softmax, the augmented inner-product identities in FP32 and FP64, the tangent-plane blend, monotonicity, both masks, input gradients, the anisotropic direction, invalid inputs, state loading without anchors and the single-expert case. Three more fit, restore and evaluate MA, MK and I0 on the analytic sphere.

## Development results

[modulation_dev.json](../results/modulation_dev.json) holds 165 fits: 11 models on the five development files with three seeds and 64 random anchors. All completed and every mesh extraction succeeded. Scores use validation queries. Each value averages seeds within a file, then files. Two of the five files share a source design. Reproduce with `python scripts/run_shards.py modulation_dev --workers 5 --parts 5`.

| Model | MAE | Change from MI | Files better than MI | Volume IoU | Effective experts | Weight on 16 nearest | Weight beyond $3\,r_K$ | Unused experts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1, no gate | 0.02260 | +75.3% | 0 of 5 | 0.544 | 45.4 | 0.327 | 0.854 | 0.3 |
| D0, shared scale from 0.2 | 0.01201 | −6.8% | 4 of 5 | 0.696 | 5.0 | 0.958 | 0.323 | 7.0 |
| D1, adaptive scales | 0.01167 | −9.5% | 3 of 5 | 0.704 | 6.1 | 0.922 | 0.363 | 5.1 |
| MI, shared scale from $r_K$ | 0.01289 | | | 0.677 | 3.4 | 0.993 | 0.208 | 6.0 |
| MF, fixed scale | 0.01297 | +0.6% | 2 of 5 | 0.677 | 3.3 | 0.994 | 0.199 | 6.2 |
| MP, scale per anchor | 0.01244 | −3.5% | 3 of 5 | 0.688 | 4.0 | 0.954 | 0.288 | 5.4 |
| MA, tangential and normal | 0.01294 | +0.4% | 2 of 5 | 0.677 | 3.3 | 0.991 | 0.205 | 6.1 |
| MAP, both per anchor | 0.01219 | −5.4% | 3 of 5 | 0.693 | 4.1 | 0.952 | 0.287 | 5.4 |
| MM, monotone network | 0.01404 | +8.9% | 1 of 5 | 0.682 | 12.2 | 0.840 | 0.459 | 1.0 |
| MK, 16 nearest | 0.01292 | +0.2% | 2 of 5 | 0.675 | 3.3 | 1.000 | 0.198 | 5.6 |
| I0, planes only | 0.07505 | +482.1% | 0 of 5 | 0.397 | 5.0 | 0.998 | 0.122 | 0.0 |

The standard deviation of MAE across seeds within one file is about 0.001 for the gated models. With five files, the differences among gated variants are within that noise. Treat the ordering below MI as unresolved.

- **Any gate helps.** Every learned gate roughly halves MAE relative to B1 on all five files.
- **Learning one shared scale changed little.** MI moved its scale from $r_K$ to $1.03\,r_K$ and scored within 0.6% of the fixed MF.
- **Per-anchor scales are mixed.** MP and MAP lowered MAE on three files and raised it on the other two.
- **The anisotropic gate did not widen along the normal.** MA ended with a normal scale 0.94 times its tangential scale and matched MI. The scales barely moved at the base learning rate. The [rate control](#scale-learning-rate) repeats the comparison.
- **Restricting to 16 nearest anchors cost nothing measurable.** MI already places 99.3% of its weight there. MK changed MAE by 0.2% and Chamfer distance from 0.0265 to 0.0269.
- **The monotone network was worse.** MM spread weight over 12 experts and raised MAE on four files.
- **Geometry alone is far from enough.** I0 has six times the MAE of MI.
- **Gating leaves more experts unused.** About 5 to 7 of 64 anchors have mean weight below $10^{-4}$ with a Gaussian gate, against 0.3 without one.
- **A wider starting scale may be better.** D0 and D1 end near $1.45\,r_K$ and score 7% to 9% below MI. Initial scale, lower bound and scale learning rate all differ between them and MI.

### Scale learning rate

[modulation_rate.json](../results/modulation_rate.json) repeats five models with the scale parameters at five times the base rate, the setting S2 and S3 use. It holds 75 fits on the same files, seeds and anchors. All completed.

| Model | MAE at base rate | MAE at five-fold rate | Change | Files improved |
|---|---:|---:|---:|---:|
| D0, shared scale from 0.2 | 0.01201 | 0.01229 | +2.3% | 2 of 5 |
| MI, shared scale from $r_K$ | 0.01289 | 0.01262 | −2.1% | 4 of 5 |
| MP, scale per anchor | 0.01244 | 0.01161 | −6.7% | 5 of 5 |
| MA, tangential and normal | 0.01294 | 0.01271 | −1.8% | 4 of 5 |
| MAP, both per anchor | 0.01219 | 0.01045 | −14.3% | 5 of 5 |

- **The rate matters for per-anchor scales.** MP and MAP improved on every file. The models with one or two shared scales changed by about 2% in either direction.
- **Per-anchor anisotropic scales gave the lowest error.** At the five-fold rate MAP is 17.2% below MI, lower on four of five files, and below MP on all five. It is also below D1 at 0.01167, which uses the same rate.
- **No common direction emerged.** The shared anisotropic gate ended with a normal scale 0.87 times its tangential scale and matched MI. In MAP the ratio ranged from 0.37 to 1.88 across anchors with a mean of 0.93. The gain comes from anchors choosing different shapes.

These are development scores on five files, and MAP was identified on them. A held-out cohort has to confirm it before it supports a claim.

## Not measured yet

- **Held-out designs.** The router variants have development scores only. None has been fitted to the 50-design study or any later cohort.
- **Per-anchor anisotropy on held-out designs.** MAP at the five-fold rate is the candidate to confirm.
- **Scale rate at other settings.** Only base and five-fold rates were run, at 64 random anchors.
- **Cached inference.** The L variants do not consume the anisotropic augmentation. The masks and the monotone gate have no cached form.
- **Reference choice.** MI differs from D0 in initial scale, lower bound and distance arithmetic. Compare router variants with MI.
