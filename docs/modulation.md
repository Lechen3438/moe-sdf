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

These are development scores on five files. The [held-out run](#held-out-results-on-ten-primary-designs) repeats every variant.

## Held-out results on ten primary designs

[modulation_eval.json](../results/modulation_eval.json) and [modulation_eval_rate.json](../results/modulation_eval_rate.json) hold 450 fits on the ten primary designs used for the conditional experts in [subset.json](../results/subset.json). They use test queries, three seeds and 64 random anchors. All completed. Every variant that was run is listed. The reruns of B1 and D0 reproduce the recorded means of 16.69 and 10.17, with a largest per-design gap of 0.008. MAE is multiplied by 1,000. Intervals are 95% and resample designs within face-count bands 5,000 times.

| Model | MAE at base rate | MAE at five-fold rate | Volume IoU, best rate | Weight on 16 nearest | Unused experts |
|---|---:|---:|---:|---:|---:|
| B1, no gate | 16.69 | | 0.644 | 29.1% | 0.0 |
| I0, planes only | 75.35 | | 0.361 | 99.8% | 0.0 |
| D0, shared scale from 0.2 | 10.17 | 10.25 | 0.782 | 94.4% | 1.8 |
| MF, fixed scale at $r_K$ | 13.35 | | 0.737 | 99.6% | 2.9 |
| MI, shared scale from $r_K$ | 12.89 | 11.90 | 0.744 | 99.5% | 2.7 |
| MP, scale per anchor | 12.44 | 10.58 | 0.757 | 94.9% | 2.9 |
| MA, tangential and normal | 14.11 | 14.92 | 0.740 | 99.5% | 2.9 |
| MAP, both per anchor | 11.84 | 9.35 | 0.802 | 94.8% | 3.1 |
| MM, monotone network | 11.17 | | 0.765 | 85.2% | 1.9 |
| MK, 16 nearest | 12.90 | | 0.742 | 100.0% | 2.6 |

| Comparison | MAE difference | Interval | Designs improved |
|---|---:|---|---:|
| MK minus MI | +0.008 | [−0.008, +0.024] | 4 of 10 |
| MP, five-fold minus base rate | −1.860 | [−3.188, −0.532] | 10 of 10 |
| MAP, five-fold minus base rate | −2.488 | [−3.666, −1.309] | 10 of 10 |
| MI, five-fold minus base rate | −0.995 | [−2.106, +0.145] | 8 of 10 |
| D0, five-fold minus base rate | +0.084 | [−0.019, +0.186] | 6 of 10 |
| MAP minus MP, five-fold rate | −1.228 | [−1.464, −0.993] | 10 of 10 |
| MAP minus MI, five-fold rate | −2.546 | [−3.444, −1.648] | 9 of 10 |
| MAP at five-fold rate minus D0 | −0.817 | [−1.990, +0.342] | 9 of 10 |
| D0 minus MI, base rate | −2.724 | [−5.365, −0.080] | 6 of 10 |
| MM minus MI | −1.724 | [−4.631, +1.219] | 3 of 10 |

- **Sparse routing held up.** Keeping the 16 nearest anchors changed MAE by 0.008 with an interval of [−0.008, +0.024].
- **The rate effect belongs to per-anchor scales.** MP and MAP improved on all ten designs at the five-fold rate. The intervals for the shared scales include zero.
- **Per-anchor anisotropy beat per-anchor isotropy on every design.** MAP at the five-fold rate reached 9.35 and the highest volume IoU, 0.802. Its 0.82 lead over D0 covers nine of ten designs, and the interval includes zero.
- **A shared anisotropic gate did not help.** Its normal scale ended 0.88 to 0.93 times its tangential scale. In MAP the smallest and largest ratios in a fit averaged 0.33 and 1.82.
- **Starting at the anchor spacing is too narrow.** D0 starts at 0.2, about $1.9\,r_K$ here, and is 2.72 below MI. The spacing-relative default needs a larger multiple.
- **The monotone gate reversed.** It was worst on the development files and is 1.72 below MI here, on three of ten designs with an interval that includes zero. Neither result is settled.
- **Geometry alone is far from enough.** The untrained blend has 75.35.

MAP with random anchors is level with the recorded conditional experts on FPS and relaxed anchors, 9.42 and 9.23. The intervals for both differences include zero.

## Not measured yet

- **The other 40 primary designs and later cohorts.** Held-out scores cover ten designs.
- **Separable experts.** S1 and S3 are separable. Every router variant uses conditional experts, so nothing here extends Table 3 of the report.
- **Scale rate at other settings.** Only base and five-fold rates were run, at 64 random anchors.
- **Cached inference.** The L variants do not consume the anisotropic augmentation. The masks and the monotone gate have no cached form.
- **Reference choice.** MI differs from D0 in initial scale, lower bound and distance arithmetic. Compare router variants with MI.
