# Measuring trace-distance lower bounds on the buffered dynamics

These experiments use the channel `M(ρ)=0.7ρ+0.3 X_e ρ X_e` on the horizontal edge at the origin. All three states remain diagonal in complete stabilizer labels. A binary measurement of these labels has trace distance equal to the absolute difference of its two outcome probabilities. This gives a lower bound on global trace distance. Our measurements include whole-lattice functions, making them sensitive to small systematic changes repeated over many checks.

![Perturbed input compared to target](../figures/observed_recovery.png)

![Stationary input compared to target](../figures/observed_drift.png)

![Perturbed compared to stationary input](../figures/observed_disturbance.png)

Each solid curve connects signed probability differences for a separately selected binary measurement at each time. Bars show ±1.96 paired standard errors for that signed measurement. The magnitude of its population mean lower bounds global distance. Negative estimates and points consistent with zero can occur on the independent evaluation set. Dashed curves in the disturbance figure are pointwise 95% upper confidence bounds from coupling. Hollow diamonds in the high/high drift panel mark the independent 16,384-path measurements at time eight. Black stars are independent orbit estimates of the full initial distance. The CSV contains finite-sample lower confidence bounds for individual comparisons and for all 504 comparisons jointly.

The full drift measurements at time 16 separate the low-noise states strongly even when the isolated disturbance has dissipated. At radius three, simultaneous global drift lower bounds were 0.624, 0.828 and 0.943 at sizes 8, 12 and 16. At radius four they were 0, 0.359 and 0.583. The size-eight radius-four region wraps around the torus. At sizes 12 and 16 all four radii thus failed a global tolerance of 0.1 on any holding grid containing time 16. A small or unresolved drift measurement does not identify a globally successful radius.

## Three distinct comparisons

For one paired realization let S be the label in the undisturbed evolution, F that in the forced-X evolution at the same time, and T the original unperturbed target draw. The two evolutions share edge clocks and an ancillary Z species. Their marginals implement the actual all-edge buffered generator. Write w(x) for the indicator of a set of measured labels. Estimate the signed gaps by independent-realization averages of the following quantities.

| Comparison | Quantity per realization |
| --- | --- |
| Recovery | 0.7 w(S) + 0.3 w(F) − w(T) |
| Drift | w(S) − w(T) |
| Disturbance | 0.3 [w(F) − w(S)] |

The disturbance term cancels the drift for every linear observable. Choosing a common signed observable for both histories and then comparing their expectations implements this linearity. The three measurements may be different because the three target distances optimize over different pairs of states. Subtracting the recovered and drift trace distances would instead give only a reverse-triangle lower bound.

At time zero the optimal distance for the flip channel can be estimated directly. On each binary X orbit the shift interchanges the two probabilities, whose absolute relative imbalance is tanh(|log q(s)/q(s+H_e)|/2). Sampling the orbit via a target draw weights it automatically by its orbit mass. The global initial distance is 0.3 times the mean imbalance, independent of the untouched Z distribution. `observed_initial.csv` uses homology-resolved torus Pfaffians for 4096 independent target draws per size and noise value.

## Held-out global measurements

For each size, rate, radius, time and comparison, 1638 paired rows choose a binary measurement and the remaining 2458 evaluate it once. The confirmatory paths come from an independent seed after prototype experiments. Paths are shared across observation times, so estimates at different times may be correlated. Sharing a target sample across radii likewise affects cross-radius comparisons.

Allowed features of each species include its measured logical parity, syndrome counts, nearby check products, isolated defects, pair counts in fixed shells, deterministic nearest-pair correction length and its resulting logical parity. The correction enters only the measurement function. We keep every label and evolve the original unrestricted target. We include a central X conditional at radius four, and the sum over edges of ratios of the current and comparison-radius conditional probabilities. The other radius is four, except at radius four where it is three. These ratios define a function of the labels independent of how the labels were sampled. Additional features sum the corresponding translation-averaged quantities of the two species.

The training set selects a threshold per feature and a threshold on one regularized linear discriminant. We retain the signed event with largest training gap. All tests act on syndrome bits, raw measured logical bits or ratios that factor through these labels. The probability oracle maps a physical-error representative to a label-dependent conditional probability. The evaluation errors are across independent paired rows after fixing the chosen event. A single event cannot upper bound the physical distance. As bulk effects and the local disturbance may have different best events, bounds in the three plots can have very different tightness.

For finite-sample one-sided lower confidence bounds, each difference of two event indicators has positive and negative categories. Bound the positive category probability below and the negative category probability above with exact one-sided binomial Clopper–Pearson limits. A union bound over these two tails and the two weighted terms when needed gives the `lower95` column. `lower_simultaneous` additionally splits 0.05 over three comparisons × 24 settings × seven times. Neither calculation requires independence between terms of the paired contrast. `observed_simple.csv` contains signed differences for three fixed normalized observables, including the joint density of star and plaquette defects.

## Diagonal witnesses for a coherent rotation

For a physical Y rotation through π/2, the diagonal entries of the initial state are one half original and one half jointly Y-shifted populations. The coherence entries have nonzero offset, which each buffered update preserves. Under each clock event the conditional on the population orbit factorizes into X and Z conditionals. Summing over the Z label commutes with the dynamics of the X label. Consequently the marginal X population of the evolved rotated state is exactly the half mixture of the stationary and forced-X histories. Its single-species witnesses supply rigorous lower bounds for the global quantum distances, including any surviving coherences. The operator chosen for each comparison discards the entire Z label.

The same held-out procedure was applied on the X-only features, with weight 0.5 for the pulse and without the conditional-ratio score. An independent deterministic L=2 test checks the marginal identity including coherent evolution. At p=0.02, radius four, and t=16, this one measurement excluded global recovery to within 0.1 for both the L=12 and L=16 coherent disturbances. The simultaneous lower confidence bounds on recovery distance were 0.190 and 0.374, respectively. The 95% simultaneous limits in this file cover the family of 504 quantum witness comparisons.

## Higher-count stationary drift check

At p=0.20 we froze the time-eight drift measurements selected on the original 1638 training rows. We evaluated each on 16,384 newly sampled target and evolved-target pairs, for all three sizes and radii two through four. The two labels in a pair share an initial state. The 147,456 new pairs are independent of the training data. Each entry below gives the signed gap ± one standard error, followed in parentheses by its lower limit on global drift at 95% confidence simultaneously across these nine confirmations. [Frozen measurement coefficients](../data/observed_confirm_witnesses.json) · [Counts and confidence limits](../data/observed_confirm.csv)

| L | Radius 2 | Radius 3 | Radius 4 |
| --- | --- | --- | --- |
| 8 | 0.0911 ± 0.0055 (0.0724) | 0.0328 ± 0.0055 (0.0140) | 0.0117 ± 0.0054 (0) |
| 12 | 0.1057 ± 0.0054 (0.0871) | 0.0350 ± 0.0055 (0.0163) | −0.0076 ± 0.0052 (0) |
| 16 | 0.1625 ± 0.0054 (0.1440) | 0.0523 ± 0.0055 (0.0336) | 0.0011 ± 0.0054 (0) |

These measurements exclude a global stationary-input tolerance of 0.05 for all three sizes at radius two and time eight. They detect positive drift at radius three but leave its relation to 0.05 unresolved, including at size 16. At radius four the measurements yield zero lower limits. Assessing success there requires an independent global upper bound.

## Reproduction

Run from the repository root. Temporary paired labels use about a few hundred MB and can be regenerated from the public seeds.

```bash
python3 -m scripts.run_coupling --config configs/observed_paths.json --out data/observed_paths.csv --raw /tmp/petz_observed_paths
python3 -m scripts.run_observed --raw-dir /tmp/petz_observed_paths
python3 -m scripts.run_observed_rotation --raw-dir /tmp/petz_observed_paths
python3 -m scripts.run_observed_confirm --raw-dir /tmp/petz_observed_paths
python3 -m scripts.run_observed_initial
python3 -m scripts.plot_observed
python3 -m pytest -q tests/test_observed.py
```
