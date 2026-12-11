# What the all-edge Petz dynamics recovers

## Low-noise target drift on sizes 32 and 40

We evolved the unperturbed target under the fixed buffered generator with equal noise rates 0.02 and radii five through eight. All eight dynamical size/radius combinations satisfy `4r ≤ L`. Bounds below cover global trace distance jointly at 95% confidence. Time is measured in mean updates per edge. The upper limits also cover uncertainty from finite sampling of the endpoint likelihoods. [Large-radius research note](report/ll_stationary_study.pdf) · [All times and radii](data/ll_drift_limits.csv)

| Size | Radius-five drift at time 8 | Radius-eight drift at time 4 | Radius-eight drift at time 8 | Isolated rotation at time 4, radius eight |
| ---: | ---: | ---: | ---: | ---: |
| 32 | ≥ 0.4041 | ≤ 0.0420 | ≤ 0.0763 | ≤ 0.1514 |
| 40 | ≥ 0.4489 | ≤ 0.0628 | ≤ 0.1086 | ≤ 0.1615 |

At a drift tolerance of 0.05, radius eight passes on both sizes at times one and two, and also at times three and four on size 32. At time eight, radii five and six fail at both sizes, while the intervals for radii seven and eight still straddle the threshold. These checkpoint comparisons leave the minimum radius for holding through time eight unresolved. The stationary-input trajectories also yield a bound on dissipation of the original rotation. Its initial global distance is at least 0.6658, so both sizes lose more than three quarters of the initial distance by time four. [Rotation and recovery figures](figures/ll_large_radius_rotation.pdf) · [Likelihood and path-overlap derivation](report/ll_planted.md)

The limiting state has a separate obstruction. Every tested patch admits exterior winding strings that flip each logical parity while preserving the syndrome. The unique limiting population law therefore has two conditionally uniform logical bits. An explicit low-noise decoder-failure bound gives limiting drift greater than 0.7499999992 on both sizes. The measurements constrain early holding times and leave the onset time of this logical randomization open. [Logical-symmetry proof and contour count](report/ll_contour.md)

The main forward, single-history, repeated-endpoint, guided and planted batches used 170, 1,178, 2,571, 5,664 and 2,355 summed worker-seconds respectively. These are elapsed times summed over concurrent batches. The full-matrix cross-check agreed with all 24 sampled evolved log probabilities within $9.1\times10^{-13}$. Static all-edge averages show a strong drop in conditional information with radius. Their rare-event trace-speed estimates had too much uncertainty to resolve the holding criterion. [Numerical checks](data/ll_endpoint_validation.csv) · [Static measurements](report/large_kl.md)

![Global stationary-input drift for radii five through eight](figures/ll_large_radius_drift.png)

## Exact recovery under the unbuffered generator

A CPTP disturbance on a correctable edge set has zero overlap with every purely logical coherence sector of the noisy pure codeword. Each exact update preserves that restriction. The population gap, finite-energy bound on other coherences and a local warmness estimate give a recovery time uniform in system size for fixed support, fixed positive noise rates and fixed accuracy. This conclusion holds in the asymmetric rectangles with slow global mixing and on the putative critical lines. The proof and its constants appear in Eq. (2) of the [report](report/recovery.pdf).

The exponential bound is one-sided. Observed decay exponents and crossing times can depend strongly on size, noise orientation and disturbance. The finite-range generator uses a different conditional distribution at every edge and can move equilibrium appreciably.

## What happens to the original disturbance?

We compared the evolved perturbed input directly to the evolved target on every `L=8,12,16`, `r=1,2,3,4` combination, for both `pX=pZ=0.02` and `0.20`. The bath ran continuously with rate one per physical edge. The primary perturbation was a horizontal π/2 rotation about Y. A 30% bit flip gave a diagonal control. Bounds below refer to global trace distance and hold simultaneously across the combined grid. The primary holding test requires recovery error and stationary-input drift at most 0.05 at each of `t=4,8`. The CSV also covers checkpoints to `t=16` and tolerances 0.10, 0.20 and 0.25. [Research note](report/buffer_radius_study.pdf) · [Per-cell bounds](data/buffer_distance_limits.csv) · [Radius decisions](data/buffer_radius_thresholds.csv)

| Coherent rotation, low noise, L = 16, r = 4 | Recovery error | Stationary-input drift | Isolated disturbance |
| --- | ---: | ---: | ---: |
| t = 0 | [0.6675, 0.6895] | 0 | [0.6675, 0.6895] |
| t = 4 | ≥ 0.1745 | ≥ 0.2821 | ≤ 0.1076 |
| t = 8 | ≥ 0.3251 | ≥ 0.3850 | ≤ 0.0599 |
| t = 16 | ≥ 0.5050 | ≥ 0.5536 | ≤ 0.0487 |

At low noise, all four radii fail target accuracy at both larger sizes on the primary holding test. At size 8, only radius four remains possible, and its patch wraps around the torus. At physical high/high noise the isolated disturbance falls below 0.05 at every radius and size by time 8. Independent higher-count measurements nevertheless exclude radius two at all sizes from stationary-input drift alone. At `p=0.20,L=8,r=4`, the refined drift-only pointwise intervals are [0.0334, 0.0541] and [0.0296, 0.0617] at times 4 and 8. The 0.05 threshold remains open. At radius four the joint upper bounds on the peak of both target errors at the two checkpoints are 0.0889, 0.0776 and 0.1078 for sizes 8, 12 and 16. [Separate recovery curves](figures/buffer_time_recovery.pdf) · [Separate drift curves](figures/buffer_time_drift.pdf) · [Separate disturbance curves](figures/buffer_time_disturbance.pdf)

![Classification by radius and size at the two target-accuracy checkpoints](figures/buffer_radius_decisions.png)

**A finite-size change is resolved at a looser tolerance.** At low noise and tolerance 0.25, radius four is the minimum positive successful radius on size 8. On size 16 every tested radius fails. This comparison also holds for any tolerance from 0.2446 to 0.3850 under the joint bounds. We chose this tolerance range after inspecting the simultaneous intervals. Wrapping on size 8 affects its interpretation. [Checkpoint peak bounds](data/buffer_holding_peaks.csv)

**Scaling.** Excluding all radii up to a given value places the minimum above that value. A radius that passes supplies an upper limit. We did not fit a slope to unresolved minima. Uniform exponential decay of the one-edge conditional information would give a logarithmic sufficient radius for drift. The numerical exclusions provide neither a matching lower law nor evidence for a particular asymptotic size dependence. The low-noise extension above addresses nonwrapping radii five through eight. Tighter bounds near 0.05 would further constrain the minimum. [Annular information and the global drift bound](report/path_kl.md)

**Precision and cost.** The time curves show upper and lower limits from coupling, held-out measurements and history-register trace norms. The inner-sampling gap can dominate the outer standard error, especially after many updates. Deterministic full-state validation includes the coherent channel and all three comparisons. In this run a full two-state history calculation took roughly 2–70 seconds per size/rate/radius/time cell with 2 and 8 inner histories, sharing the same draws. A 16,384-pair confirmation at one time took 30–278 seconds per setting. Refinements use more histories and record independent-shard timings. [Validation](data/global_paths_validation.csv) · [Coupling derivation](report/coupling_bounds.md) · [Measurement design](report/buffer_measurements.md) · [Scalar drift inference](report/scalar_drift.md)

## Exact recovery and the global gap

| Horizontal reset | First sampled time with D ≤ 0.1 / 0.05 / 0.01 | D at t = 8 |
| --- | --- | --- |
| L = 3, (0.02, 0.02) | 2 / 4 / 8 | 0.000288 |
| L = 4, (0.5, 0.02) | 2 / 4 / 4 | 0.000093 |
| L = 4, (0.02, 0.5) | 8 / 32 / 128 | 0.095201 |

These are deterministic global trace distances from occupied offset blocks. In the final row a horizontal coherent Y rotation gave D = 0.000068 at time 8. The reset's population contribution to the weighted error was below 3e-8 by time 16. Its coherence persisted. Over times 64–128 its effective log-distance slopes were 0.0949, 0.0594 and 0.0281 at L = 2, 3 and 4, respectively. A fit to the initial descent would miss this tail. The exact L = 6 trajectory pilot at (0.02, 0.5) gave reset-edge Z = 0.089 ± 0.051 at time 8. Its pointwise 95% interval includes zero. The matched L = 4 deterministic value was 0.1862. [Absolute and normalized traces](data/dynamics_uniform.csv) · [Thresholds, certified E2/2 crossings and finite-window slopes](data/dynamics_summary.csv) · [Large-size observable comparison](data/reverse_check.csv)

![Asymmetric reset recovery through time 256](figures/asymmetric_reset.png)

A separate nonlocal calculation selected the sector that switches the X-induced observed logical bit at (0.495, 0.02). Its minimum decay rates were approximately 0.16987, 0.13787 and 0.04816 on L = 2, 3 and 4. The reduced eigenproblem gives an algebraic bracket with a numerical lower endpoint and an upper endpoint differing by at most 2.1e-8 on these sizes. The supplied gap note establishes the exponential asymptotic obstruction in this rectangle. Three sizes alone could not determine that asymptotic scaling. [Logical-sector comparison](figures/logical_sector.pdf) · [Eigenpair and witness data](data/logical.csv)

All ten requested pairs and all four disturbances plus identity were run at L = 2 and 3. Full quantum distances at L = 4 use the single-uniform-species reduction for the two additional asymmetric axis pairs. Exact bit-flip distances at L = 4 cover all ten requested pairs. At maximal noise exact dynamics depolarizes each edge; the reset and damping controls follow exponential decay with unit rate and the rotation leaves the target unchanged. For the L = 4 two-edge reset and four-edge entangling rotation, independent forward paths measure local observables. Each of the supports passed the logical-shift check. [Recovery by size](figures/exact_recovery.pdf) · [Population and coherence contributions](figures/quantum_sectors.pdf) · [Multi-edge data](data/multiple_edges.csv)

## Finite range can change the target

At L = 4 and (0.5, 0.02) the radius-one bath produced D = 0.75154 at t = 8 on a stationary input and 0.75602 after a reset. The corresponding radius-two values were 0.04473 and 0.04499. We sampled 49 times on [4, 16] and used trace-speed contraction to bound the possible excursions between samples. Radius two was the minimum tested that met D ≤ 0.05 for both inputs over that window. Its maximum upper envelopes were 0.04941 for the reset and 0.04483 for stationary input, evaluated in double precision. Radius two on L = 4 exceeds the theorem's stipulated radius range. At (0.02, 0.02) and (0.109, 0.109) on L = 4, a single-species measurement alone gave stationary-input D ≥ 0.75154 and ≥ 0.43720, respectively, for r = 1 at t = 8 (rounded values). [Holding data](data/holding_summary.csv) · [Species marginal distances](data/buffer_marginals.csv)

![Recovery and stationary-input drift](figures/buffered_recovery.png)

An earlier local diagnostic measured individual plaquettes. On L = 12 at (0.02, 0.02), the stationary-input mean plaquette at t = 16 was 0.72922 ± 0.00263 at r = 1 and 0.82086 ± 0.00261 at r = 2, against target 0.84935. Half the measured discrepancy gives a statistical lower bound on global D. Even at r = 2 it was 0.01425 ± 0.00131. The matched global experiment above also resolves changes distributed across the entire lattice. [Drift data](data/sampling_drift.csv)

## Annular conditional information

For a horizontal core and full exterior the CMI equals the orbit-averaged KL divergence between the full and buffered resampling probabilities. Each saved estimate includes both outcomes of a binary species conditional. The two species add. Erasing the exterior sets its physical noise rates to one half.

At (0.02, 0.02), ordinary target sampling often missed the rare configurations that carry most of the information beyond the first buffer. Stratification on the number of nearby physical errors recovered the following finite-window measurements. Uncertainties are one standard error.

| L | CMI at r = 1 (nats) | CMI at r = 4 (nats) | Effective exponential length, r = 1–4 |
| --- | --- | --- | --- |
| 16 | 0.13618 ± 0.00325 | 0.001874 ± 0.000267 | 0.709 ± 0.012 |
| 24 | 0.12927 ± 0.00753 | 0.001536 ± 0.000367 | 0.691 ± 0.027 |

![Stratified low-noise conditional mutual information and rare-event concentration](figures/cmi_stratified.png)

The common length and the paired-radius fit residuals favor an exponential over this window. At L = 24, r = 6, one draw supplied 62% of the mean. At L = 32 the ordinary budget was only 64 configurations per species per rate. Neither tail can establish uniform annular FML. At p = 0.109 on L = 16 the log-linear slope across radii 1–4 gave a much longer effective length of 2.77 (paired bootstrap 95% interval 2.30–3.40). At p = 0.20 it was 0.84 (0.80–0.89). The near-transition L = 24 points admit a good finite-window power-law fit. At p = 0.495 the estimates from extensive log probabilities were below the study's conservative 1e-20-nat reporting floor. No HH length is extracted. [Semilog comparison](figures/cmi.pdf) · [Log-log comparison](figures/cmi_loglog.pdf) · [Effective lengths](figures/cmi_length.pdf) · [Independent species and asymmetric pairs](data/cmi_pairs.csv)

## What sampling can resolve

At (0.2, 0.2) on L = 4, a 16-replica calculation after a rotation gave squared global KMS errors of 0.005410 ± 0.000249 at t = 0.5 and 0.000400 ± 0.000173 at t = 1. The signed estimate at t = 2 was −0.000028 ± 0.000151. For buffered reset dynamics at t = 8 the global estimate also failed to resolve the signal. The finite-inner trace-norm estimate remained high even at 64 walks per matrix entry in the L = 2 deterministic comparison. The repo retains signed values, path-weight diagnostics, sample sizes and intervals. [Sampling supplement](report/sampling.md) · [Nested trace-norm comparison](data/nested_trace.csv)

## Cost, reproducibility and remaining questions

- Full L = 3 evolution uses 262,144 entries per occupied offset. Representative three-channel exact plus buffered comparisons took 18–23 seconds per noise pair. A direct full L = 4 sector would need over 4.29 billion entries. The L = 4 symmetry reductions avoid this allocation. [Run timings](data/dynamics_l3.timings.csv)
- Positive strip contraction took about 4.5 ms per uncached L = 8 label and 90 ms at L = 10, with about 12.6 MB peak traced allocations on the latter benchmark. Against positive contraction the signed Pfaffian differed by at most 7.2e-14 in log probability on 384 full and inhomogeneous comparisons. Its dense skew workspace at L = 32 is 128 MiB per active worker. The L = 32 ordinary CMI jobs took about 13–28 seconds per rate and species with 64 independent samples and up to six radii. [Oracle benchmarks](data/oracle_benchmark.csv) · [Pfaffian checks](data/pf_crosscheck.csv) · [CMI timings](data/cmi.csv)
- The numerical uncertainties in fitted lengths are conditional on the fit window and estimator. Deterministic slopes have no sampling error; the summary includes early and late subwindows to expose drift in the fitted rate. Tests check phases, full physical-basis Petz updates, reversibility, weighted contraction, analytic controls, margins and comparisons against stochastic methods. [Test and reproduction commands](README.md#run-locally)
- The next computational priorities are variance reduction for general-noise global quantum distance and a larger-size comparison of the slow reset and logical sectors. At LL, the rare-event tail beyond four edge steps limits length estimation. A thermodynamic FML proof and a global finite-range holding result at large L require additional evidence. The logarithmic sufficient range cannot be judged optimal from the present radii.
