# Reading the data

All times use rate one per physical edge. Probabilities include both values of the unobserved homology bit. Concentrations and uncertainties are dimensionless except for the annular information, which is in nats. Each run script names its CSV columns and configuration.

## Low-noise stationary-input experiment

The primary dynamical sweep uses sizes 32 and 40, radii five through eight and equal noise rates 0.02. The 48-row joint table reports lower and upper bounds on target drift plus an upper bound on the isolated rotation at times 1, 2, 3, 4, 6 and 8. At radius eight and time four the drift upper limits are 0.0420 and 0.0628, respectively, rounded outwards. Use the joint table for cross-size, cross-radius or cross-time claims. [Joint limits](ll_drift_limits.csv) · [Method-specific limits](ll_drift_upper_methods.csv)

| File group | Measurements |
| --- | --- |
| `ll_stationary_raw`, `large_kl_reversal*` | Forward and time-reversed stationary path comparisons, with an independent radius-eight confirmation. |
| `ll_holding*`, `ll_endpoint*`, `ll_guided_endpoint*`, `ll_planted*` | Endpoint likelihood and overlap scores. Inner histories at a shared endpoint are dependent. The sampled unit for confidence bounds is the independent outer endpoint. |
| `ll_stationary_witness`, `ll_stationary_geometry`, `ll_stationary_long_pairs`, `ll_stationary_score_witness*`, `ll_contour` | Measurement counts, decoder checks, fitted observables and analytic contour controls for drift lower bounds and auxiliary diagnostics. |
| `large_kl_bounds`, `large_kl_outer.csv.gz`, `large_kl_validation` | All-edge conditional information, initial trace-speed estimates and independent checks of both full and buffered probabilities. The static grid has 14 nonwrapping cells spanning sizes 20–40. |

The plotting command reads the committed raw scores and tabulated measurements. The full driver writes regenerated packed trajectories to a fresh temporary directory and prints its path. [Reproduction driver](../scripts/reproduce_ll_study.sh) · [Methods and figures](../report/ll_stationary_study.pdf)

## Earlier experiments

| Files | Contents |
| --- | --- |
| `dynamics_l2`, `dynamics_l3`, `dynamics_l3_extra` | Deterministic full-label offset evolution. Edge 0 is horizontal and edge 1 vertical. `D` is trace distance to target, `D_to_exact` compares simultaneous buffered and exact states, and the squared population and coherence columns add to squared `E2`. Blank relative values indicate negligible initial error. |
| `dynamics_pop`, `dynamics_uniform`, `asymmetric_reset_L*` | Exact reductions for a bit-flip disturbance, or a uniform noise species. `D` includes the entire density matrix. The long reset traces go through 256 events per edge on average. |
| `holding_l4`, `buffer_marginals`, `dynamics_summary` | Dense holding-time grid, rigorous species-marginal lower bounds (up to solver precision), and sampled threshold crossings and slopes. First crossings have the resolution of the stored grid. `censored` means the threshold was never observed. |
| `sampling*`, `multiple_edges` | Forward observable expectations and signed backward estimates. CSV columns give the outer count, standard error, pointwise normal interval and sample concentration. Monte Carlo bounds derived from them inherit statistical uncertainty. Forward times within a path are correlated. `sampling_validation` compares to deterministic evolution. |
| `nested_trace` | Trace norm of sampled blocks as the inner count increases, with outer uncertainty, paired differences, and a Frobenius variance estimate. Finite inner sampling biases the trace norm upward in expectation. |
| `logical` | Nonlocal logical-sector variational estimates, numerical eigenpair residuals and algebraic bracket widths. See the report for the direction conventions. |
| `cmi`, `cmi_outer`, `cmi_pairs` | Single-species orbit KL, raw paired-radius samples, and independent species sums. The exact horizontal core is at the center. For size 2–4 the full table sum uses `n=0` as the deterministic flag. Radii above floor(L/4) are geometry checks. Monte Carlo percentile intervals resample whole outer draws. `contribution_ess` is (sum KL)²/sum(KL²), a concentration diagnostic. `seconds_per_job` is cumulative within each size/rate/species job. |
| `cmi_stratified*`, `cmi_strata` | Low-noise stratification, individual stratum statistics and sample-level gzip CSV. Separate species seeds, known binomial weights and paired radii. |
| `cmi_fits`, `cmi_stratified_fits` | Finite-radius log-linear slopes with paired-radius uncertainty. Ordinary fits require both species to pass the concentration and precision cuts. Stratified fits use generalized least squares with the measured covariance. |
| `oracle_benchmark`, `pf_crosscheck`, `*.timings.csv`, companion JSON files | Timings, numerical discrepancies, memory information and environment or seed metadata. Compile and cache initialization affect first-call timings. |

The ordinary LL sampling runs can miss most of the CMI tail. Use the stratified measurements for quantitative LL estimates. Reported sample confidence intervals cannot account for events absent from a finite sample. Values in the HH extensive-log calculation below the reporting floor of 1e-20 nats have been kept for numerical auditing.


## Global distances under the buffered generator

All six size/rate settings use a horizontal perturbed edge and the same rate-one all-edge generator for both inputs. The global table covers every radius 1–4 at times 0, 0.5, 1, 2, 4, 8 and 16. Read `recovery` as perturbed input versus original target, `drift` as evolved target versus original target and `disturbance` as perturbed versus target input after evolution. The rotation is a π/2 rotation about Y. The bit flip applies X with probability 0.3. The shared target-input state is identical for the two comparisons.

| File stem | Interpretation |
| --- | --- |
| `buffer_distance_limits` | Simultaneous 95% global limits for both channels, all metrics and all 168 grid points. Use these for joint claims. A zero lower endpoint or unit upper endpoint may carry little information. |
| `buffer_radius_thresholds` | `radius_statuses` is ordered r = 1, 2, 3, 4. `least_not_excluded` gives a lower limit on the minimum (or >4). `smallest_certified` is an upper limit, empty if no radius passed. `target` checks recovery and drift at every listed sample time. `all` also checks the isolated disturbance. |
| `buffer_holding_peaks` | Two-sided limits on the maximum of recovery and drift at checkpoints 4 and 8. When the `peak_upper` for radius r lies below the minimum lower bound for all smaller tested radii, every tolerance between these values (exclusive at the top) has minimum r. |
| `coupling`, `coupling_rotation`, `coupling_relative` | Paired survival counts, global upper bounds and reduction relative to the initial distance. The time-zero maximal coupling estimates the actual initial distance. |
| `observed`, `observed_rotation`, `observed_simple`, `observed_initial`, `observed_paths` | Held-out binary measurements, local diagnostics, initial orbit calculations and independently seeded paired-run metadata. Paired NPZ trajectories regenerate from the provided seeds. |
| `observed_confirm`, `observed_confirm_witnesses.json` | Independent 16,384-pair high-noise drift measurements. The JSON freezes the coefficients and threshold of each binary measurement. |
| `global_paths`, `global_paths_extended`, `global_paths_validation` | Signed lower and positive upper scores from full coherent blocks. Validation records deterministic distances. The two production campaigns cover all six nonzero times. |
| `scalar_drift`, `scalar_drift_refine`, `scalar_radius_three`, `scalar_drift_confidence` | Scalar likelihood brackets for full joint target-input drift, with high-inner-count refinements. A separate confidence table gives family-specific and pointwise bounded-mean limits. |
| `rotation_refine`, `rotation_holding` | Scalar likelihood brackets for the **diagonal** of evolved rotation and target inputs. The analysis bounds the remaining coherent contribution before using these as upper bounds on the full trace distance. |
| `*_raw.csv.gz` | Independent outer scores at each inner count. Scores for different inner counts on the same draw are paired. The bounds table applies a simultaneous correction when combining them. |
| `buffer_oracle_benchmark`, `path_kl_bounds`, `path_kl_outer`, `path_kl_strata` | Buffered probability checks, timings, full-edge KL/speed upper-bound estimates and separate low-noise rare-event diagnostics. |

Native kernels build with the local C++ compiler. Timings include contention from parallel jobs. Run `bash scripts/reproduce_buffer_grid.sh plots` to regenerate the interval, decision and measurement figures from these files. [Derivations and reported results](../report/buffer_radius_study.pdf)
