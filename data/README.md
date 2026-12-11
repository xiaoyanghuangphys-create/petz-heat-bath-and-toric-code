# Reading the data

All times use rate one per physical edge. Probabilities include both values of the unobserved homology bit. Concentrations and uncertainties are dimensionless except for the annular information, which is in nats. Each run script names its CSV columns and configuration.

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
