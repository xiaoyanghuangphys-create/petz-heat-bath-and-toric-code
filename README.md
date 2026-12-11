# Local quantum recovery under the toric-code Petz heat bath

A fixed all-edge erasure–Petz generator repairs disturbances of an unrestricted, Pauli-noised **pure vertical toric-code ground state**. The exact bath has a size-independent recovery guarantee for any CPTP disturbance on a bounded correctable region at every fixed pair of positive noise rates. A radius-one implementation can substantially displace the same target.

[Research report (PDF)](report/recovery.pdf) · [Derivation (LaTeX)](report/recovery.tex) · [Numerical results and figures](results.md) · [Data guide](data/README.md) · [Sampling supplement](report/sampling.md)

## Stationary-input drift at radii five through eight

At equal noise rates 0.02, increasing the buffer from radius five to eight reduced global drift at time eight on both nonwrapping tori. On size 32, drift was at least 0.4041 at radius five and at most 0.0763 at radius eight. The corresponding size-40 limits were 0.4489 and 0.1086. At time four, radius eight gave drift at most **0.0420** on size 32 and **0.0628** on size 40. The same stationary-input histories bounded the isolated single-edge Y rotation by 0.1514 and 0.1615 at time four, down from at least 0.6658 initially. The limits hold simultaneously at 95% confidence over the combined experiment. At infinite time, exterior logical symmetry forces the drift above 0.7499999992 on both sizes for every tested radius.

[Large-radius research note](report/ll_stationary_study.pdf) · [Drift figure](figures/ll_large_radius_drift.pdf) · [Rotation and recovery figure](figures/ll_large_radius_rotation.pdf) · [Joint bounds](data/ll_drift_limits.csv)

From the repository root, run `bash scripts/reproduce_ll_study.sh plots` to regenerate the joint bounds and both figures, or `bash scripts/reproduce_ll_study.sh full` to rerun the stationary-input experiment.

## Matched finite-radius experiment

At equal noise rates 0.02 and 0.20, we ran both a coherent single-edge rotation and a 30% bit flip on sizes 8, 12 and 16 at every radius from one to four. At `L=16, p=0.02, r=4, t=16`, the rotation and undisturbed inputs have evolved to within 0.0487 of one another. The perturbed state is still at least 0.5050 from the target, and the target-initialized run has drifted by at least 0.5536. These are simultaneous global trace-distance limits. At low noise, all four radii fail a target tolerance of 0.05 on sizes 12 and 16. The measured minimum remains censored, so the data cannot select a logarithmic size law.

[Buffer-radius study (PDF)](report/buffer_radius_study.pdf) · [Recovery error](figures/buffer_time_recovery.pdf) · [Stationary-input drift](figures/buffer_time_drift.pdf) · [Isolated disturbance](figures/buffer_time_disturbance.pdf) · [Global distance intervals](data/buffer_distance_limits.csv) · [Radius decisions](data/buffer_radius_thresholds.csv)

**Three measurements illustrate the distinction.**

- At size 4 and asymmetric noise `(0.5, 0.02)`, an exact horizontal reset disturbance reached trace distance 0.000093 by time 8. The radius-one bath, started at equilibrium, had drifted to 0.752.
- Reversing the rates left a coherence tail. At `(0.02, 0.5)` the same reset first crossed 0.01 at the sampled times 64, 64 and 128 for sizes 2, 3 and 4. A uniform theoretical upper bound allows this finite-size dependence.
- At `(0.02, 0.02)`, stratified sampling gave annular CMI decay lengths of 0.709 ± 0.012 and 0.691 ± 0.027 edge steps over radii 1–4 on sizes 16 and 24 (one standard error). The thermodynamic low-noise FML statement remains an assumption.

![Exact trace distance and interval decay rates after an asymmetric reset](figures/asymmetric_reset.png)

## Run locally

The reported environment used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4 on arm64 macOS. Use Python 3.9–3.12 with these pins, a C compiler and a C++11 compiler. The native kernels build in a temporary directory. Tectonic is needed to rebuild the PDF.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/reproduce.sh smoke
bash scripts/reproduce.sh plots
bash scripts/reproduce.sh full
bash scripts/reproduce_buffer_grid.sh plots
bash scripts/reproduce_buffer_grid.sh full
tectonic report/buffer_radius_study.tex
tectonic report/recovery.tex
```

The smoke command runs the test suite and short exact, trajectory and CMI calculations. The plots command regenerates figures from committed data. The full command reruns the research grids and replaces their CSVs, timings and plots. Run a single config with, for example, `python -m scripts.run_dynamics configs/dynamics_l3.json`. Monte Carlo seeds and sampling budgets are in [configs](configs). Thresholds, fit windows, numerical precision and geometry restrictions appear in [results](results.md).

## Algorithms and provenance

The [probability oracle](src/oracle.py) supports positive strip contraction and a signed Pfaffian backend selected with `ProbabilityOracle(lat, pX, pZ, backend="pfaffian")`. Its `logq(species, label, region=None)` uses raw labels and sets exterior noise rates to one half for erased marginals. Full positive convolution and an inverse binary Fourier transform provide independent table checks. The [stabilizer dynamics](src/dynamics.py), [trajectory estimators](src/sampling.py), and [annular KL estimator](src/cmi.py) use the same label convention. Each physical edge has a unit-rate clock.

The derivations identify their inputs from the three dated Petz project notes. The RBIM implementation follows the published even-subgraph and torus-sign conventions and independently resolves the hidden homology. Related local high- and low-temperature Pfaffian source was inspected. All repository implementations were written for this study. [Huang, Sang, Wang and Zou, Appendix C](https://arxiv.org/pdf/2610.41926) · [Li, Firanko and Hsieh, Section III D](https://arxiv.org/pdf/2605.00088)

Completed sizes depend on the observable. Deterministic full-state distances reach size 4 under exact reductions, exact trajectory observables reach size 6, the matched two-input experiment reaches size 16, and low-noise stationary-input drift and static CMI reach size 40. Several radius-four global intervals still straddle 0.05. Uniform low-noise spatial decay and the size dependence of the smallest successful buffer remain open.
