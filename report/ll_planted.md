# Finite-time drift from a target-initialized trajectory and reverse histories

We use the complete two-species toric-code labels at $p_X=p_Z=0.02$. Each physical edge has a rate-one clock. The patch conditional at an edge gives the probability of the arrival label within its four-member orbit. The plant is one forward buffered trajectory sampled from the target $q$. The other $k-1$ histories use the same buffered transition kernel in reverse chronological order from its endpoint. All evolved forward inputs are unperturbed.

## Global drift

Fix an endpoint $s$, let $R_s$ be the reverse history proposal, and write a path in forward order as $x_0,\ldots,x_j=s$. Its clock marks include self-transitions. The density $W$ relative to $q(s)R_s$ is
$$
 W=\frac{q(x_0)}{q(s)}
 \prod_{i=1}^j\frac{K_{e_i}(x_{i-1},x_i)}{K_{e_i}(x_i,x_{i-1})}.
$$
Independent marked Poisson clocks have the same density after time reversal. Define an auxiliary probability law $A=q(s)R_s^{\otimes k}$ and let $B$ sample one uniformly chosen history forward from $q$, then $k-1$ independent reverse histories from its endpoint. Their density ratio is $dB/dA=\overline W=k^{-1}\sum_iW_i$. The endpoints of $A$ and $B$ have distributions $q$ and $P_tq$, respectively. Consequently
$$
 D_{\mathrm{drift}}(t)\le \mathbb E_B\left[\left(1-1/\overline W\right)_+\right].
$$
The computed score is symmetric, so placing the planted history in the first slot gives exactly the same expectation. The reported quantity estimates an upper bound. The size of the finite-history relaxation is unknown.

## Disturbance readout on the same histories

Let $h$ denote the raw-label shift from $Y$ on the horizontal core. For a single history containing a core event, translate every raw label *before* its first core event by $h$, compose the Pauli mark at that event with $Y$, and keep the subsequent path intact. This is an involution on histories with a core event and preserves their endpoint. The initial densities satisfy $q_h(x_0+h)=q(x_0)$. At the first core event the two arrival probabilities coincide. Before the first core, the factors in the density ratio $\psi$ are the buffered conditional arrival probability of $x_i+h$ divided by that of $x_i$ for both species. Set $\psi=0$ on paths with no core event. On a reverse proposal the initial segment in the forward ordering corresponds to the suffix *after the last* reverse core. The current state of each such reverse step is the forward arrival. Hence each new core mark resets the accumulated log ratio. Translation affects only clocks whose patch contains the core.

Create a subprobability $C$ by replacing the randomly planted history in $B$ with this shifted-input history restricted to a core hit. Its density relative to $B$ is $\sum_iW_i\psi_i/\sum_iW_i$. Its endpoint is the hit part of $P_tq_h$ and is dominated by $P_tq_h$. The positive part of a signed measure contracts under projection. Thus
$$
 \operatorname{TV}(P_tq,P_tq_h)
 \le \mathbb E_B\left[\left(1-\frac{\sum_iW_i\psi_i}{\sum_iW_i}\right)_+\right].
$$
For the $\pi/2$ rotation the diagonal perturbation carries half of this distance. The coherent part vanishes at the first core ring and obeys trace-norm contraction on all schedules, giving a further contribution at most $e^{-t}/2$. Together they give the bounded rotation readout $\tfrac12(\mathbb E_B X+e^{-t})$, where $X$ denotes the positive part above. The event of no core hit already contributes to $X$.

As a deterministic reference, each pair of labels $\{s,s+h\}$ forms one two-state rotation block. At $t=0$ this yields $D_{\rm disturbance}=\operatorname{TV}(q,q_h)/\sqrt2$. Measuring only the two stabilizers incident to the core for each species gives a lower bound. Their sign probabilities in one species, in the order $++,+-,-+,--$, are $(1+2a+b,1-b,1-b,1-2a+b)/4$ with $a=(1-2p)^4$ and $b=(1-2p)^6$. The shift reverses these probabilities and the two species are independent. Their product distributions give TV $0.9416035220$, hence $D_{\rm disturbance}(0)\ge0.6658142355$. At the physical-error level the shift flips two independent Bernoulli bits, with TV $1-2p$. Projection to raw labels contracts TV, giving $D_{\rm disturbance}(0)\le0.6788225100$.

## Numerical checks and uncertainty

The finite-history tests sum every admissible mark in a two-clock heat bath, including schedules with no core event. They recover the exact marginals of $A,B,C$, bound both endpoint distances, and verify the improvement in expectation with larger $k$. On the actual $L=2$ torus we also sum every ordered pair of histories at every endpoint for a clock law containing both core hits and misses. This reproduces the target, its evolved law and the shifted hit submeasure. A separate torus check reconstructs every transition in short $L=2$ walks from the exact buffered tables. It matches both signed native log ratios and verifies that collecting the extra readout preserves all random draws and reported states.

Each sample uses a freshly drawn target plant. Each radius-eight size and time has 512 independent plants, with nested history counts 1, 4, 12 and 24. All error limits use the distribution-free bounded-mean e-test at one-sided error probability $0.00005$ per readout, compatible with a 95% family of up to 1,000 preassigned statements. An unresolved target label mass is handled conservatively. For drift any missing mass gives score one. For the disturbance the missing numerator can carry arbitrary nonnegative weight, so the guaranteed ratio is the minimum of the weighted mean among known entries and the lowest ratio among unknown entries. The common endpoint mass cancels from this ratio. The test accounts for Monte Carlo uncertainty. The Pfaffian computations and local transition kernels use floating-point arithmetic.

[Run configuration](../configs/ll_planted.json) · [Simulation and analysis](../scripts/run_ll_planted.py) · [Finite-system tests](../tests/test_ll_planted.py) · [Per-sample scores](../data/ll_planted_raw.csv) · [Batch timing and seeds](../data/ll_planted_timings.csv) · [All sizes and history counts](../data/ll_planted_summary.csv)

## Measured upper bounds at radius eight

The table gives the mean of each upper-bound estimator and its simultaneous upper confidence limit in parentheses. The limits use 24 histories and 512 independent target plants per cell. Confidence limits are rounded upwards.

| Size | Time | Global target drift | Isolated rotation |
|---:|---:|---:|---:|
|32|4|0.0270 (0.0650)|0.1396 (0.1542)|
|32|8|0.0687 (0.1233)|0.1330 (0.1495)|
|40|4|0.0479 (0.0964)|0.1474 (0.1648)|
|40|8|0.0905 (0.1548)|0.1358 (0.1545)|

At each size the rotation distance at time four is at most one quarter of its initial value. These data leave the full-rotation threshold of 0.05 unresolved. The tighter stationary-input drift bounds from the other estimators can be combined using their common error allocation.

All 2,048 terminal target masses resolved numerically. Eleven path-start masses in five plants were unresolved among 49,152 evaluated histories. Three of those plants already had planted log weights above 48, which force the drift score essentially to one. Even taking all missing weights to their most favorable values could lower the observed mean drift score by at most 0.003907 at size 32 and time eight. In the full rotation column the largest possible missing-weight effect on any cell mean is 0.001681. The 256 batches took 2,355 summed worker-seconds across three processes. Reproduce the run with `python3 -m scripts.run_ll_planted` from the repository root with BLAS limited to one thread per worker.
