# Scalar likelihood brackets for global stationary-input drift

Starting at the full noisy target, buffered evolution stays diagonal. Write $q$ for the initial joint label law and $\nu_t$ for its evolution. For an endpoint $s$ sample the Poisson event history in reverse: at each event on edge $e$, propose either of the two species' binary predecessors with their own buffered orbit conditionals, independently conditional on the shared edge. These conditionals are constant as distributions on their respective orbits. The reverse proposal normalized across all paths is denoted $R(\cdot|s)$. A sampled path ending backwards at $u$ has positive weight
$$
W=\frac{q(u)}{q(s)}
 \prod_{j,a}\frac{P^{(r)}_{e_j,a}(s_{j,a}|O_{j,a})}
                      {P^{(r)}_{e_j,a}(s_{j-1,a}|O_{j,a})}.
$$
Here $j$ runs in forward order, $s_0=u$, and $a$ runs over the two species. The numerator in the product is the actual forward transition and the denominator is its backward proposal. Thus $\mathbb E_R W=\nu_t(s)/q(s)$. All $q$ evaluations include both hidden homology classes.

For $k$ histories at the same endpoint introduce the normalized auxiliary laws
$$
A(s,\mathbf h)=q(s)\prod_i R(h_i|s),\qquad
B(s,\mathbf h)=A(s,\mathbf h)\bar W,\qquad \bar W=k^{-1}\sum_i W_i.
$$
The endpoint marginals are $q,\nu_t$. Draw from $(A+B)/2$ by a fair coin. For an $A$ draw sample the endpoint from $q$ and all $k$ histories backwards. For a $B$ draw sample a true forward path from $q$, plant it among the $k$ histories ending at its output, and fill the others independently backwards. Scores are symmetric in the index of the planted history, which can always occupy position zero. Reusing a prefix with that convention gives the valid estimator for each smaller $k$.

The mean of $U=|1-\bar W|/(1+\bar W)$ under the mixture equals the trace distance of the two extended laws, an upper bound for the endpoint trace distance. For a lower bound define $a_{-i}=\mathrm{sign}(1-\sum_{j\ne i}W_j/(k-1))$. The mixture mean of $V=k^{-1}\sum_i a_{-i}(1-W_i)/(1+\bar W)$ equals the distinguishing advantage of a randomized endpoint measurement. Under $A$, history $i$ is conditionally independent of the leave-one-out sign. The measurement's expectation is therefore bounded by the endpoint trace distance. These arguments remain valid for any finite $k$.
$$
\mathbb E[V]\ \le\ D_{\rm drift}(t)\ \le\ \mathbb E[U].
$$
As the inner count grows the mean upper bracket decreases, and in the limit both endpoints approach the trace distance. The finite-$k$ measurements include numerical standard errors for the two bracket endpoints and pointwise confidence limits from independent outer draws. The intervals use $-1\le V\le1$ and $0\le U\le1$. Upper and lower empirical Bernstein and Hoeffding inequalities share the failure budget equally. The smallest available width for each side is used. A finite-precision failure contributes $(-1,1)$.

The global bracket uses a single endpoint label. The separate two-state-block study includes the perturbed qubit coherences and supplies the perturbed recovery comparison. The [scalar scores](../data/scalar_drift.csv) report the physical lattice, radius, time, seed, outer count, inner histories, two bracket endpoints and their uncertainties. The [test](../tests/test_scalar_drift.py) checks the formulas by complete discrete enumeration and against exact finite-torus evolution. Reproduce with the following command.

~~~sh
python3 -m scripts.run_scalar_drift --config configs/scalar_drift.json
python3 -m scripts.run_scalar_drift --config configs/scalar_drift_refine.json --out data/scalar_drift_refine
~~~

## Bounded-mean confidence check

For a bounded score $X\in[0,1]$ and a candidate upper limit $u$, the product over outer samples of $1+b(u-X)/(1-u)$ has expectation at most one whenever $\mathbb E X\ge u$ and $0<b<1$. This follows by independence and positivity. The mean of this product over five fixed choices of $b$ also has expectation at most one. Inverting Markov’s inequality for that monotone function of $u$ gives a finite-sample upper limit. Use $X=U$ for the upper bracket and $X=(1-V)/2$ for the lower bracket. The [resulting table](../data/scalar_drift_confidence.csv) uses a 95% error budget divided across the two sides of each pointwise interval, and separately across the two sides and all 20 preassigned largest-$k$ configurations for simultaneous intervals. The two limits cover global trace distance even when finite-inner bias remains. The refinement file records cumulative wall-seconds across independent shards and the per-shard seeds in its raw CSV.

~~~sh
python3 -m scripts.scalar_drift_confidence
~~~

## Measured global drift

The following intervals use simultaneous 95% coverage across the 20 configurations in the scalar study. Each high-noise row uses the refinement at its largest history count. The low-noise row uses the primary run. Entries are rounded outwards.

| Equal noise rate | $L$ | $r$ | Outer endpoints | Histories per endpoint | $D_{\rm drift}(4)$ | $D_{\rm drift}(8)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 8 | 3 | 768 | 128 | [0.0592, 0.0923] | [0.0553, 0.0997] |
| 0.20 | 8 | 4 | 1,024 | 256 | [0.0300, 0.0571] | [0.0262, 0.0647] |
| 0.20 | 12 | 4 | 512 | 96 | [0.0172, 0.0617] | [0.0154, 0.0699] |
| 0.02 | 8 | 4 | 1,024 | 64 | [0, 0.1487] | [0, 0.2422] |

At high noise and $L=8$, increasing the buffer radius from three to four lowers the measured drift at $t=4$ enough to give disjoint simultaneous intervals. A drift tolerance of 0.05 excludes radius three at both times. Radius four remains unresolved at that tolerance for both $L=8$ and $L=12$. At tolerance 0.10 the high-noise rows in this table meet the drift criterion at both times. These statements concern only the stationary-input criterion. Across the primary run and its refinement, all 38,400 raw score pairs respect their analytic ranges.

A follow-up at equal rates 0.20, radius three and $t=4$ measured the two larger sizes. At $L=12$, 768 endpoints with 128 histories gave the 95% pointwise interval [0.0449, 0.0798]. At $L=16$, 640 endpoints with 96 histories gave [0.0483, 0.1136]. Both intervals still contain 0.05. The [follow-up data](../data/scalar_radius_three_confidence.csv) include the larger error allowance obtained by dividing the failure probability across both sides and 22 scalar configurations. All 4,224 follow-up raw scores fell within their analytic ranges.

~~~sh
python3 -m scripts.run_scalar_drift --config configs/scalar_radius_three.json --out data/scalar_radius_three
python3 -m scripts.scalar_drift_confidence data/scalar_radius_three --family-size 22 --out data/scalar_radius_three_confidence.csv
~~~
