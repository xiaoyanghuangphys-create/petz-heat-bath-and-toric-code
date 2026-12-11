# Global stationary-input drift bounds

Let the exact and buffered population chains start at the unrestricted target label law `q`. Mark the Poisson events by their edge indices, including events that return the same label. The clock and initial laws agree, and the exact chain stays stationary. At one marked event the exact and buffered outcome laws on the same incoming label and edge are the two orbit conditionals. The chain rule for relative entropy therefore gives path KL equal to $t N \bar I_r$, where $\bar I_r$ is the mean over edges of the single-core CMI in nats, summed over both species. Marginalizing to the terminal label and applying Pinsker gives

$$
D_{\mathrm{drift}}(t)\le\min\{1,\sqrt{tN\bar I_r/2}\}.
$$

A second bound follows from integration of the generator and trace contraction, $D_{\mathrm{drift}}(t)\le t S_r$, where the initial trace speed is

$$
 S_r=\tfrac12\mathbb E_{s\sim q}\left|\sum_e
 \left[\prod_{a=X,Z}\frac{P^{(r)}_{e,a}(s_a\mid O_{e,a})}
 {P_{e,a}(s_a\mid O_{e,a})}-1\right]\right|.
$$

Indeed each buffered update retains the exact orbit mass and replaces its conditional. The resulting stationarity defect divided by $q(s)$ is the expression inside the absolute value. In each of these formulas $q$ and the evolution from $q$ are diagonal in the complete stabilizer basis, so the label distance equals the global quantum trace distance. The bounds can also be combined with a global disturbance upper bound via the triangle inequality.

## All-edge disorder estimates

Each outer replicate draws both physical error species independently and averages its two binary KL contributions over every physical edge. Correlations across edges within a replicate are preserved when computing the standard error. Buffers use the exact exterior-twirled marginal, including wrapping geometries. Summing over the shared binary image of two halves of the physical patch gives the buffered conditional without a full patch table. The final radius-four partition uses six or seven shared bits at $L=8$ depending on species and orientation, and four at $L=12,16$. Earlier runs used a 7–9 bit interface, yielding the same exact marginal by a different order of summation.

For the exact target conditional, the matched Pfaffian sum for a sampled representative is affine in each bond weight $w\in\{p/(1-p),(1-p)/p\}$. For a signed component $P=\mathrm{Pf}(K)$ and the oriented intersite entry $K_{ij}=\pm w$, one has $w\partial_w\log|P|=K_{ij}(K^{-1})_{ji}$. Average these two derivatives with the **signed** homology projection coefficients to obtain the posterior occupancy $\theta$ of that bond in the difference chain. Reversing the representative bond multiplies its probability by $w$ and sends its odds to $1/w$. The global mass ratio for the shift is thus $w(1-\theta)+\theta/w$. Inverting each spin-structure matrix yields the conditionals for every edge together. The implementation recomputes scalar Pfaffians when the derivative method detects a singularity or unstable projection. Full-table comparisons test all derivatives on small lattices. An independent check on the $L=2$ torus compares the speed formula directly to the generator and the time-dependent bounds to deterministic evolution.

The reported estimates of the right-hand sides have sampling error. The pointwise normal upper limits in the CSV propagate a one-sided $1.645$ standard-error margin separately for each estimator. We also report a finite-sample pointwise 95% upper limit using empirical Bernstein concentration on the CMI. At every edge the pairing of physical errors with their core flip bounds each exact or buffered binary probability between $p$ and $1-p$. Accordingly each all-edge sample lies in $[0,2(1-2p)\log((1-p)/p)]$. This distribution-free guarantee can be much looser than the normal approximation. [Maurer and Pontil, Theorem 4](https://arxiv.org/pdf/0907.3740)

A second LL sample uses five binomial strata for the count of physical faults on the 24 non-core edges in the radius-two ball. Each stratum's conditional KL mean is weighted by its known sampling mass. The conditional tail draw for counts four or above retains all possible local counts. A horizontal core sampled for each species gives the same summed mean as the orientation average at the equal rates used here: primal/dual exchange preserves the vertical logical convention and interchanges species and physical orientations. This is an independent rare-event cross-check for the CMI.

The output files are [all-edge independent samples](../data/path_kl_outer.csv), [upper-bound estimates](../data/path_kl_bounds.csv), and [LL stratum measurements](../data/path_kl_strata.csv). Reproduce from the repository root with the following commands.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m scripts.run_path_kl
python3 -m scripts.benchmark_buffer_oracle
python3 -m pytest -q tests/test_path_kl.py tests/test_buffer_oracle.py
```
