# Stationarity defect on the larger tori

We evaluated every edge of every independently drawn target configuration. The 14 size/radius combinations satisfy $4r\le L$. There are 2,048 configurations at each of $L=20,24,28,40$ and 3,072 at $L=32$. Different radii at the same size share configurations. These calculations use $p_X=p_Z=0.02$, include both measured logical labels, and use no perturbed input.

For edge $e$, let $a_e(s)$ be the exact orbit-conditional probability of the present label within its edge orbit and $b_e(s)$ its buffered counterpart. The four-outcome conditionals factor as the product of two binary probabilities, conditional on the shared edge. If $q$ is the full target law, the edge update retains the orbit marginal and changes the conditional. Hence
$$
G(s)=\frac{(\mathcal L_r^*q)(s)}{q(s)}=\sum_e [b_e(s)/a_e(s)-1].
$$
Its mean is zero. The trace speed at time zero is $S=\mathbb E G_+=\mathbb E G_-=\mathbb E |G|/2$, with $G_-=\max(0,-G)$. Integration and trace contraction give $D_{\rm drift}(t)\le t S$. A second upper bound comes from comparing the complete Poisson-marked exact and buffered path laws. The exact process preserves $q$, so their relative entropy is $Nt\bar I_r$ where $\bar I_r$ is the all-edge average exact-to-buffered conditional KL in nats. Marginalization and Pinsker give $D_{\rm drift}(t)\le\sqrt{Nt\bar I_r/2}$.

## All-bond Pfaffian calculation

The target sampler draws the two species of physical Bernoulli errors and evaluates their full label masses and all single-edge translates. For each of the two signed torus spin structures in the homology projection, begin at the clean homogeneous terminal-graph matrix $K_0$. Four sparse solves give its inverse on four source legs at the origin. Translation, with the boundary sign upon crossing each twisted seam, gives any remaining entry. With the list $U$ of both legs of every fault and skew $2\times2$ weight increments along the diagonal blocks of $J$, the disordered matrix is $K_0+UJU^T$. Put $M=J^{-1}+U^T K_0^{-1} U$. The relative Pfaffian and inverse are
$$
\frac{\operatorname{Pf}(K)}{\operatorname{Pf}(K_0)}
 =\frac{\operatorname{Pf}(M)}{\operatorname{Pf}(J^{-1})},
\qquad K^{-1}=K_0^{-1}-K_0^{-1}UM^{-1}U^TK_0^{-1}.
$$
The first identity follows by taking the two Schur complements of the skew matrix with diagonal blocks $K_0,J^{-1}$ and off-diagonal blocks $U,-U^T$. The pivoted small Pfaffian preserves signs. The two winding projections are added with their signs. This yields the full probability, including the Bernoulli weight of the representative. The oriented inverse entry $(K^{-1})_{vu}$ is the logarithmic derivative of the signed Pfaffian with respect to $K_{uv}$. The signed, probability-weighted bond derivatives give every exact edge probability as in the [earlier all-edge derivation](path_kl.md).

The buffered conditional uses the same low-rank identity on a reference torus whose exterior is erased. This reference patch fits inside a contractible disk. In the even-subgraph sums one can add either fundamental cycle wholly outside the retained edges. Both operations preserve weights because every exterior odds ratio is one. Hence the four winding sectors of that dimer expansion have equal mass. The two spin structures used in the full-label projection give the same signed sum in this geometry; the patch odds may be computed with one. Precompute the clean inverse on all patch leg pairs. A core query now uses only the faulted bonds in that patch. For each quenched realization the two small Pfaffians evaluate the core kept and toggled. The physical bond lists and endpoint ordering include both orientations. Site disorder on the torus uses the actual periodic patch translated to that site. The large-torus [validation table](../data/large_kl_validation.csv) compares both full and buffered probabilities to entirely separate torus contractions. Unit tests also compare against normalized small-system label tables and a positive open-strip transfer.

## Stationary-input estimates

At $L=32$ the mean information per edge at radii five through eight was approximately $5.29\times10^{-4},1.27\times10^{-4},3.11\times10^{-5},5.49\times10^{-6}$ nats. The corresponding one-standard-error estimates were $2.17\times10^{-5},9.8\times10^{-6},4.5\times10^{-6},1.4\times10^{-6}$. Treat each entire configuration as one independent replication. Terms on different edges of the same configuration can be strongly dependent. At $L=40,r=8$ the information was $9.48\times10^{-6}\pm2.45\times10^{-6}$ nats.

Rare events dominate the trace-speed measurements. At $L=32,r=8$, the estimates of the mathematically equal positive and negative means of $G$ were 0.0000865 and 0.01041. The positive part had an effective sample count of 4.5 and the negative part 25.8 among 3,072 samples. A nominal time-eight upper estimate of 0.0420 from the half absolute mean is therefore unreliable for a 0.05 decision. The negative-part estimate gives 0.0833, and the path-KL plug-in upper estimate is 0.2120. At $L=40,r=8$ the negative-part and KL time-eight upper estimates are 0.1714 and 0.3484. These figures measure expectations on the right-hand sides of inequalities. They do not estimate endpoint drift directly.

For distribution-free upper limits we also use $0\le G_-\le N$ and $0\le \mathrm{KL}\le 2(1-2p)\log((1-p)/p)$ for the random edge-averaged two-species KL. We apply the bounded-mean upper test independently to each estimator and use a union bound over the two estimators and all cells. The finite-sample upper limits from these two routes are loose at the designated checkpoints. The [full table](../data/large_kl_bounds.csv) retains both directional estimates, their standard errors, effective sample counts and finite-sample limits. [Outer scores](../data/large_kl_outer.csv.gz) and [run times](../data/large_kl_timings.csv) are available per disorder seed.

## Independent path-reversal check at radius eight

Let $F$ be the law of a complete buffered trajectory started at the target and $R$ its time reversal. Their final labels have laws $P_t q$ and $q$. Discarding the trajectory therefore gives $D_{\rm drift}(t)\le\operatorname{TV}(F,R)$. For a generated path compute $z=\log(F/R)$ from the ratio of target probabilities at its two endpoints and the product of forward versus reverse transition probabilities. Under the equally weighted mixture, the bounded score $|\tanh(z/2)|$ has mean $\operatorname{TV}(F,R)$. Time reversal preserves this score, so it has the same law under either source.

Each size used 1,024 independent forward trajectories and 1,024 fresh trajectories reversed to sample $R$. The means below estimate path distance. The upper limits simultaneously bound endpoint drift across all four entries of this independent check. The two checkpoints within a trajectory are correlated.

| $L$ | $t$ | Forward score mean | Reverse score mean | Pooled mean ± SE | 95% joint upper | Unresolved evaluations |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4 | 0.0407 | 0.0458 | 0.0433 ± 0.0041 | 0.0591 | 1 |
| 32 | 8 | 0.0763 | 0.0737 | 0.0750 ± 0.0053 | 0.0962 | 1 |
| 40 | 4 | 0.0645 | 0.0492 | 0.0569 ± 0.0046 | 0.0747 | 0 |
| 40 | 8 | 0.1172 | 0.1038 | 0.1105 ± 0.0062 | 0.1369 | 0 |

An unresolved signed winding projection contributes the maximal possible score of one. The resulting estimate is conservative for the path distance. Large path scores carry appreciable weight, with contribution effective counts between 107 and 274 across 2,048 samples. A path upper bound above 0.05 leaves the endpoint tolerance unresolved. The [confirmation table](../data/large_kl_reversal.csv) includes separately measured source-specific directional deficits, and the [raw scores](../data/large_kl_reversal_outer.csv.gz) retain endpoint probabilities, signed path work and failure flags.

Reproduce from the repository root with one BLAS thread per process.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m scripts.validate_large_kl
python3 -m scripts.run_large_kl
python3 -m scripts.run_large_kl_reversal
python3 -m pytest -q tests/test_large_kl.py
```
