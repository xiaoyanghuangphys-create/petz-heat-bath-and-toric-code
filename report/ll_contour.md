# Finite holding times and the limiting state at low noise

The target-initialized drift is the time-dependent distance $D_r(t)=D(P_t^{(r)}\sigma,\sigma)$. Its limit as $t\to\infty$ has a large lower bound in the non-wrapping geometries tested here. This bound leaves the lifetime of a small-drift plateau undetermined.

## Logical symmetry of the buffered chain

On diagonal inputs, the single-edge update resamples the complete two-species label on its four-label Pauli orbit. For species $a$ the region $Q_r(f)$ enters through the target weight after exterior erasure. Let $h_a$ toggle the measured logical parity while preserving every local check. If $h_a$ belongs to the binary span of the columns $H_a(g)$ for $g\notin Q_r(f)$, then the region weight is invariant under $h_a$. Indeed, exterior erasure averages uniformly over that span. Shifting an incoming and an outgoing label by $h_a$ consequently leaves their transition probability unchanged. We checked exterior-span membership directly for both species, both orientations, and all positive-radius settings in the table. Translation gives the other edge centers since translating a closed winding representative retains its homology.

Each of the four edge outcomes has positive probability at $p=0.02$. Products of edge shifts reach every complete label, so the finite population chain is irreducible and its continuous-time semigroup converges to a unique stationary law $\pi_r$. Invariance under the two logical shifts forces the two measured logical parities, conditioned on the entire syndrome, to be uniform over their four values. This argument concerns the diagonal chain reached from $\sigma$ and suffices for the target-initialized quantum drift.

For each species decode the observed parity from its syndrome by choosing a minimum-weight error chain with that syndrome, with deterministic tie breaking. The binary event that both parities equal their decoded values has probability exactly $1/4$ under $\pi_r$. At the unrestricted target the two species are independent Bernoulli error fields. If one species has decoder error probability at most $b_L$, the same event has target probability at least $(1-b_L)^2$. Hence

$$
\lim_{t\to\infty}D_r(t)\ \ge\ (1-b_L)^2-\tfrac14.
$$

The decoder is a distinguishing measurement applied to those two distributions. All target, evolved and limiting states in this argument include every syndrome and logical sector.

## Counting decoder failures

Let $E$ be the true Bernoulli error chain and $F$ the chosen minimum-weight correction. A wrong measured homology implies that the even subgraph $E\mathbin\triangle F$ contains a simple cycle with odd winding in the measured direction. This follows by decomposing the even graph into edge-disjoint simple cycles and adding their winding parities. For each cycle $C$ so obtained, $F\mathbin\triangle C$ has the same syndrome as $F$. Minimality of $F$ requires $|F\cap C|\le |C|/2$, whence $|E\cap C|\ge |C|/2$. At fixed length $j$, a given cycle has this many physical faults with probability $\Pr[\mathrm{Bin}(j,p)\ge j/2]$.

Bound the number of unoriented simple odd-winding cycles of length $j$ by $L^2 c_j/(2j)$. Here $c_j$ counts nonbacktracking walks from the origin to $(L,0)$ on the $2L$ by $L$ double cover of the torus. A walk lifts to this endpoint exactly when it closes on the original torus with odd measured winding, including any winding in the other direction. A simple cycle is counted with both orientations and all $j$ starting points across all origins. Including walks that revisit vertices only enlarges the count. In square-lattice adjacency notation the endpoint count vectors satisfy $v_0=\delta_0$, $v_1=A v_0$, $v_2=A v_1-4v_0$ and $v_j=A v_{j-1}-3v_{j-2}$ thereafter. Extending a nonbacktracking walk by one edge counts all extensions; subtract the immediate reversals to get the recurrence.

We sum through $m=256$ with exact integer walk counts and rational binomial tails at $p=1/50$. For longer walks the union-bound remainder is at most

$$
\frac{2L^2}{3(m+1)}\frac{(3x)^{m+1}}{1-3x},\qquad x=2\sqrt{p(1-p)}=7/25.
$$

This uses $4\,3^{j-1}$ walks and the binomial Chernoff upper bound $x^j$ at half faults. The following entries round the resulting bounds outwards.

| $L$ | Tested non-wrapping radii | Single-species failure upper bound | Limiting global drift lower bound |
|---:|---|---:|---:|
| 20 | 5 | $7.908\times10^{-7}$ | 0.7499984185 |
| 24 | 5, 6 | $6.269\times10^{-8}$ | 0.7499998746 |
| 28 | 5, 6, 7 | $4.991\times10^{-9}$ | 0.7499999900 |
| 32 | 5–8 | $3.982\times10^{-10}$ | 0.7499999992 |
| 40 | 5–8 | $2.542\times10^{-12}$ | 0.749999999994 |

[Exact-count results](../data/ll_contour.csv) · [Reproduction script](../scripts/ll_contour.py) · [Counting, invariance and decoder tests](../tests/test_ll_contour.py)

## Disturbance checks using only stationary-input information

For the $\pi/2$ rotation, the coherent contribution is at most $e^{-t}\operatorname{TV}(q,q_h)/2$ for every buffer. Here $h$ is the two-species $Y$ shift. The proof uses antisymmetry of the single coherence sector and the probability of no core event. This gives an upper bound $1.68\times 10^{-4}$ on that component by $t=8$ at every new radius. The rotation's population difference at time zero is $\Delta=(q_h-q)/2$.

An exact Duhamel inequality for the buffered population generator $G$ and any $\gamma>0$ gives

$$
\tfrac12\|P_t^{(r)}\Delta\|_1
\le e^{-\gamma t}\tfrac12\|\Delta\|_1+
\frac{1-e^{-\gamma t}}{2\gamma}\|(G+\gamma)\Delta\|_1.
$$

It follows by integrating the residual of the trial solution $e^{-\gamma t}\Delta$ and applying trace contraction. At $\gamma=1$ the residual is exactly $\sum_{f\ne e}(\Phi_f^{(r)}-I)\Delta$ since the core channel erases $\Delta$. This criterion would require a static residual evaluation. The vanishing of the first term by itself does not bound the population difference.

A second transfer uses only one-edge conditional divergence under the stationary input of the **exact** generator. Write $A(s)=N^{-1}\sum_f D_{\rm KL}(P_f(\cdot|s)\Vert P_f^{(r)}(\cdot|s))$ for the mean over physical edges, with each KL on the joint two-species orbit. Define $I=\mathbb E_qA$ and $v^2=\operatorname{Var}_q A$. For $\mu=(q+q_h)/2$, put

$$
c=\tfrac12\sqrt{\left((1-p)^2/p+p^2/(1-p)\right)^2-1}.
$$

The physical likelihood ratio of flipping both error bits at a specified edge is a product of independent single-species ratios, each of mean one and second moment $(1-p)^2/p+p^2/(1-p)$. Passing to complete labels is a deterministic projection and contracts the squared centered likelihood norm. Thus $\|\mu/q-1\|_{2,q}\le c$. For the mixture over all $L^2$ translations of the perturbed horizontal edge, the analogous bound is $c/L$, because the physical likelihood ratios for distinct edges are independent. The observable $A$ is translation invariant. Since the exact bath commutes with translations and its population gap is at least one, $\mathbb E_{P_u\mu} A\le I+(c/L)e^{-u}v$. Comparing the exact and buffered marked population path laws starting at the same $\mu$ therefore gives

$$
\mathrm{KL}_{\mu}(t)\le N\{t I + (1-e^{-t})(c/L)v\}.
$$

For an undisturbed input the path KL is $NtI$. Comparing terminal populations to the exact bath using Pinsker, bounding exact population contraction by $ce^{-t}/2$, and adding the buffered coherent term gives

$$
D_{\rm disturbance}^{(r)}(t)\le D_r(t)+\sqrt{\mathrm{KL}_\mu(t)/2}
 +\tfrac12(c+1)e^{-t}.
$$

Each substitution of a sampled $I$, $v$ or $D_r$ requires its own uncertainty treatment. A small stationary-input drift alone supplies no bound on the second term. Although a Petz update at the disturbed edge depends only on the partial trace there, the autonomous process also updates other edges before the first core clock. The no-core-event bound for the coherent component does not automatically apply to the full rotation or to a physical reset channel.

## Finite-time distinguishing measurements

We measured the same minimum-weight decoder event on the saved stationary paths, using all 512 paired inputs and endpoints at each $L=32$ setting and 384 at $L=40$. The implementation pairs syndrome defects using their shortest-path distances on the torus. Any such pairing specifies a parity correction. Conversely any correcting chain decomposes into paths joining its odd vertices and closed loops, so its weight is at least the minimum total pairing length. When a minimum-cost assignment consists only of even cycles, selecting the cheaper alternating pairing in each cycle attains the assignment lower bound. For other syndromes the code solves the integer perfect-matching problem. A deterministic shortest path on a half-circumference tie avoids the chosen parity cut.

The following counts measure failure of either logical parity at $t=8$. No initial pair in these runs failed this test.

| $L$ | Endpoints | $r=5$ | $r=6$ | $r=7$ | $r=8$ |
|---:|---:|---:|---:|---:|---:|
|32|512|12|3|2|1|
|40|384|8|2|1|0|

For the radius-eight measurement the simultaneous 95% upper limits on the binary-outcome distance at $t=8$ are 0.02073 and 0.02127. These upper limits describe the measured logical event. They do not upper-bound the global trace distance. The results table also reports global lower bounds. For each cell, separate Clopper–Pearson tails bound the two paired change probabilities and the evolved event probability. The exact contour bound on the target failure probability gives a second interval for the signed gap. We combine them by sharing the error budget across the six one-sided tails and 32 measured cells. [Paired decoder results](../data/ll_stationary_witness.csv)

A second test measures a finite-time change in local syndrome geometry across the full lattice. For each species, flag all defects whose Manhattan ball of radius $k$ contains no other defect of that species. The joint binary event is that some defect is flagged. Such a defect must be paired across a distance greater than $k$ by any syndrome correction. Four predetermined choices $k=2,3,4,5$ are tested on each saved endpoint. At $t=8,r=5$ the global drift exceeds 0.1099 on $L=32$ and 0.1253 on $L=40$ (rounded down). These lower confidence limits are simultaneous across the 128 size, radius, time and shell comparisons, using both signs of the paired-change gap. At larger radii this measurement leaves a 0.05 global tolerance open. [Syndrome measurement results](../data/ll_stationary_geometry.csv)

Reproduce from the stationary trajectory directory generated by `scripts.run_ll_stationary`. The measurements reuse its saved physical representatives, and depend only on complete stabilizer labels.

```sh
python3 -m scripts.ll_contour_witness --raw-dir /tmp/petz_ll_paths --family-size 32
python3 -m scripts.ll_contour_geometry --raw-dir /tmp/petz_ll_paths
python3 -m pytest -q tests/test_ll_contour.py
```

## A full-disturbance upper bound from the same stationary histories

A marked target-initialized history supplies a second use of the stationary simulation. Let $T$ be the first ring on the designated core. Condition on the entire clock schedule. On $T\le t$ there is a bijection between histories starting at $q$ and those starting at $q_h$. Translate every label strictly before $T$ by $h$. At the core event, compose the Pauli mark with $Y$ (up to its irrelevant scalar phase); every subsequent label and mark stays unchanged. The two initial densities agree, $q_h(s_0+h)=q(s_0)$. The conditional probability of the arrival at the core agrees since both incoming labels belong to its same orbit. The ratio of the paired shifted and unshifted history weights is consequently

$$
W=\prod_{j:\tau_j<T}
 \frac{P^{(r)}_{f_j}(s_j+h\mid O_{f_j}(s_{j-1}+h))}
      {P^{(r)}_{f_j}(s_j\mid O_{f_j}(s_{j-1}))}.
$$

The weights in this expression are ordinary positive population transition probabilities, with both species updated at one clock ring. The two paired histories have identical endpoints on $T\le t$. Their endpoint TV on that clock schedule therefore cannot exceed their full history TV, which is $\mathbb E[(1-W)_+]$ under the target-initialized path law. For schedules with $T>t$, use the upper limit one for population TV. Their mass is $e^{-t}$ independent of the input. With the bounded score $X_t=\mathbf{1}_{T\le t}(1-W)_+$ this proves

$$
\operatorname{TV}(P_t^{(r)}q_h,P_t^{(r)}q)\le e^{-t}+\mathbb E X_t,\qquad
D_{\rm disturbance}^{(r)}(t)\le e^{-t}+\tfrac12\mathbb E X_t.
$$

The second estimate includes the rotated state's half-mixture of populations and its coherent term described above. A smaller valid upper limit at an earlier time also bounds the later distance by contraction. A path generated for a stationary-input drift calculation can record $X_t$ without changing any random draw or evolved state. The extra work comprises local conditional evaluations only at events before the core clock whose patch contains the core. A clock-independent choice of the reference core and iid target starting labels are required for this estimator. [Implementation](../src/ll_stationary.py) · [Finite-torus history enumeration and path-preservation tests](../tests/test_ll_contour.py)

## A global drift exclusion at radius six

The minimum-weight correction also gives a spatial measurement before the observed logical bits are lost. For each complete label and cutoff $k$, the event is that either residual parity is one **or** at least one chosen correction pair in either species is separated by torus distance at least $k$. Six cutoffs, $k=3,\ldots,8$, were evaluated at times 4 and 8. Because the target law is common to the four independently sampled radii, all initial labels at one size can estimate its event probability. Each initial label enters that pool once. For each cell we combine the lower confidence limits obtained from the paired positive/negative counts and from the endpoint success probability minus the pooled target success probability. A single family accounts for three one-sided Clopper–Pearson bounds per cell plus one per pooled target probability (300 statements).

At $r=6,t=8,k=5$, the chosen correction had a long pair or a residual logical error in 52 of 512 evolved labels at $L=32$ and 68 of 384 at $L=40$. The event occurred in zero of 2,048 and zero of 1,536 pooled target labels, respectively. Its simultaneous global drift lower bounds exceed 0.0555 and 0.1082. The $L=40$ lower bound improves to 0.1225 at $k=4$. The same family gives lower bounds of 0.4079 and 0.4534 at $r=5,t=8$. At $r=7$ the readout detects drift above 0.0053 for each size and leaves 0.05 unresolved. [Fixed optimum-correction measurements and counts](../data/ll_stationary_long_pairs.csv)

We also evaluated the initial generator applied to the target and divided by its probability, $G(s)=\sum_f(g_f(s)-1)$ with $g_f(s)=\prod_a P^{(r)}_{f,a}(s_a\mid O_{f,a})/P_{f,a}(s_a\mid O_{f,a})$. Eight readouts aggregate its contributions over all edges, including signed, positive, negative, maximum and thresholded terms. Before calling the full and patch probability routines, we map each measured syndrome and logical parity to a deterministic sparse chain. The chain is obtained from the same minimum-cost pairing, with a fixed shortest path and a fixed horizontal loop if needed to match the measured bit. This makes numerical failure categories functions only of the measured labels. The three times (initial, 4, 8) and all six $r=6,7,8$ size/radius settings give 8,064 feature evaluations, using about 497 worker-seconds. Training on the independent opposite-size trajectories selects a threshold for each comparison, leaving every row at the evaluated size held out.

For the threshold on the ideal numerical score, unavailable outcomes are assigned their worst value separately for the initial and evolved label; the resulting conservative lower limits remain zero across the 12 cases. Two further tests explicitly include an unresolved canonical field evaluation as a separate outcome. The unresolved-category-only measurement occurred in 63 of 384 evolved labels and zero initial labels at $L=40,r=6,t=8$, giving a lower limit of 0.0902 in the 36-comparison family. This readout detects an algorithm-defined category. An unresolved value supplies no estimate of $G(s)$ there. The measured long-pair result above gives a stronger exclusion using only integer distances. [Score tests and counts](../data/ll_stationary_score_witness.csv) · [Per-label features](../data/ll_stationary_score_witness_scores.csv.gz) · [Frozen training coefficients](../data/ll_stationary_score_witness_tests.json)

```sh
python3 -m scripts.ll_stationary_long_pairs --raw-dir /tmp/petz_ll_paths
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m scripts.ll_stationary_score_witness --raw-dir /tmp/petz_ll_paths
```
