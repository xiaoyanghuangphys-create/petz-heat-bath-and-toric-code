# Global disturbance bounds from coupled histories

The trace distance between the two evolved inputs is nonincreasing for each fixed generator. This permits a holding statement for the disturbance contribution at every time after a verified crossing. The stationary-input drift and the perturbed-input error relative to the original target require separate measurements.

## Two coupled heat baths

Let the core be horizontal edge zero, with raw shift \(h\) induced by a single-edge Pauli. Write \(q_h(s)=q(s+h)\). Draw \(s\sim q\). Set its partner to \(s\) with probability \(\min(1,q_h(s)/q(s))\) and otherwise to \(s+h\). Its marginal law at \(s\) is \(\min(q(s),q_h(s))+(q_h(s)-q(s))_+=q_h(s)\). The probability of initial disagreement is exactly \(\operatorname{TV}(q,q_h)\). We evaluate the log ratio with the signed-Pfaffian oracle at the sampled physical representative.

At each common unit-rate edge-clock event the two populations undergo their buffered binary conditionals for each species. When the complete labels agree, evolve both identically thereafter. If a species' label difference is the selected single-edge shift, the conditional output orbits for that species coincide, so draw one common label. For different orbits, a shared uniform random number couples the probabilities of replacing the selected physical representative bit by one. Each replacement has the required probability of preserving or changing its label. Physical representatives can differ by kernel elements; equality tests use **all** raw label bits, including the observed logical parity. For a fixed edge choice, the two species' uniforms are independent. The clocks are shared across both species.

For the disturbance \(0.7\sigma+0.3 X_e\sigma X_e\) only the \(X\) label changes. Let \(b_X(t)\) be the coupled probability of label disagreement after evolving \(q\) and \(q_{h_X}\). Diagonality and linearity give

\[
D_{\rm disturbance}(t)=0.3\,\operatorname{TV}(P_t q,P_t q_{h_X})\le 0.3\, b_X(t).
\]

This equality becomes observable at time zero since the initial coupling is maximal. At positive times the computed quantity on the right can exceed the actual distance. One can also divide through by \(D_{\rm disturbance}(0)\). The resulting upper bound is the probability of surviving to time \(t\) **conditional on an initial disagreement**.

## A coherent rotation

For \(U=(I-iY_e)/\sqrt{2}\), the initial diagonal distribution equals \((q+q_{h_Y})/2\). The off-diagonal part \(C=-i[Y_e,\sigma]/2\) is supported in the single offset sector \(h_Y\), and \(Y_e C Y_e=-C\). Every buffered Petz map preserves this antisymmetry on that sector. Its twirl commutes with conjugation by \(Y_e\), and conjugating by \(Y_e\) interchanges the two factors \(D_f(s)D_f(s+h_Y)\) in its multiplier. The core twirl annihilates any such antisymmetric operator. Therefore every update history containing a core event sends \(C\) to zero. The remaining histories have probability \(e^{-t}\) and contract the trace norm of the Hermitian operator \(C\). Diagonalizing each two-state orbit gives \(\|C\|_1=\operatorname{TV}(q,q_{h_Y})\) and \(D_{\rm disturbance}(0)=\operatorname{TV}(q,q_{h_Y})/\sqrt{2}\).

We jointly couple the two-species initial distributions \(q,q_{h_Y}\) and count a surviving pair if either raw species label still differs. Writing this probability as \(b_Y(t)\) gives

\[
D_{\rm disturbance}(t)\le \tfrac12\left[b_Y(t)+e^{-t} b_Y(0)\right],
\qquad
\frac{D_{\rm disturbance}(t)}{D_{\rm disturbance}(0)}\le
\frac{\Pr(\text{survives at }t\mid\text{initial disagreement})+e^{-t}}{\sqrt 2}.
\]

Both results apply to the global quantum trace distance. A common Poisson edge clock is essential for the joint species simulation. Each unfinished pair retains independent per-species conditional choices, and after a species coalesces no further evolution of that species is needed to count survivors in the other.

## Interpretation and statistical coverage

Each cell uses 4096 independent histories for the bit flip, or 3072 for the rotation. The same initial samples appear across radii at each size and rate. In each CSV, `upper_est` estimates the right-hand side (or the initial distance at time zero). `upper_pointwise95` uses a one-sided Clopper–Pearson upper limit for a survivor probability. For a rotation at positive time the two required probabilities split the allowed error probability equally. `upper_simultaneous95` applies a further Bonferroni correction across that channel's whole grid of 168 radius–size–rate–time combinations. Conditional-on-initial-disagreement limits in `coupling_relative.csv` are also simultaneous within each channel. Limits apply to exact-model probabilities up to numerical oracle precision. Bounds above a tolerance leave success unresolved.

At time 8 the following entries give simultaneous 95% upper limits for the **global rotation disturbance distance**. For \(p=0.20\), all four radii and all sizes lie below 0.05. At \(p=0.02,r=4\), all sizes pass by time 16. At \(L=16,r=4,t=8\), the LL relative upper is 0.0831, which can establish a large fractional reduction even when the absolute upper is slightly above 0.05. The coupled upper bounds for some small radii at LL remain far above the distance detectable by local measurements.

| p | L | r = 1 | r = 2 | r = 3 | r = 4 |
|---|---:|---:|---:|---:|---:|
| 0.02 | 8 | 0.3539 | 0.2594 | 0.1077 | 0.0112 |
| 0.02 | 12 | 0.3441 | 0.2651 | 0.1455 | 0.0540 |
| 0.02 | 16 | 0.3466 | 0.2768 | 0.1392 | 0.0571 |
| 0.20 | 8 | 0.0077 | 0.0193 | 0.0354 | 0.0470 |
| 0.20 | 12 | 0.0059 | 0.0220 | 0.0368 | 0.0444 |
| 0.20 | 16 | 0.0064 | 0.0206 | 0.0363 | 0.0452 |

The tests compare both paired population marginals against deterministic sector evolution, check absorption and compare the rotation coherence bound to exact small-system norms. Commands from the repository root:

```bash
python3 -m pytest -q tests/test_coupling.py
python3 -m scripts.run_coupling --raw /tmp/petz_coupled_628987
python3 -m scripts.run_coupling_rotation
python3 -m scripts.coupling_relative
```

The optional raw directory contains one NPZ per size, rate and radius. `x_ref, x_flip, z_ref` have shape (independent sample, time, packed physical-error bytes). Bits are little-endian within each byte. Apply the species label map before using these representatives for a measurement. The paired files support independent training/test splits for diagonal-observable estimates of drift and recovery. The CSV seeds and JSON configs suffice to regenerate them.
