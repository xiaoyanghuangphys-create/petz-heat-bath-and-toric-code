"""Compact forward unraveling and signed backward replicas in raw stabilizer labels.

Arrays are batched over independent trajectories. The lookup-table backend is
intended for L<=4. Every edge has its own unit-rate Poisson clock.
"""

import numpy as np
from scipy.special import logsumexp

from .oracle import table
from .dynamics import Basis, ball, disturbance

PAULIS = ("I", "X", "Z", "Y")


def parity(x):
    """Vectorized (-1)**popcount for nonnegative labels."""
    x = np.asarray(x)
    if x.dtype == object:
        out = np.ones(x.shape)
        while np.any(x):
            out *= parity((x & ((1 << 64)-1)).astype(np.uint64))
            x = x >> 64
        return out
    x = x.astype(np.uint64, copy=False)
    x = x ^ (x >> np.uint64(32))
    x = x ^ (x >> np.uint64(16))
    x = x ^ (x >> np.uint64(8))
    x = x ^ (x >> np.uint64(4))
    return 1. - 2. * ((np.uint64(0x6996) >> (x & np.uint64(15))) & np.uint64(1))


def discrete(rng, probabilities):
    """Choose a column of each row of a nonnegative categorical table."""
    cum = np.cumsum(probabilities, axis=-1)
    return np.sum(cum <= rng.random(cum.shape[:-1])[..., None] * cum[..., -1:], axis=-1)


class LocalChannel:
    """Expand a local Kraus instrument in Pauli actions (shift, signmask, phase).

    Each Kraus operator is a list of (complex coefficient, Pauli action).
    Several Pauli terms may have the same shift. They interfere coherently.
    """
    def __init__(self, kraus):
        self.kraus = kraus
        offsets = sorted({d for row in kraus for _, (d, _, _) in row})
        self.offsets = np.array(offsets, dtype=object if max(offsets).bit_length() >= 63 else np.int64)
        self.col = {d: i for i, d in enumerate(self.offsets)}
        self.h = sorted({int(d ^ f) for row in kraus for _, (d, _, _) in row
                         for _, (f, _, _) in row} | {0})

    @classmethod
    def on_edge(cls, model, edge, name):
        return cls([[(coeff, model.basis.pauli(edge, p)) for p, coeff in row.items()]
                    for row in disturbance(name)])

    def amplitudes(self, s, row):
        a = np.zeros((len(s), len(self.offsets)), dtype=complex)
        for coeff, (d, m, f) in row:
            a[:, self.col[d]] += coeff * f * parity(s & m)
        return a

    def draw(self, rng, s):
        amplitudes = np.array([self.amplitudes(s, row) for row in self.kraus])
        prob = np.sum(abs(amplitudes)**2, axis=2).T
        k = discrete(rng, prob)
        i = np.arange(len(s))
        return s[:, None] ^ self.offsets, amplitudes[k, i] / np.sqrt(prob[i, k, None])

    def terminal(self, model, s, h):
        """z_h(s,0), summed over common Kraus and input label."""
        z = np.zeros(len(s), dtype=complex)
        logden = .5 * (model.logq(s) + model.logq(s ^ h))
        for d in self.offsets:
            if d ^ h not in self.col:
                continue
            source = s ^ d
            weight = np.exp(model.logq(source) - logden)
            for row in self.kraus:
                a = self.amplitudes(source, row)
                z += weight * a[:, self.col[d]] * a[:, self.col[d ^ h]].conj()
        return z


class Bath:
    """Full single-species tables and edge conditionals for exact or buffered bath."""
    def __init__(self, lat, px, pz, radius=None):
        self.lat, self.basis = lat, Basis(lat)
        self.m = lat.L**2
        self.label_dtype = np.int64
        self.mask = (1 << self.m) - 1
        self.p = (px, pz)
        self.radius = radius
        self.logs, self.keep, self.local = [], [], []
        for species, p in zip(("X", "Z"), self.p):
            logq = np.log(np.asarray(table(lat, species, p), dtype=float))
            self.logs.append(logq)
            ids = np.arange(len(logq))
            exact, local = [], []
            for e, d in enumerate(lat.columns[species]):
                exact.append(logq - np.logaddexp(logq, logq[ids ^ d]))
                if radius is not None:
                    region = ball(lat, e, radius)
                    logb = np.log(np.asarray(table(lat, species, p, region=region), dtype=float))
                    local.append(logb - np.logaddexp(logb, logb[ids ^ d]))
            self.keep.append(np.array(exact))
            self.local.append(self.keep[-1] if radius is None else np.array(local))
        actions = [[self.basis.pauli(e, p) for p in PAULIS] for e in range(lat.N)]
        self.d = np.array([[x[0] for x in row] for row in actions], dtype=np.int64)
        self.sign = np.array([[x[1] for x in row] for row in actions], dtype=np.int64)
        self.phase = np.array([[x[2] for x in row] for row in actions], dtype=complex)

    def logq(self, s):
        return self.logs[0][s & self.mask] + self.logs[1][s >> self.m]

    def log_prob(self, e, s, local):
        keep = self.local if local else self.keep
        return keep[0][e, s & self.mask] + keep[1][e, s >> self.m]

    def draw_target(self, rng, n):
        s = np.zeros(n, dtype=self.label_dtype)
        for j, (key, p) in enumerate(zip(("X", "Z"), self.p)):
            for d in self.lat.columns[key]:
                s ^= (rng.random(n) < p).astype(self.label_dtype) * (int(d) << (j * self.m))
        return s

    def forward_keep(self, e, s):
        return (np.exp(self.local[0][e, s & self.mask]),
                np.exp(self.local[1][e, s >> self.m]))

    def forward_step(self, rng, e, s, a):
        """Choose a common Pauli translation with its Born probability."""
        dest = s[:, None, :] ^ self.d[e, :, None]
        x, z = self.forward_keep(e[:,None], s)
        prob = np.stack((x*z, (1-x)*z, x*(1-z), (1-x)*(1-z)), axis=1)
        k = discrete(rng, np.sum(prob * abs(a[:, None, :])**2, axis=2))
        i = np.arange(len(k))
        phase = self.phase[e, k, None] * parity(self.sign[e, k, None] & s)
        b = a * phase * np.sqrt(prob[i, k])
        return dest[i, k], b / np.linalg.norm(b, axis=1, keepdims=True)

    def forward(self, rng, channel, n, times, observables, mean_checks=False):
        s, a = channel.draw(rng, self.draw_target(rng, n))
        output, previous = [], 0.
        for t in times:
            counts = rng.poisson(self.lat.N * (t-previous), n)
            for step in range(int(counts.max())):
                i = np.flatnonzero(counts > step)
                e = rng.integers(self.lat.N, size=len(i))
                s[i], a[i] = self.forward_step(rng, e, s[i], a[i])
            sample = {name: pauli_mean(action, s, a) for name, action in observables.items()}
            if mean_checks:
                sample.update(self.mean_checks(s,a))
            output.append(sample)
            previous = t
        return output

    def mean_checks(self, s, a):
        """Translate-average the stabilizer expectations within every independent path."""
        obs = {}
        checks = (1 << (self.m-1))-1
        for key, labels in (("mean_plaquette",s & checks),("mean_star",(s >> self.m) & checks)):
            # The product of all m checks is I, so the omitted bit is the parity.
            weight = np.fromiter((bin(int(k)).count("1") for k in labels.flat), int).reshape(s.shape)
            profile = 1-2.*(weight + weight%2)/self.m
            obs[key] = np.sum(abs(a)**2 * profile, axis=1)
        return obs

    def backward_rows(self, e, s, h):
        """Log magnitudes of four coefficients and their conjugation signs."""
        u = s[:, None] ^ self.d[e]
        logw = .5 * (self.log_prob(e[:, None], u, False)
                     + self.log_prob(e[:, None], u ^ h, False))
        if self.radius is not None:
            for v in (s, s ^ h):
                logw += .5 * (self.log_prob(e, v, True) - self.log_prob(e, v, False))[:, None]
        return u, logw, parity(self.sign[e] & h)

    def backward(self, rng, channel, s, h, t):
        """One replica at each starting label, with independent clocks."""
        s = s.copy()
        n = len(s)
        counts = rng.poisson(self.lat.N*t, n)
        log_weight = np.zeros(n)
        phase = np.ones(n)
        alive = np.ones(n, dtype=bool)
        for step in range(int(counts.max())):
            i = np.flatnonzero((counts > step) & alive)
            if not len(i):
                break
            e = rng.integers(self.lat.N, size=len(i))
            u, logw, sign = self.backward_rows(e, s[i], h)
            mass = logsumexp(logw, axis=1)
            if self.radius is None:
                if np.max(mass) > 1e-12:
                    raise ArithmeticError("Exact backward row mass exceeds 1")
                alive[i] = np.log1p(-rng.random(len(i))) <= mass
            else:
                log_weight[i] += mass
            k = discrete(rng, np.exp(logw - mass[:, None]))
            s[i] = u[np.arange(len(i)), k]
            phase[i] *= sign[np.arange(len(i)), k]
        vals = np.zeros(n, dtype=complex)
        z = channel.terminal(self, s[alive], h)
        if self.radius is None and h == 0:
            z -= 1
        with np.errstate(over="raise", invalid="raise"):
            vals[alive] = phase[alive] * np.exp(log_weight[alive]) * z
        if self.radius is not None and h == 0:
            vals -= 1
        return vals

    def replicate(self, seeds, channel, n, t):
        """Unbiased E2^2. Each sector uses both replicas at the same target s."""
        outer, first, second = [np.random.default_rng(seed) for seed in seeds.spawn(3)]
        s = self.draw_target(outer, n)
        pop, coh = np.zeros(n), np.zeros(n)
        weights = []
        for h in channel.h:
            w = np.exp(.5 * (self.logq(s ^ h) - self.logq(s)))
            a = self.backward(first, channel, s, h, t)
            b = self.backward(second, channel, s, h, t)
            target = coh if h else pop
            target += w * (a.conj() * b).real
            weights.append(w.sum()**2 / np.dot(w, w))
        return pop, coh, min(weights)


def pauli_mean(action, s, a):
    """Trajectory expectation of a Hermitian Pauli, allowing sparse support."""
    d, m, phase = action
    out = np.zeros(len(s), dtype=complex)
    for j in range(s.shape[1]):
        matches = s == (s[:, j] ^ d)[:, None]
        dest_amp = np.sum(matches * a, axis=1)
        out += dest_amp.conj() * a[:, j] * phase * parity(s[:, j] & m)
    if np.max(abs(out.imag)) > 2e-12:
        raise ArithmeticError("Hermitian observable with complex expectation")
    return out.real


def nested_trace(model, channel, edge, seed, n, counts, t, batch=64):
    """Sample q(O) and form independent upper-triangle entry estimates within O.

    Prefixes of a common inner sample allow paired comparisons across inner sizes.
    Hermitian conjugation supplies the lower triangle. Every estimated matrix is
    unbiased before the nonlinear trace norm, without positivity projection.
    """
    if min(counts)<2:
        raise ValueError("all inner sizes must be >=2 to estimate conditional variance")
    outer, walks = [np.random.default_rng(s) for s in seed.spawn(2)]
    shifts = model.d[edge]
    orbit = model.draw_target(outer,n)[:,None] ^ shifts
    reps = orbit.min(axis=1)
    draws = max(counts)
    estimates = {k: np.empty(n) for k in counts}
    variance = {k: np.empty(n) for k in counts}
    for start in range(0,n,batch):
        sl = slice(start,min(n,start+batch))
        states = reps[sl,None] ^ shifts
        size,b = states.shape
        logq = model.logq(states)
        logmass = logsumexp(logq,axis=1)
        blocks = {k: np.zeros((size,b,b), dtype=complex) for k in counts}
        var = {k: np.zeros(size) for k in counts}
        for a, x in enumerate(shifts):
            for j in range(a,b):
                h = x ^ shifts[j]
                if h not in channel.h:
                    continue
                s = np.repeat(states[:,a],draws)
                vals = model.backward(walks,channel,s,h,t).reshape(size,draws)
                weight = np.exp(.5*(logq[:,a]+logq[:,j])-logmass)
                vals *= weight[:,None]
                for k, block in blocks.items():
                    initial = vals[:,:k]
                    block[:,a,j] = initial.mean(axis=1)
                    block[:,j,a] = block[:,a,j].conj()
                    var[k] += (1 if a==j else 2)*initial.var(axis=1,ddof=1)/k
        for k,block in blocks.items():
            estimates[k][sl] = np.abs(np.linalg.eigvalsh(block)).sum(axis=1)/2
            variance[k][sl] = var[k]
    return estimates, variance


def multi_replica(model, seed, channel, n, copies, t, batch=256):
    """Average all distinct conditional replica pairs at each starting label.

    This computes a U-statistic. Replicas share their (s,h) and otherwise have
    independent Poisson clocks and marks. Use the final per-s sum as the
    independent unit when estimating uncertainties.
    """
    outer, walks = [np.random.default_rng(s) for s in seed.spawn(2)]
    starts = model.draw_target(outer,n)
    pop,coh = np.zeros(n), np.zeros(n)
    ess = []
    for h in channel.h:
        weight = np.exp(.5*(model.logq(starts ^ h)-model.logq(starts)))
        ess.append(weight.sum()**2/np.dot(weight,weight))
        out = coh if h else pop
        for first in range(0,n,batch):
            sl = slice(first, min(first+batch,n))
            s = np.repeat(starts[sl],copies)
            z = model.backward(walks, channel,s,h,t).reshape(-1,copies)
            cross = abs(z.sum(axis=1))**2 - (abs(z)**2).sum(axis=1)
            out[sl] += weight[sl]*cross/(copies*(copies-1))
    return pop,coh,min(ess)
