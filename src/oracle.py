"""Raw CSS labels and positive probability oracles for a square torus."""
from functools import lru_cache

import numpy as np


class Lattice:
    """Horizontal/vertical edges at (x,y) have indices 2*(y*L+x)+0/1."""

    def __init__(self, L):
        if not isinstance(L, (int, np.integer)) or L < 2:
            raise ValueError("L must be an integer >= 2")
        self.L = int(L)
        self.m = self.L**2
        self.N = 2 * self.m
        self.columns = {}
        self._pivots = {}
        for species in ("X", "Z"):
            cols = []
            for y in range(self.L):
                for x in range(self.L):
                    for d in range(2):
                        if species == "X":
                            sites = [(x, y), (x - d, y - (1 - d))]
                            logical = x == 0 and d == 1
                        else:
                            sites = [(x, y), (x + 1 - d, y + d)]
                            logical = x == 0 and d == 0
                        indices = [(b % L) * L + (a % L) for a, b in sites]
                        col = sum(1 << k for k in indices if k < self.m - 1)
                        cols.append(col | (int(logical) << (self.m - 1)))
            self.columns[species] = tuple(cols)
            pivots = {}
            for edge, col in enumerate(cols):
                support = 1 << edge
                while col:
                    lead = col.bit_length() - 1
                    if lead not in pivots:
                        pivots[lead] = col, support
                        break
                    c, s = pivots[lead]
                    col ^= c
                    support ^= s
            if len(pivots) != self.m:
                raise ArithmeticError("incomplete stabilizer species basis")
            self._pivots[species] = pivots

    def edge(self, x, y, d):
        if d not in (0, 1):
            raise ValueError("edge direction must be 0 or 1")
        return 2 * ((y % self.L) * self.L + x % self.L) + d

    def label(self, species, error):
        error = int(error)
        if error < 0 or error.bit_length() > self.N:
            raise ValueError("physical error mask out of range")
        cols = self.columns[species]
        result = 0
        while error:
            bit = error & -error
            result ^= cols[bit.bit_length() - 1]
            error ^= bit
        return result

    def representative(self, species, label):
        label = int(label)
        if label < 0 or label.bit_length() > self.m:
            raise ValueError("label out of range")
        pivots = self._pivots[species]
        mask = 0
        while label:
            col, support = pivots[label.bit_length() - 1]
            label ^= col
            mask ^= support
        return mask


def edge_rates(lat, p, region=None):
    rates = np.broadcast_to(np.asarray(p, dtype=float), (lat.N,)).copy()
    if not np.all((rates > 0) & (rates <= 0.5)):
        raise ValueError("all rates must belong to (0,1/2]")
    if region is not None:
        keep = np.zeros(lat.N, dtype=bool)
        for edge in region:
            if not isinstance(edge, (int, np.integer)) or not 0 <= edge < lat.N:
                raise ValueError("region must contain edge indices")
            keep[edge] = True
        rates[~keep] = 0.5
    return rates


def table(lat, species, p, region=None):
    """Full positive table via convolution; O(N 2^m) time and O(2^m) space."""
    rates = edge_rates(lat, p, region)
    labels = np.arange(1 << lat.m)
    q = np.zeros(len(labels))
    q[0] = 1
    for prob, col in zip(rates, lat.columns[species]):
        q = (1 - prob) * q + prob * q[labels ^ col]
    if np.min(q) <= 0:
        raise ArithmeticError("underflow in direct convolution")
    return q


def fourier_table(lat, species, p, region=None, dtype=np.float64):
    """Independent FWHT; raise on cancellation floor, never clip."""
    rates = edge_rates(lat, p, region)
    size = 1 << lat.m
    labels = np.arange(size)
    parity = np.fromiter((bin(k).count("1") & 1 for k in range(size)), bool, size)
    chars = np.ones(size, dtype=dtype)
    for prob, col in zip(rates, lat.columns[species]):
        chars[parity[labels & col]] *= 1 - 2 * dtype(prob)
    # The largest exact component bounds absolute roundoff in the butterfly.
    floor = chars.sum() / size * np.finfo(dtype).eps * (lat.m + lat.N)
    for level in range(lat.m):
        half = 1 << level
        view = chars.reshape(-1, 2, half)
        left = view[:, 0].copy()
        right = view[:, 1].copy()
        view[:, 0] = left + right
        view[:, 1] = left - right
    q = chars / size
    if q.min() <= floor:
        raise ArithmeticError("FWHT cancellation floor reached; use positive table")
    return q


class ProbabilityOracle:
    """Exact positive strip contraction on the corresponding RBIM spin graph.

    Closure in x sums the two hidden twists. Region retains edges, with
    exterior couplings set to zero. All probabilities are normalized over the
    original label space including the erased uniform degrees of freedom.
    """

    def __init__(self, lat, pX, pZ, cache_size=2048, backend="transfer"):
        self.lat = lat
        self.rates = {s: edge_rates(lat, p) for s, p in (("X", pX), ("Z", pZ))}
        if backend not in ("transfer", "pfaffian"):
            raise ValueError("backend must be transfer or pfaffian")
        evaluator = self._contract
        if backend == "pfaffian":
            from functools import partial
            from .pfaffian import logq
            evaluator = partial(logq, self)
        self._cached = lru_cache(maxsize=cache_size)(evaluator)
        self._spin_edges = {}
        for species in self.rates:
            # Horizontal bond (x,y)->(x+1,y), vertical (x,y)->(x,y+1).
            horiz = np.empty((lat.L, lat.L), dtype=int)
            vert = np.empty_like(horiz)
            for x in range(lat.L):
                for y in range(lat.L):
                    if species == "X":  # spins on primal vertices
                        horiz[x, y] = lat.edge(x, y, 0)
                        vert[x, y] = lat.edge(x, y, 1)
                    else:  # spins on plaquettes indexed by lower-left corner
                        horiz[x, y] = lat.edge(x+1, y, 1)
                        vert[x, y] = lat.edge(x, y+1, 0)
            self._spin_edges[species] = horiz, vert

    def logq(self, species, label, region=None):
        key = None if region is None else tuple(sorted(set(region)))
        return self._cached(species, int(label), key)

    def _contract(self, species, label, region):
        error = self.lat.representative(species, label)
        rates = edge_rates(self.lat, self.rates[species], region)
        if np.all(rates == 0.5):
            return -self.lat.m * np.log(2.)
        # 'same' is the no-spin-wall bond factor divided by 2 cosh J,
        # including the sign of the representative E.
        flips = np.fromiter(((error >> i) & 1 for i in range(self.lat.N)), bool)
        same = np.where(flips, rates, 1 - rates)
        opposite = np.where(flips, 1 - rates, rates)
        L = self.lat.L
        dim = 1 << L
        # Gauge-fix the first spin of the first column to zero. At closure,
        # a periodic or an antiperiodic horizontal seam is allowed.
        start = np.arange(0, dim, 2)
        batch = np.arange(len(start))
        strip = np.zeros((len(start), dim))
        strip[batch, start] = 1
        states = np.arange(dim)
        horiz, vert = self._spin_edges[species]
        logscale = 0.
        for x in range(L):
            diagonal_log = np.zeros(dim)
            for y, e in enumerate(vert[x]):
                wall = ((states >> y) ^ (states >> ((y + 1) % L))) & 1
                diagonal_log += np.log(np.where(wall, opposite[e], same[e]))
            scale = np.max(diagonal_log)
            strip *= np.exp(diagonal_log - scale)
            logscale += scale
            for y, e in enumerate(horiz[x]):
                block = strip.reshape(len(start), -1, 2, 1 << y)
                left = block[:, :, 0].copy()
                right = block[:, :, 1].copy()
                block[:, :, 0] = same[e] * left + opposite[e] * right
                block[:, :, 1] = opposite[e] * left + same[e] * right
            scale = strip.max()
            if scale <= 0:
                raise ArithmeticError("strip contraction underflow")
            strip /= scale
            logscale += np.log(scale)
        closure = strip[batch, start].sum() + strip[batch, start ^ (dim - 1)].sum()
        if closure <= 0:
            raise ArithmeticError("strip closure underflow")
        return logscale + np.log(closure)
