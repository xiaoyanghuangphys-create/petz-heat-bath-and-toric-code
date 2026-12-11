"""Signed Pauli representation and deterministic evolution on occupied offsets."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.stats import poisson


def parity(n):
    return bin(int(n)).count("1") % 2


def rows_from_columns(columns, m):
    return [sum(((int(col) >> i) & 1) << e for e, col in enumerate(columns))
            for i in range(m)]


def right_inverse(rows):
    """Solve rows dot x = e_i for every i over GF(2) (free bits zero)."""
    rows = list(rows)
    rhs = [1 << i for i in range(len(rows))]
    pivots = []
    for i in range(len(rows)):
        if not rows[i]:
            raise ValueError("dependent CSS constraints")
        pivot = rows[i] & -rows[i]
        pivots.append(pivot)
        for j, val in enumerate(rows):
            if i != j and val & pivot:
                rows[j] ^= rows[i]
                rhs[j] ^= rhs[i]
    return [sum(p for p, v in zip(pivots, rhs) if v >> i & 1)
            for i in range(len(rows))]


def combination(masks, coefficients):
    result = 0
    while coefficients:
        bit = coefficients & -coefficients
        result ^= masks[bit.bit_length() - 1]
        coefficients ^= bit
    return result


class Basis:
    """Labels |s> = D(s)|ell>, using commuting pure CSS destabilizers."""
    def __init__(self, lat):
        self.lat = lat
        self.m = lat.N // 2
        self.zchecks = rows_from_columns(lat.columns["X"], self.m)
        self.xchecks = rows_from_columns(lat.columns["Z"], self.m)
        self.dx = right_inverse(self.zchecks)
        self.dz = right_inverse(self.xchecks + self.dx)[:self.m]

    def string(self, xmask, zmask):
        """Hermitian Pauli i^popcount(x&z) X(x) Z(z)."""
        xmask, zmask = int(xmask), int(zmask)
        a = int(self.lat.label("X", xmask))
        b = int(self.lat.label("Z", zmask))
        shift = a | (b << self.m)
        sign = sum(parity(d & zmask) << i for i, d in enumerate(self.dx))
        sign |= sum(parity(d & xmask) << (self.m + i) for i, d in enumerate(self.dz))
        dx = combination(self.dx, a)
        dz = combination(self.dz, b)
        phase = 1j ** bin(xmask & zmask).count("1") * (-1)**parity(dz & (xmask ^ dx))
        return shift, sign, phase

    @lru_cache(maxsize=None)
    def pauli(self, edge, name):
        bit = 1 << edge
        return self.string(bit if name in ("X", "Y") else 0, bit if name in ("Y", "Z") else 0)


def ball(lat, edge, radius):
    """Q: union of primal and dual line-graph balls, each grown separately."""
    L = lat.N // 2
    L = int(np.sqrt(L))
    def cell(x, y):
        return (y % L) * L + x % L
    ends, faces = [], []
    for e in range(lat.N):
        y, x = divmod(e // 2, L)
        h = int(e % 2 == 0)
        ends.append({cell(x, y), cell(x+h, y+1-h)})
        faces.append({cell(x, y), cell(x-(1-h), y-h)})
    result = set()
    for pairs in (ends, faces):
        reached = {edge}
        for _ in range(radius):
            vertices = set.union(*(pairs[i] for i in reached))
            reached = {i for i, pair in enumerate(pairs) if pair & vertices}
        result.update(reached)
    return tuple(sorted(result))


def disturbance(name):
    """Kraus expansions on one physical edge, in the Hermitian Pauli convention."""
    if name == "identity":
        return [{"I": 1.0}]
    if name == "bitflip":
        return [{"I": np.sqrt(.7)}, {"X": np.sqrt(.3)}]
    if name == "rotation":
        return [{"I": np.sqrt(.5), "Y": -1j*np.sqrt(.5)}]
    if name in ("damping", "reset"):
        gamma = .5 if name == "damping" else 1.
        a, b = np.sqrt(1-gamma), np.sqrt(gamma)/2
        return [{"I": (1+a)/2, "Z": (1-a)/2}, {"X": b, "Y": 1j*b}]
    raise ValueError(f"unknown disturbance: {name}")


def vector_sign(labels, mask):
    # Integer lookup avoids version-dependent popcount ufuncs.
    signs = np.ones(len(labels), dtype=np.int8)
    while mask:
        bit = mask & -mask
        signs[(labels & bit) != 0] *= -1
        mask ^= bit
    return signs


class SectorModel:
    """Density vector rho_h[s]=<s|rho|s xor h>. Count one clock per physical edge."""
    def __init__(self, lat, px, pz, radius=None):
        from .oracle import table
        self.lat = lat
        self.basis = Basis(lat)
        self.m = lat.N // 2
        self.n = 1 << self.m
        self.labels = np.arange(self.n**2, dtype=np.int32)
        self.qx = table(lat, "X", px)
        self.qz = table(lat, "Z", pz)
        self.q = np.kron(self.qz, self.qx)
        self.radius = radius
        self.conds = []
        for e in range(lat.N):
            qx, qz = self.qx, self.qz
            if radius is not None:
                region = ball(lat, e, radius)
                qx, qz = table(lat, "X", px, region), table(lat, "Z", pz, region)
            sx, sz = int(lat.columns["X"][e]), int(lat.columns["Z"][e])
            i = np.arange(self.n)
            self.conds.append((qx / (qx + qx[i ^ sx]), qz / (qz + qz[i ^ sz])))
        self._cache = {}

    def initial(self, edge, name):
        rho = {}
        for kraus in disturbance(name):
            terms = []
            for p, coeff in kraus.items():
                shift, sign, phase = self.basis.pauli(edge, p)
                terms.append((shift, coeff * phase * vector_sign(self.labels, sign)))
            for x, ax in terms:
                for y, ay in terms:
                    h = x ^ y
                    if h not in rho:
                        rho[h] = np.zeros(len(self.q), dtype=complex)
                    rho[h] += (ax * ay.conj() * self.q)[self.labels ^ x]
        return {h: np.real_if_close(v) for h, v in rho.items()}

    def edge_factors(self, e, h):
        cx, cz = self.conds[e]
        i = np.arange(self.n)
        fx = np.sqrt(cx * cx[i ^ (h % self.n)])
        fz = np.sqrt(cz * cz[i ^ (h // self.n)])
        return fx, fz

    def edge_action(self, v, e, h):
        fx, fz = self.edge_factors(e, h)
        out = np.zeros_like(v)
        for p in ("I", "X", "Z", "Y"):
            shift, sign, _ = self.basis.pauli(e, p)
            out += (-1)**parity(h & sign) * v[self.labels ^ shift]
        return (out.reshape(self.n, self.n)*fx*fz[:, None]).ravel()

    def jump(self, h):
        """Uniform edge mixture. Sparse assembly only for small label spaces."""
        if h in self._cache:
            return self._cache[h]
        if self.lat.N <= 12:
            size = len(self.q)
            J = sparse.csr_matrix((size, size))
            for e in range(self.lat.N):
                f = np.kron(*self.edge_factors(e, h)[::-1]) / self.lat.N
                for p in ("I","X","Y","Z"):
                    shift, sign, _ = self.basis.pauli(e, p)
                    weights = f * (-1)**parity(h & sign)
                    J += sparse.csr_matrix((weights, (self.labels, self.labels ^ shift)), shape=(size,size))
            op = J.dot
        else:
            from .native_sector import jump_function
            op = jump_function(self, h)
        self._cache[h] = op
        return op

    def evolve(self, rho, t):
        return next(self.evolution(rho, [t]))

    def evolution(self, rho, times):
        # Evolve the perturbation in exact mode, preserving small late-time errors.
        state = {h: v.copy() for h,v in rho.items()}
        if self.radius is None:
            state[0] -= self.q
        previous = 0
        for t in times:
            if t < previous:
                raise ValueError("times must be sorted")
            for h,v in state.items():
                state[h] = uniformize(self.jump(h), v, self.lat.N*(t-previous))
            previous = t
            out = dict(state)
            if self.radius is None:
                out[0] = out[0] + self.q
            yield out

    def metrics(self, sectors, edge):
        shifts = [self.basis.pauli(edge,p)[0] for p in ("I","X","Y","Z")]
        return block_metrics(self.q, sectors, self.labels, shifts)


def uniformize(jump, initial, mean):
    """Poisson expansion with omitted mass <= 1e-15 per interval (float64)."""
    if not mean or not np.any(initial):
        return initial
    if mean > 400:
        half = uniformize(jump, initial, mean/2)
        return uniformize(jump, half, mean/2)
    nmax = int(poisson.isf(1e-15, mean))
    weight = np.exp(-mean)
    current = initial
    result = weight * current
    for k in range(1, nmax+1):
        current = jump(current)
        weight *= mean/k
        result += weight * current
    return result


def block_metrics(q, sectors, labels, shifts):
    delta = dict(sectors)
    delta[0] = delta[0] - q
    pop = np.sum(np.abs(delta[0])**2/q)
    coh = sum(np.sum(np.abs(v)**2/np.sqrt(q*q[labels ^ h])) for h,v in delta.items() if h)
    keep = np.ones(len(labels), bool)
    for h in shifts[1:]:
        keep &= labels < (labels ^ h)
    orbits = labels[keep,None] ^ np.asarray(shifts)
    blocks = np.zeros((len(orbits),4,4), dtype=np.result_type(*delta.values()))
    for i,x in enumerate(shifts):
        for j,y in enumerate(shifts):
            if x ^ y in delta:
                blocks[:,i,j] = delta[x ^ y][orbits[:,i]]
    dist = np.abs(np.linalg.eigvalsh(blocks)).sum()/2
    return dict(D=dist, E2=np.sqrt(pop+coh), E2_pop=np.sqrt(pop), E2_coh=np.sqrt(coh))
