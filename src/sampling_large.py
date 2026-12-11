"""Compact forward paths with exact strip or finite-range marginal queries.

A marginal is constant on the span of all erased-edge shifts. Gaussian
elimination compresses it to the observed quotient before positive convolution.
"""
from functools import lru_cache

import numpy as np
from scipy.special import expit

from .dynamics import Basis, ball, parity as bit_parity
from .oracle import ProbabilityOracle
from .sampling import Bath, PAULIS, parity


def quotient(lat, species, region):
    """Linear forms spanning the orthogonal complement to the erased shifts."""
    pivots = {}
    for e, col in enumerate(lat.columns[species]):
        if e in region:
            continue
        while col:
            j = col.bit_length()-1
            if j not in pivots:
                pivots[j] = col
                break
            col ^= pivots[j]
    forms = []
    for j in range(lat.m):
        if j in pivots:
            continue
        v = 1 << j
        for pivot, row in sorted(pivots.items()):
            v |= bit_parity(v & row) << pivot
        forms.append(v)
    return forms


def local_conditional(lat, sp, p, e, radius):
    region = set(ball(lat,e,radius))
    forms = quotient(lat,sp,region)
    def project(col):
        return sum(bit_parity(m & col) << j for j,m in enumerate(forms))
    if len(forms) > 20:
        raise ValueError("regional syndrome table exceeds 2^20 entries; use a smaller radius")
    q = np.zeros(1 << len(forms))
    q[0] = 1.
    idx = np.arange(len(q))
    for k in sorted(region):
        d = project(lat.columns[sp][k])
        q = (1-p)*q + p*q[idx ^ d]
    d = project(lat.columns[sp][e])
    return forms, q / (q+q[idx ^ d])


class PathBath(Bath):
    """Forward-only bath, with arbitrary-width Python integers for raw labels."""
    def __init__(self, lat, px, pz, radius=None):
        self.lat, self.basis = lat, Basis(lat)
        self.m, self.mask = lat.m, (1 << lat.m)-1
        self.label_dtype = np.int64 if lat.N < 63 else object
        self.p, self.radius = (px,pz), radius
        actions = [[self.basis.pauli(e, p) for p in PAULIS] for e in range(lat.N)]
        self.d = np.array([[x[0] for x in row] for row in actions], dtype=self.label_dtype)
        self.sign = np.array([[x[1] for x in row] for row in actions], dtype=self.label_dtype)
        self.phase = np.array([[x[2] for x in row] for row in actions], dtype=complex)
        if radius is None:
            oracle = ProbabilityOracle(lat, px, pz, cache_size=16000)
            @lru_cache(maxsize=32000)
            def keep(species, e, s):
                if self.p[int(species=="Z")] == .5:
                    return .5
                key = s ^ lat.columns[species][e]
                return expit(oracle.logq(species,s)-oracle.logq(species,key))
            self.keep_single = keep
        else:
            self.forms, self.conditional = [], []
            for sp,p in zip(("X","Z"), self.p):
                rows = [local_conditional(lat,sp,p,e,radius) for e in range(lat.N)]
                # On a small torus a wrapping ball can see the vertical MES
                # logical differently for its two orientations.
                dim = max(len(f) for f,_ in rows)
                forms = np.zeros((lat.N,dim),dtype=self.label_dtype)
                conditionals = np.full((lat.N,1 << dim), np.nan)
                for e,(f,q) in enumerate(rows):
                    forms[e,:len(f)] = f
                    conditionals[e,:len(q)] = q
                self.forms.append(forms)
                self.conditional.append(conditionals)

    def forward_keep(self, e, s):
        ee = np.broadcast_to(e,s.shape)
        out = []
        for j, (sp, v) in enumerate(zip(("X","Z"),(s & self.mask, s >> self.m))):
            if self.radius is None:
                values = [self.keep_single(sp,int(k),int(label)) for k,label in zip(ee.flat,v.flat)]
                out.append(np.reshape(values,v.shape))
            else:
                keys = np.zeros(v.shape, dtype=np.int64)
                for i, row in enumerate(self.forms[j].T):
                    keys |= ((1.-parity(v & row[e]))/2).astype(np.int64) << i
                out.append(self.conditional[j][e,keys])
        return tuple(out)
