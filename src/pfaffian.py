"""Homology-resolved low-temperature expansion in Bernoulli units (natural logs)."""
import ctypes
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np


@lru_cache(None)
def _library():
    # Each process builds in its own directory, so parallel jobs never share a partial build.
    with tempfile.TemporaryDirectory() as directory:
        lib = Path(directory) / "skew.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++11", "-shared", "-fPIC",
                        str(Path(__file__).with_name("skew.cpp")), "-o", str(lib)], check=True)
        fn = ctypes.CDLL(str(lib)).torus_pf
        fn.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
                       ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        fn.restype = ctypes.c_int
        return fn


def signed_pfaffian(weights, tx, ty):
    L = len(weights)
    if weights.shape != (L, L, 2):
        raise ValueError("expected an L by L array of horizontal and vertical bond pairs")
    logabs = ctypes.c_double()
    sign = _library()(L, np.ascontiguousarray(weights, dtype=float), tx, ty, ctypes.byref(logabs))
    return sign, logabs.value


def _sum_structures(weights):
    terms = [signed_pfaffian(weights, tx, 1) for tx in (0, 1)]
    scale = max(v for _, v in terms)
    if not np.isfinite(scale):
        raise ArithmeticError("singular spin structures")
    values = np.array([s * np.exp(v-scale) for s, v in terms])
    total = values.sum()
    if total <= 1.e-9 * np.abs(values).sum():
        raise ArithmeticError("ill-conditioned homology projection; change representative or backend")
    return scale + np.log(total / 2)


def log_probability(L, species, physical_error, rates):
    """Use an explicit representative binary vector; rates may include erased bonds at 1/2."""
    E = np.asarray(physical_error, dtype=bool).reshape(L,L,2)
    p = np.broadcast_to(np.asarray(rates,dtype=float), (2*L*L,)).reshape(L,L,2)
    if not np.all((p > 0) & (p <= .5)):
        raise ValueError("rates must lie in (0, 1/2]")
    if np.all(p == .5):
        return -L*L*np.log(2.)
    mass = np.where(E,p,1-p)
    odds = np.where(E,(1-p)/p,p/(1-p))
    if species == "X":
        # Dual vertices are plaquettes indexed by their lower-left corner.
        weights = np.stack((np.roll(odds[:,:,1],-1,axis=1),np.roll(odds[:,:,0],-1,axis=0)),axis=-1)
    elif species == "Z":
        weights = odds
    else:
        raise ValueError("expected species X or Z")
    return np.log(mass).sum() + _sum_structures(weights)


def logq(oracle, species, label, region=None):
    """Scalar entry point using a GF(2) representative, with explicit cancellation checks."""
    lat = oracle.lat
    rep = lat.representative(species, int(label))
    bits = [(rep >> e) & 1 for e in range(lat.N)]
    p = np.broadcast_to(oracle.rates[species], (lat.N,)).copy()
    if region is not None:
        kept = np.zeros(lat.N, dtype=bool)
        kept[list(region)] = True
        p[~kept] = .5
    return log_probability(lat.L, species, bits, p)
