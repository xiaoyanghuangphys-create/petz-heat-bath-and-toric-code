"""Scalar endpoint/history brackets for global stationary-input trace distance."""
import ctypes
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import subprocess
import numpy as np


@lru_cache(None)
def native():
    base=Path(__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/"scalar.so"
        sources=["scalar_drift.cpp","precise_pf.cpp","skew.cpp"]
        subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++11","-shared","-fPIC",
                        *[str(base/s) for s in sources],"-o",str(lib)],check=True)
        obj=ctypes.CDLL(str(lib)).drift_logs
    obj.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_double,ctypes.c_double,
                  ctypes.c_int,ctypes.c_uint64,np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    return obj


def scores(logs):
    """Average over possible planted indices for the lower Helstrom witness."""
    k=len(logs)
    scale=max(0.,np.max(logs))
    weights=np.exp(logs-scale)
    target=np.exp(-scale)
    mean=weights.mean()
    den=target+mean
    upper=abs(target-mean)/den
    # Prefix/suffix sums exclude each weight without catastrophic cancellation.
    left=np.r_[0.,np.cumsum(weights[:-1])]
    right=np.r_[np.cumsum(weights[:0:-1])[::-1],0.]
    sign=np.sign((k-1)*target-left-right)
    lower=np.mean(sign*(target-weights))/den
    return lower,upper


def intervals(data,alpha=.05):
    n=len(data)
    mean=data.mean(axis=0)
    se=data.std(axis=0,ddof=1)/np.sqrt(n)
    # Both lower & upper pointwise limits jointly at 1-alpha by Bonferroni.
    hoeff=np.array([2.,1.])*np.sqrt(np.log(4/alpha)/(2*n))
    # Selecting the tighter bound uses the simultaneous four-inequality event.
    # Empirical Bernstein has log(2/delta) for each one-sided tail.
    bern=np.sqrt(2*np.log(8/alpha))*se+7*np.array([2.,1.])*np.log(8/alpha)/(3*(n-1))
    pad=np.minimum(bern,hoeff)
    return [*mean,*se,max(0.,mean[0]-pad[0]),min(1.,mean[1]+pad[1])]
