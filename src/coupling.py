"""Global trace-distance bound and paired raw states for the diagonal bit-flip disturbance."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.stats import beta
from .oracle import Lattice
from .pfaffian import log_probability


def maximally_couple_initial(lat, p, core, masks, uniforms):
    """Given original samples, make the translated law by a maximal orbit coupling.

    A sample x stays put with probability min(1,q(x+h)/q(x)). Otherwise move
    it to x+h. The reflection h is an involution. The new law at x is
    min(q(x),q(x+h)) + max(q(x+h)-q(x),0) = q(x+h).
    """
    different = np.empty(len(masks),dtype=np.uint8)
    for i,rep in enumerate(masks):
        other = rep.copy()
        other[core] ^= 1
        dlog = (log_probability(lat.L,"X",other,p)
                - log_probability(lat.L,"X",rep,p))
        different[i] = np.log(uniforms[i]) >= min(0.,dlog)
    return different


@lru_cache(None)
def library(name="coupled_paths"):
    src=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"coupling.so"
        subprocess.run([os.getenv("CXX","c++"),"-std=c++17","-O3","-shared","-fPIC",
                        str(src/"coupling.cpp"),"-o",str(out)],check=True)
        fn=getattr(ctypes.CDLL(str(out)),name)
    byte=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    ulong=np.ctypeslib.ndpointer(np.uint64,flags="C_CONTIGUOUS")
    real=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    ptr=ctypes.c_void_p
    integer=ctypes.c_int
    first=[ptr,ptr,integer,integer,byte,byte,byte,integer,ulong]
    if name=="coupled_y":
        fn.argtypes=first+[ulong,integer,ulong,real,integer,byte]
    else:
        fn.argtypes=first+[integer,ulong,real,integer,byte,byte,byte,byte]
    fn.restype=None
    return fn


def initial_pairs(lat, p, n, seed, core=0):
    rng=np.random.default_rng(seed)
    x=np.asarray(rng.random((n,lat.N))<p,np.uint8)
    z=np.asarray(rng.random((n,lat.N))<p,np.uint8)
    different=maximally_couple_initial(lat,p,core,x,rng.random(n))
    return x,z,different


def sample(lat, p, radius, n, times, seed, core=0, plans=None, initial=None):
    """Return (n,nt,bytes) little-endian packed physical reps for each species/path.

    Decode every saved representative with H before measurement. X_ref and
    Z_ref are the stationary-input path, and X_flip and the SAME Z_ref are
    the initially forced physical-X path. Paths share the Poisson clocks.
    The physical disturbance is their linear mixture (0.7 ref + 0.3 flip).
    """
    from .buffer_oracle import BufferOracle
    if plans is None:
        plans=[BufferOracle(lat,sp,p,radius) for sp in ("X","Z")]
    times=np.ascontiguousarray(times,dtype=float)
    if len(times)==0 or times[0]<0 or np.any(np.diff(times)<=0):
        raise ValueError("observation times must be nonnegative and strictly increasing")
    a,b=np.random.SeedSequence(seed).spawn(2)
    x,z,different=initial if initial is not None else initial_pairs(lat,p,n,a,core)
    if x.shape!=(n,lat.N) or z.shape!=x.shape or different.shape!=(n,):
        raise ValueError("incorrect initial array dimensions")
    seeds=np.random.default_rng(b).integers(0,2**64-1,n,dtype=np.uint64)
    words=(lat.m+63)//64
    columns=np.array([[(c>>(64*w))&((1<<64)-1) for w in range(words)]
                      for c in lat.columns["X"]],dtype=np.uint64)
    packed=[np.empty((n,len(times),(lat.N+7)//8),dtype=np.uint8) for _ in range(3)]
    alive=np.empty((n,len(times)),dtype=np.uint8)
    library()(plans[0].ptr,plans[1].ptr,n,lat.N,x,z,different,core,columns,
              words,seeds,times,len(times),*packed,alive)
    return dict(times=times,alive=alive,initial_x=np.packbits(x,axis=-1,bitorder="little"),
                initial_z=np.packbits(z,axis=-1,bitorder="little"),
                x_ref=packed[0],x_flip=packed[1],z_ref=packed[2])


def upper_confidence(k,n,alpha=.05):
    """One-sided Clopper-Pearson upper limit for a binomial proportion."""
    return 1. if k==n else beta.ppf(1-alpha,k+1,n-k)


def y_initial(lat,p,core,n,seed):
    rng=np.random.default_rng(seed)
    x=np.asarray(rng.random((n,lat.N))<p,np.uint8)
    z=np.asarray(rng.random((n,lat.N))<p,np.uint8)
    logr=np.zeros(n)
    for sp,bits in (("X",x),("Z",z)):
        for i,v in enumerate(bits):
            w=v.copy()
            w[core]^=1
            logr[i]+=log_probability(lat.L,sp,w,p)-log_probability(lat.L,sp,v,p)
    return x,z,np.asarray(np.log(rng.random(n))>=np.minimum(0.,logr),np.uint8)


def sample_y_survival(lat,p,radius,times,initial,seed,core=0):
    """Joint maximal coupling at initialization; independently couple species per common edge clock."""
    from .buffer_oracle import BufferOracle
    xp,zp=[BufferOracle(lat,sp,p,radius) for sp in ("X","Z")]
    x,z,diff=initial
    n=len(x)
    times=np.ascontiguousarray(times,dtype=float)
    if len(times)==0 or times[0]<0 or np.any(np.diff(times)<=0): raise ValueError("invalid times")
    words=(lat.m+63)//64
    cols=[np.array([[(c>>(64*w))&((1<<64)-1) for w in range(words)]
                   for c in lat.columns[k]],dtype=np.uint64) for k in ("X","Z")]
    seeds=np.random.default_rng(seed).integers(0,2**64-1,n,dtype=np.uint64)
    out=np.empty((n,len(times)),dtype=np.uint8)
    library("coupled_y")(xp.ptr,zp.ptr,n,lat.N,x,z,diff,core,*cols,words,seeds,times,len(times),out)
    return out
