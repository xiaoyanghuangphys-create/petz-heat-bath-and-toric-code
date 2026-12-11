"""Global two-sided trace-distance estimates using an auxiliary history register."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .pfaffian import log_probability


@lru_cache(None)
def native():
    src=Path(__file__).parent
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"path_dist.so"
        subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++11","-shared","-fPIC",
                        str(src/"paired_pf.cpp"),str(src/"precise_pf.cpp"),str(src/"trace_walk.cpp"),"-o",str(lib)],check=True)
        obj=ct.CDLL(str(lib))
    f64=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    u8=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    obj.paired_pf.argtypes=[ct.c_int,f64,ct.c_int,ct.c_int,f64]
    obj.trace_walk.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double,ct.c_uint64,
                             ct.c_int,ct.c_double,u8,u8,f64]
    obj.precise_probability.argtypes=[ct.c_int,ct.c_int,ct.c_double,u8,f64]
    obj.diagonal_walk.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double,ct.c_uint64,u8,u8,f64]
    obj.diagonal_walk.restype=None
    obj.trace_walk.restype=None
    return obj


def log_pair(L,sp,b,p):
    """Log probabilities at representative b and its translate by physical edge zero."""
    odds=np.where(b,(1-p)/p,p/(1-p)).reshape(L,L,2)
    if sp=="X":
        odds=np.stack((np.roll(odds[:,:,1],-1,axis=1),np.roll(odds[:,:,0],-1,axis=0)),axis=-1)
        core=2*(L-1)*L+1
    else:
        core=0
    weights=np.ascontiguousarray(odds)
    out=np.zeros((2,2,2))
    logmass=b.sum()*np.log(p)+(len(b)-b.sum())*np.log1p(-p)
    for tx in (0,1):
        if native().paired_pf(L,weights,tx,core,out[tx]):
            break
    else:
        scale=out[:,:,1].max(axis=0)
        if np.all(np.isfinite(scale)):
            v=out[:,:,0]*np.exp(out[:,:,1]-scale)
            total=v.sum(axis=0)
            if np.all(total>1e-9*np.abs(v).sum(axis=0)):
                return logmass+scale+np.log(total/2)+[0,np.log(weights.flat[core])]
    alt=b.copy();alt[0]^=1
    try:
        return np.array([log_probability(L,sp,r,p) for r in (b,alt)])
    except ArithmeticError:
        output=np.zeros(2)
        for j,rep in enumerate((b,alt)):
            if native().precise_probability(L,int(sp=="Z"),p,rep,output[j:j+1]):
                raise ArithmeticError("unresolved homology projection in double-double precision")
        return output


def eigtrace(a):
    """Trace norm of [[a0,i*a2],[-i*a2,a1]]."""
    return np.maximum(np.abs(a[...,0]+a[...,1]),np.hypot(a[...,0]-a[...,1],2*a[...,2]))


def sign_observable(d):
    """Return the Hermitian sign of a difference in the same three coordinates."""
    trace=d[0]+d[1]
    split=np.hypot(d[0]-d[1],2*d[2])
    if abs(trace)>=split:
        return np.array([np.sign(trace),np.sign(trace),0])
    return np.array([(d[0]-d[1])/split,(d[1]-d[0])/split,2*d[2]/split])


def blocks(logq,stats,scale):
    # Each history has two basis endpoints related by Y_0. The target block
    # after rotation has diagonal (q0+q1)/2 and imaginary upper entry (q0-q1)/2.
    a,b=logq.T
    g,h,sign=stats.T
    avg=np.logaddexp(a,b)-np.log(2)
    diag=np.stack((np.exp(a+g-scale),np.exp(b+h-scale),np.zeros(len(a))),axis=1)
    rot=np.stack((np.exp(avg+g-scale),np.exp(avg+h-scale),
                  sign*np.exp(avg+(g+h)/2-scale)*np.tanh((a-b)/2)),axis=1)
    return diag,rot


def one_outer(L,p,t,k,oracles,rng,kind=None,lookup=log_pair):
    """Sample the uniform mixture of target, evolved stationary and evolved rotation extensions."""
    N=2*L*L
    kind=rng.integers(3) if kind is None else kind
    init=(rng.random((2,N))<p).astype(np.uint8)
    # Born endpoint of a pi/2 rotation is equiprobable on either Y-related label.
    if kind==2 and rng.random()<.5:
        init[:,0]^=1
    seed=lambda:int(rng.integers(2**63))
    at=init.copy()
    planted=np.zeros((1,4))
    # The native API takes separate contiguous X/Z replica arrays.
    def run(x,z,stat,forward,anchor):
        native().trace_walk(oracles[0].ptr,oracles[1].ptr,N,len(x),t,seed(),int(forward),anchor,x,z,stat)
    if kind:
        run(at[0:1],at[1:2],planted,True,1.)
    output_logs=sum(lookup(L,s,b,p) for s,b in zip(("X","Z"),at))
    x,z=[np.tile(b,(k,1)) for b in at]
    stats=np.zeros((k,4))
    anchor=.05+.9*np.exp(output_logs[0]-np.logaddexp(*output_logs))
    run(x,z,stats,False,anchor)
    if kind:
        x[0],z[0]=init
        stats[0]=planted[0]
    terminal=np.array([lookup(L,"X",a,p)+lookup(L,"Z",b,p) for a,b in zip(x,z)])
    # Reverse proposal is a mixture of two whole-history densities. The
    # posterior endpoint odds often become decisive after several events.
    ratio=stats[:,3]
    den=np.logaddexp(np.log(anchor),np.log1p(-anchor)+ratio)
    stats[:,0]-=den
    stats[:,1]+=ratio-den
    return score_histories(output_logs,terminal,stats[:,:3],k)


def score_histories(output_logs,terminal,stats,k):
    score=[]
    for inner in sorted({2,k}):
        q,steps=terminal[:inner],stats[:inner]
        scale=max(output_logs.max(),np.max(np.max(q,axis=1)+np.max(steps[:,:2],axis=1)))
        target=np.r_[np.exp(output_logs-scale),0.]
        diag,rot=blocks(q,steps,scale)
        arrays=np.stack((np.tile(target,(inner,1)),diag,rot))
        den=arrays[:,:,:2].sum()
        for i,j in ((2,0),(1,0),(2,1)):
            diff=arrays[i]-arrays[j]
            summed=diff.sum(axis=0)
            # Exact sum over the unknown planted index. Build leave-one-out
            # signs by explicit summation to avoid dominant-term cancellation.
            low=0.
            for h in range(inner):
                H=sign_observable(diff[:h].sum(axis=0)+diff[h+1:].sum(axis=0))
                low+=H @ diff[h] + H[2]*diff[h,2]
            score.extend((1.5*low/den,1.5*eigtrace(summed)/den))
    return score
