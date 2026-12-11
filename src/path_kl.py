"""Exact target conditional at every edge by a Pfaffian bond derivative."""
from functools import lru_cache
import numpy as np
from scipy.linalg import solve
from .pfaffian import log_probability, signed_pfaffian


@lru_cache(None)
def _layout(L):
    m=L*L
    base=np.arange(m).reshape(L,L)*4
    u=np.stack((base+1,base+2),axis=-1).ravel()
    v=np.stack((np.roll(base,-1,axis=1)+3,np.roll(base,-1,axis=0)),axis=-1).ravel()
    block=np.triu(np.ones((4,4)),1)
    bare=np.kron(np.eye(m),block-block.T)
    return u,v,bare


def exact_keeps(L,species,rep,p):
    """Mass ratio on the observed homology space; explicit scalar fallback near a singular spin structure."""
    n=2*L*L
    ids=np.arange(n).reshape(L,L,2)
    if species=="X":
        ids=np.stack((np.roll(ids[:,:,1],-1,axis=1),np.roll(ids[:,:,0],-1,axis=0)),axis=-1)
    weights=np.where(rep[ids],(1-p)/p,p/(1-p))
    u,v,bare=_layout(L)
    term=[]
    derivative=[]
    try:
        for tx in (0,1):
            sign,lp=signed_pfaffian(weights,tx,1)
            if sign==0: raise ArithmeticError
            term.append((sign,lp))
            eta=np.ones((L,L,2))
            eta[:,:,1]=-1
            eta[-1,:,1]=1
            if tx: eta[:,-1,0]=-1
            b=(eta*weights).ravel()
            K=bare.copy()
            K[u,v]=b
            K[v,u]=-b
            inv=solve(K,np.eye(4*L*L),assume_a="gen",check_finite=False)
            derivative.append(inv[v,u]*b)
        scale=max(lp for s,lp in term)
        coeff=np.array([s*np.exp(lp-scale) for s,lp in term])
        if coeff.sum()<=1.e-8*np.abs(coeff).sum(): raise ArithmeticError
        occupancy=(coeff@np.array(derivative))/coeff.sum()
        if np.any(occupancy< -1e-10) or np.any(occupancy>1+1e-10): raise ArithmeticError
        w=weights.ravel()
        ratio=w*(1-occupancy)+occupancy/w
        result=np.empty(n)
        result[ids.ravel()]=1/(1+ratio)
        if np.any(~np.isfinite(result)): raise ArithmeticError
        return result
    except (ArithmeticError,np.linalg.LinAlgError):
        # An individual zero signed Pfaffian can have a nonzero derivative.
        # The independent scalar recomputation retains that contribution.
        initial=log_probability(L,species,rep,p)
        prob=[]
        for e in range(n):
            alt=rep.copy()
            alt[e]^=True
            prob.append(1/(1+np.exp(log_probability(L,species,alt,p)-initial)))
        return np.array(prob)
