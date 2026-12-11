"""Forward/reverse path upper bounds for the global stationary-input drift."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'ll_stationary.so'
        subprocess.run([os.getenv('CXX','c++'),'-O3','-std=c++11','-fPIC','-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(lib)],check=True)
        obj=ct.CDLL(str(lib))
    u8=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    f64=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    obj.ll_stationary_walk.argtypes=[ct.c_void_p]*3+[ct.c_int,f64,ct.c_int,ct.c_uint64,u8,u8,f64]
    obj.ll_stationary_walk.restype=ct.c_int
    obj.ll_stationary_proposal.argtypes=[ct.c_void_p]*5+[ct.c_int,f64,ct.c_int,ct.c_uint64,u8,u8,f64]
    obj.ll_stationary_proposal.restype=ct.c_int
    obj.ll_stationary_prefix.argtypes=obj.ll_stationary_walk.argtypes+[u8,ct.c_int,f64]
    obj.ll_stationary_prefix.restype=ct.c_int
    obj.ll_stationary_logprefix.argtypes=obj.ll_stationary_prefix.argtypes+[ct.c_int]
    obj.ll_stationary_logprefix.restype=ct.c_int
    return obj


def walk(keep, plans, L, times, seed, initial):
    times=np.ascontiguousarray(times,dtype=np.float64)
    if np.any(times<0) or np.any(np.diff(times)<0):
        raise ValueError('times must be ordered and nonnegative')
    states=np.empty((len(times),2,2*L*L),dtype=np.uint8)
    logratio=np.empty(len(times))
    rc=native().ll_stationary_walk(keep,*plans,L,times,len(times),seed,
                                   np.ascontiguousarray(initial,dtype=np.uint8),states,logratio)
    if rc: raise ArithmeticError('buffered conditional outside (0,1)')
    return states,logratio


def reversal_upper(log_q_start,log_q_end,log_forward_reverse):
    return np.tanh(abs(log_q_start-log_q_end+log_forward_reverse)/2)


@lru_cache(None)
def affected_edges(L,radius,core):
    from .dynamics import ball
    from .oracle import Lattice
    mask=np.zeros(2*L*L,dtype=np.uint8)
    mask[list(ball(Lattice(L),core,radius))]=1
    return mask


def walk_with_prefix(keep,plans,L,times,seed,initial,radius,core=0):
    """Same stationary path with extra [0,1] first-core history loss at every time.

    For independent target starts, exp(-t)+mean(loss[:,t])/2 bounds the full
    Y-rotation disturbance distance; only the mean requires a sampling interval.
    """
    times=np.ascontiguousarray(times,dtype=np.float64)
    if np.any(times<0) or np.any(np.diff(times)<0):
        raise ValueError('times must be ordered and nonnegative')
    if not 0<=core<2*L*L:
        raise ValueError('core is outside lattice')
    states=np.empty((len(times),2,2*L*L),dtype=np.uint8)
    ratios=np.empty(len(times))
    loss=np.empty(len(times))
    initial=np.ascontiguousarray(initial,dtype=np.uint8)
    rc=native().ll_stationary_prefix(keep,*plans,L,times,len(times),seed,initial,
                                     states,ratios,affected_edges(L,radius,core),core,loss)
    if rc:raise ArithmeticError('buffered conditional outside (0,1)')
    return states,ratios,loss


def proposal_walk(keep, proposal, physical, L, times, seed, initial):
    """Return reverse-proposal states and the log density ratio before endpoint weights."""
    times=np.ascontiguousarray(times,dtype=np.float64)
    if np.any(times<0) or np.any(np.diff(times)<0):
        raise ValueError('times must be ordered and nonnegative')
    states=np.empty((len(times),2,2*L*L),dtype=np.uint8)
    ratio=np.empty(len(times))
    rc=native().ll_stationary_proposal(keep,*proposal,*physical,L,times,len(times),seed,
                                       np.ascontiguousarray(initial,dtype=np.uint8),states,ratio)
    if rc:raise ArithmeticError('invalid proposal conditional')
    return states,ratio


def walk_with_log_prefix(keep,plans,L,times,seed,initial,radius,core=0,reverse=False):
    """Unmodified marked path, log transition reversal and signed first-hit log weight.

    A missing core clock gives log weight -inf. On a reverse history the suffix
    after the last core clock is the translated prefix of its forward ordering.
    """
    times=np.ascontiguousarray(times,dtype=np.float64)
    if np.any(times<0) or np.any(np.diff(times)<0) or not 0<=core<2*L*L:
        raise ValueError('invalid ordered times or core')
    states=np.empty((len(times),2,2*L*L),dtype=np.uint8)
    ratios=np.empty(len(times))
    prefix=np.empty(len(times))
    rc=native().ll_stationary_logprefix(keep,*plans,L,times,len(times),seed,
        np.ascontiguousarray(initial,dtype=np.uint8),states,ratios,
        affected_edges(L,radius,core),core,prefix,int(reverse))
    if rc: raise ArithmeticError('buffered conditional outside (0,1)')
    return states,ratios,prefix
