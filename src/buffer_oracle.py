"""Exact homogeneous buffered Petz probabilities from the actual patch marginal.

Compress labels by exterior shifts, then split the retained independent errors
in two. Only the intersection of the two label images needs to be summed at
query time. The interface works for wrapping patches without choosing a seam.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
from .dynamics import ball
from .sampling_large import quotient


_U64 = ct.POINTER(ct.c_uint64)
_I32 = ct.POINTER(ct.c_int32)
_F64 = ct.POINTER(ct.c_double)


class _Axis(ct.Structure):
    _fields_ = [("columns", ct.c_int), ("shared", ct.c_int), ("private_a", ct.c_int),
                ("flip", ct.c_uint64), ("indices", _I32), ("shifts", _U64),
                ("a", _F64), ("b", _F64)]


class _Plan(ct.Structure):
    _fields_ = [("axis", _Axis*2)]


@lru_cache(None)
def _library():
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d, "buffer.so")
        subprocess.run([os.environ.get("CXX","c++"), "-O3","-std=c++11","-fPIC","-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o",str(lib)],check=True)
        obj = ct.CDLL(str(lib))
    obj.convolve_bernoulli.argtypes = [_F64,ct.c_uint64,_U64,ct.c_int,ct.c_double]
    obj.convolve_bernoulli.restype = None
    obj.buffered_lookup.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,_I32,
                                    ct.POINTER(ct.c_uint8),_F64]
    obj.buffered_lookup.restype = None
    return obj


class _Elimination:
    """Eliminate GF(2) vectors while retaining coordinates in the original basis."""
    def __init__(self, vectors=()):
        self.pivots = {}
        self.basis = []
        for v in vectors:
            self.add(v)

    def reduce(self, v):
        coords=0
        while v:
            lead=v.bit_length()-1
            if lead not in self.pivots:
                break
            w, c=self.pivots[lead]
            v ^= w
            coords ^= c
        return v,coords

    def add(self,v):
        w, c=self.reduce(v)
        if w:
            self.pivots[w.bit_length()-1]=w,c ^ (1<<len(self.basis))
            self.basis.append(v)
        return w,c


def _split(cols,L):
    # Sweep straight torus cuts with several slopes and offsets from the core.
    # Evaluate ranks incrementally on each ordered prefix and suffix.
    best=None
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1),(2,1),(1,2),(2,-1),(1,-2)):
        for offset in range(L):
            def order(e):
                y,x=divmod(e//2,L)
                return ((dx*x+dy*y+offset)%L, e)
            ordered=sorted(cols,key=order)
            def prefix_rank(edges):
                el=_Elimination()
                ranks=[0]
                for e in edges:
                    el.add(cols[e])
                    ranks.append(len(el.basis))
                return ranks
            left=prefix_rank(ordered)
            right=prefix_rank(ordered[::-1])[::-1]
            for k in range(1,len(ordered)):
                a,b=left[k],right[k]
                # Within the memory allowance minimize interface width,
                # as every query sums over its binary assignments.
                score=(max(0,max(a,b)-21),a+b,max(a,b))
                if best is None or score<best[0]:
                    best=(score,ordered[:k],ordered[k:])
    return best[1:]


def _compatible_basis(A,B):
    a,b=_Elimination(A).basis,_Elimination(B).basis
    el=_Elimination(b)
    intersection=[]
    for v in a:
        rem,coord=el.add(v)
        if rem==0:
            # el.basis starts with b, followed by independent vectors in a.
            common=0
            for j,vector in enumerate(b):
                if coord & (1<<j): common ^= vector
            intersection.append(common)
    el=_Elimination(intersection)
    k=len(el.basis)
    for v in a: el.add(v)
    na=len(el.basis)-k
    for v in b: el.add(v)
    return el,k,na


def _table(bits,shifts,p):
    if bits>23:
        raise ValueError("split table would exceed 2^23 entries")
    shifts=np.asarray(shifts,dtype=np.uint64)
    q=np.zeros(1<<bits)
    _library().convolve_bernoulli(q.ctypes.data_as(_F64),q.size,shifts.ctypes.data_as(_U64),
                                 len(shifts),p)
    if np.min(q)<=0 or abs(q.sum()-1)>1e-12:
        raise ArithmeticError("invalid buffered probability table")
    return q


class BufferOracle:
    """keep(edges,reps) with binary physical representatives of shape (..., 2*L²).

    The native BufferPlan pointer stays valid for the lifetime of this object.
    Species chooses X or Z error labels. Raw-label queries are also supported.
    """
    def __init__(self,lat,species,p,radius):
        if not (0<p<=.5) or species not in ("X","Z"):
            raise ValueError("expected positive rates at most 1/2 and species X or Z")
        if int(radius)!=radius or not 0<=radius<=4:
            raise ValueError("this backend supports radii 0 through 4")
        self.lat,self.species,self.p,self.radius=lat,species,p,radius
        self._arrays=[]
        self.info=[]
        self.plan=_Plan()
        for d in (0,1):
            self.plan.axis[d]=self._axis(d)
        self.ptr=ct.cast(ct.pointer(self.plan),ct.c_void_p)

    def _axis(self,d):
        lat,sp=self.lat,self.species
        region=ball(lat,d,self.radius)
        forms=quotient(lat,sp,set(region))
        def project(c): return sum((bin(c&f).count("1")%2)<<i for i,f in enumerate(forms))
        cols={e:project(lat.columns[sp][e]) for e in region}
        cols={e:c for e,c in cols.items() if c}
        if len(forms)<=18:
            # Table both sides of every orbit once. Zero shift has keep=1/2.
            q=_table(len(forms),list(cols.values()),self.p)
            ids=np.arange(len(q))
            a=q/(q+q[ids^cols.get(d,0)])
            b=np.empty(0)
            common=-1
            private_a=0
        else:
            left,right=_split(cols,lat.L)
            ca=[cols[e] for e in left]
            cb=[cols[e] for e in right]
            el,common,private_a=_compatible_basis(ca,cb)
            if len(el.basis)!=len(forms):
                raise ArithmeticError("incomplete patch basis")
            cols={e:el.reduce(c)[1] for e,c in cols.items()}
            a=_table(common+private_a,[cols[e] for e in left],self.p)
            mask=(1<<common)-1
            def compress_b(c): return (c&mask)|((c>>(common+private_a))<<common)
            b=_table(len(forms)-private_a,[compress_b(cols[e]) for e in right],self.p)
        indices=np.empty((lat.m,len(cols)),dtype=np.int32)
        for cell in range(lat.m):
            y,x=divmod(cell,lat.L)
            indices[cell]=[lat.edge(x+(e//2)%lat.L,y+(e//2)//lat.L,e%2) for e in cols]
        shifts=np.array(list(cols.values()),dtype=np.uint64)
        self._arrays.extend([indices,shifts,a,b])
        self.info.append(dict(quotient_dim=len(forms),intersection_dim=common,
                              table_bytes=a.nbytes+b.nbytes))
        return _Axis(len(cols),common,private_a,cols.get(d,0),indices.ctypes.data_as(_I32),
                     shifts.ctypes.data_as(_U64),a.ctypes.data_as(_F64),b.ctypes.data_as(_F64))

    def keep(self,edges,reps):
        edges=np.asarray(edges)
        reps=np.asarray(reps)
        if reps.shape!=edges.shape+(self.lat.N,):
            raise ValueError("one representative of length N required per edge")
        if edges.dtype.kind not in "iu" or np.any(edges<0) or np.any(edges>=self.lat.N):
            raise ValueError("edge out of range")
        if not np.all((reps==0)|(reps==1)):
            raise ValueError("representatives must be binary")
        e=np.ascontiguousarray(edges,dtype=np.int32)
        rep=np.ascontiguousarray(reps,dtype=np.uint8)
        out=np.empty(edges.shape)
        _library().buffered_lookup(self.ptr,e.size,self.lat.N,e.ctypes.data_as(_I32),
            rep.ctypes.data_as(ct.POINTER(ct.c_uint8)),out.ctypes.data_as(_F64))
        return out

    def keep_labels(self,edges,labels):
        labels=np.asarray(labels)
        masks=[self.lat.representative(self.species,int(v)) for v in labels.flat]
        reps=np.array([[(m>>e)&1 for e in range(self.lat.N)] for m in masks],np.uint8)
        return self.keep(edges,reps.reshape(labels.shape+(self.lat.N,)))
