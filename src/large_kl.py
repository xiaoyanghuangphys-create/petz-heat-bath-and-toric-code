"""All-edge toric target orbit probabilities via low-rank changes of the homogeneous dimer matrix."""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import solve
from .pfaffian import signed_pfaffian


@lru_cache(None)
def _pfaffian():
    src = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp)/"small.so"
        subprocess.run([os.getenv("CXX","c++"), "-O3", "-std=c++11", "-fPIC", "-shared",
                        str(src), "-o", str(library)], check=True)
        fn = ctypes.CDLL(str(library)).small_pfaffian
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, array, array]
    fn.restype = ctypes.c_int
    return fn


class TorusGreen:
    def __init__(self, L, w, tx):
        self.L, self.w, self.tx = L, w, tx
        grid = 4*np.arange(L*L).reshape(L,L)
        self.u = np.stack((grid+1, grid+2), axis=-1).ravel()
        self.v = np.stack((np.roll(grid,-1,axis=1)+3,np.roll(grid,-1,axis=0)),axis=-1).ravel()
        eta = np.ones((L,L,2))
        eta[:,:,1] = -1
        eta[-1,:,1] = 1
        if tx:
            eta[:,-1,0] = -1
        self.eta = eta.ravel()
        starts = [self.u]
        ends = [self.v]
        vals = [self.eta*w]
        for a in range(4):
            for b in range(a+1,4):
                starts.append(grid.ravel()+a)
                ends.append(grid.ravel()+b)
                vals.append(np.ones(L*L))
        u,v,val = map(np.concatenate,(starts,ends,vals))
        m = 4*L*L
        bare = coo_matrix((np.r_[val,-val],(np.r_[u,v],np.r_[v,u])),shape=(m,m)).tocsc()
        sources = np.zeros((m,4))
        sources[:4] = np.eye(4)
        self.columns = splu(bare).solve(sources).reshape(L,L,4,4)
        self.sign0,self.log0 = signed_pfaffian(np.full((L,L,2),w),tx,1)
        self.bare_bond = self.inverse_entry(self.v,self.u)

    def inverse_entry(self,a,b):
        dy,dx = a//(4*self.L)-b//(4*self.L),a//4%self.L-b//4%self.L
        sign = np.where((dy<0) ^ ((dx<0) & bool(self.tx)), -1., 1.)
        return sign*self.columns[dy,dx,a%4,b%4]

    def edge_derivatives(self, flips, derivatives=True):
        """Pfaffian sign and scale, and d log|Pf| / d K_uv for every bond."""
        e = np.flatnonzero(flips)
        if not len(e):
            return self.sign0,self.log0,self.bare_bond
        selection = np.stack((self.u[e],self.v[e]),axis=1).ravel()
        delta = self.eta[e]*(1/self.w-self.w)
        indices = 2*np.arange(len(e))
        middle = self.inverse_entry(selection[:,None],selection[None,:])
        middle = (middle-middle.T)/2
        middle[indices,indices+1] -= 1/delta
        middle[indices+1,indices] += 1/delta
        out = np.zeros(1)
        sign = _pfaffian()(len(middle),middle.copy(),out)
        if not sign:
            raise ArithmeticError("zero low-rank Pfaffian; direct evaluation required")
        sign *= self.sign0*np.prod(np.sign(-delta))
        lp = self.log0 + out[0] + np.log(np.abs(delta)).sum()
        if not derivatives:
            return sign,lp,None
        # Full translated columns are inexpensive; no full n-by-n inverse is formed.
        left = self.inverse_entry(self.v[:,None],selection[None,:])
        right = self.inverse_entry(selection[:,None],self.u[None,:])
        # A small inverse times the long, thin right matrix avoids a solve per edge.
        inv = solve(middle,np.eye(len(middle)),assume_a="gen",check_finite=False)
        correction = np.einsum("ij,ji->i",left@inv,right)
        return sign,lp,self.bare_bond-correction


class AllEdgeTarget:
    def __init__(self,L,p):
        self.L,self.p = L,p
        if not 0<p<.5:
            raise ValueError("expected 0 < p < 0.5")
        w = p/(1-p)
        self.greens = [TorusGreen(L,w,tx) for tx in (0,1)]
        ids = np.arange(2*L*L).reshape(L,L,2)
        self.mapping = {"X":np.stack((np.roll(ids[:,:,1],-1,axis=1),np.roll(ids[:,:,0],-1,axis=0)),axis=-1).ravel(),
                        "Z":ids.ravel()}

    def logq(self,rep,species):
        """Absolute homology-resolved probability for a physical representative."""
        flips = np.asarray(rep, dtype=bool)[self.mapping[species]]
        terms = [g.edge_derivatives(flips,False)[:2] for g in self.greens]
        maxlog = max(lp for _,lp in terms)
        weights = np.array([s*np.exp(lp-maxlog) for s,lp in terms])
        if weights.sum() <= 1e-9*np.abs(weights).sum():
            raise ArithmeticError("ill-conditioned winding projection")
        count = flips.sum()
        logmass = count*np.log(self.p)+(len(flips)-count)*np.log1p(-self.p)
        return logmass + maxlog + np.log(weights.sum()/2)

    def keep(self,rep,species):
        ids = self.mapping[species]
        flips = np.asarray(rep,dtype=bool)[ids]
        w = self.greens[0].w
        odds = np.where(flips,1/w,w)
        terms = [g.edge_derivatives(flips) for g in self.greens]
        maxlog = max(x[1] for x in terms)
        coef = np.array([s*np.exp(lp-maxlog) for s,lp,_ in terms])
        if coef.sum()<1e-9*np.abs(coef).sum():
            raise ArithmeticError("ill-conditioned winding projection")
        occupancy = sum(a*g.eta*odds*entry for a,g,(_,_,entry) in zip(coef,self.greens,terms))/coef.sum()
        if np.min(occupancy)<-2e-10 or np.max(occupancy)>1+2e-10:
            raise ArithmeticError("inaccurate bond derivative")
        ratio = odds*(1-occupancy)+occupancy/odds
        ans = np.empty_like(odds)
        ans[ids] = 1/(1+ratio)
        return ans


@lru_cache(None)
def _panel_function():
    src = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp)/"panel.so"
        subprocess.run([os.getenv("CXX","c++"), "-O3", "-std=c++11", "-fPIC", "-shared",
                        str(src), "-o", str(library)], check=True)
        native = ctypes.CDLL(str(library))
        fn = native.panel_field
        fn.keep_address = ctypes.cast(native.field_keep,ctypes.c_void_p)
    array = lambda dtype:np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,array(np.float64),
                   array(np.float64),array(np.int32),array(np.uint8),array(np.int32),array(np.float64)]
    fn.restype=ctypes.c_int
    return fn


@lru_cache(None)
def patch_panel(radius,p,orientation,species):
    """Clean inverse on the patch endpoints; exterior errors are erased."""
    from .dynamics import ball
    from .oracle import Lattice
    L=2*radius+6
    lat=Lattice(L)
    cy=cx=L//2
    core=lat.edge(cx,cy,orientation)
    physical=np.array(sorted(ball(lat,core,radius)))
    # Only the injected physical bond ID changes under primal/dual exchange.
    ids=np.arange(2*L*L).reshape(L,L,2)
    if species=="X":
        ids=np.stack((np.roll(ids[:,:,1],-1,axis=1),np.roll(ids[:,:,0],-1,axis=0)),axis=-1)
    selected=np.argsort(ids.ravel())[physical]
    grid=4*np.arange(L*L).reshape(L,L)
    u=np.stack((grid+1,grid+2),axis=-1).ravel()
    v=np.stack((np.roll(grid,-1,axis=1)+3,np.roll(grid,-1,axis=0)),axis=-1).ravel()
    eta=np.ones((L,L,2))
    eta[:,:,1]=-1
    eta[-1,:,1]=1
    eta=eta.ravel()
    w=p/(1-p)
    val=eta.copy()
    val[selected]*=w
    starts=[u]; ends=[v]; vals=[val]
    for i in range(4):
        for j in range(i+1,4):
            starts.append(grid.ravel()+i);ends.append(grid.ravel()+j);vals.append(np.ones(L*L))
    a,b,c=map(np.concatenate,(starts,ends,vals))
    K=coo_matrix((np.r_[c,-c],(np.r_[a,b],np.r_[b,a])),shape=(4*L*L,4*L*L)).tocsc()
    pick=np.stack((u[selected],v[selected]),axis=1).ravel()
    solver=splu(K)
    inverse=np.empty((len(pick),len(pick)))
    for start in range(0,len(pick),32):
        cols=pick[start:start+32]
        rhs=np.zeros((4*L*L,len(cols)));rhs[cols,np.arange(len(cols))]=1
        inverse[:,start:start+len(cols)]=solver.solve(rhs)[pick]
    green=np.ascontiguousarray((inverse-inverse.T)/2)
    dy=physical//(2*L)-cy
    dx=(physical//2)%L-cx
    d=physical%2
    core_idx=int(np.flatnonzero(physical==core)[0])
    return green,np.ascontiguousarray(1/(eta[selected]*(1/w-w))),dy,dx,d,core_idx


class _PanelAxis(ctypes.Structure):
    _fields_ = [("patch",ctypes.c_int),("core",ctypes.c_int),("green",ctypes.c_void_p),
                ("inverse_delta",ctypes.c_void_p),("indices",ctypes.c_void_p)]


class _FieldPlan(ctypes.Structure):
    _fields_ = [("w",ctypes.c_double),("axes",_PanelAxis*2)]


class StaticPatch:
    """Compute all local probabilities on one target configuration."""
    def __init__(self,L,r,p,species):
        if L<2*r+3:
            raise ValueError("nonwrapping patches require a wider lattice")
        self.L,self.r,self.w=L,r,p/(1-p)
        self.plans=[]
        cells=np.arange(L*L)
        for o in (0,1):
            green,delta,dy,dx,d,core=patch_panel(r,p,o,species)
            physical=2*(((cells//L)[:,None]+dy)%L*L+((cells%L)[:,None]+dx)%L)+d
            self.plans.append((green,delta,np.ascontiguousarray(physical,dtype=np.int32),core))

        self.plan=_FieldPlan()
        self.plan.w=self.w
        for o,(green,delta,idx,core) in enumerate(self.plans):
            self.plan.axes[o]=_PanelAxis(len(delta),core,green.ctypes.data,delta.ctypes.data,idx.ctypes.data)
        self.ptr=ctypes.cast(ctypes.pointer(self.plan),ctypes.c_void_p)
        self.keep_address=_panel_function().keep_address

    def all_keeps(self,rep):
        out=np.empty(2*self.L*self.L)
        rep=np.ascontiguousarray(rep,dtype=np.uint8)
        q=np.arange(self.L*self.L,dtype=np.int32)
        for o,(green,d,idx,core) in enumerate(self.plans):
            tmp=np.empty(len(q))
            fail=_panel_function()(len(q),len(d),core,self.w,green,d,idx,rep,q,tmp)
            if fail:
                raise ArithmeticError("nonpositive projected patch mass")
            out[o::2]=tmp
        return out
