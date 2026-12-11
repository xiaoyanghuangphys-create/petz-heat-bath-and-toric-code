"""Binary measurements of complete stabilizer labels and honest TV lower witnesses."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
from scipy.stats import beta


@lru_cache(None)
def _decoder():
    with tempfile.TemporaryDirectory() as d:
        module=Path(d)/"decoder.so"
        subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++11","-shared","-fPIC",
                        str(Path(__file__).with_name("observed_decoder.cpp")),"-o",str(module)],check=True)
        lib=ct.CDLL(str(module))
        f=lib.decode_features
        u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
        f.argtypes=[ct.c_int]*3+[u8,u8,np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")]
        f.restype=None
        score=lib.compare_patches
        score.argtypes=[ct.c_void_p]*2+[ct.c_int]*2+[u8,np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")]
        score.restype=None
        return f,score


def features(lat, packed, species, oracle=None, score_oracles=None):
    """All features depend only on measured stabilizer labels.

    packed contains little-endian physical representatives; native patch probabilities
    also factor through the raw stabilizer label.
    """
    L=lat.L
    flat=np.unpackbits(np.ascontiguousarray(packed),axis=-1,bitorder="little",count=lat.N)
    state=flat.reshape(-1,L,L,2)
    h,v=state[:,:,:,0],state[:,:,:,1]
    if species=="X":
        bits=h^v^np.roll(h,-1,axis=1)^np.roll(v,-1,axis=2)
        parity=np.bitwise_xor.reduce(v[:,:,0],axis=1)
        ay,ax=-1,0
    elif species=="Z":
        bits=h^v^np.roll(h,1,axis=2)^np.roll(v,1,axis=1)
        parity=np.bitwise_xor.reduce(h[:,:,0],axis=1)
        ay,ax=0,1
    else:
        raise ValueError("expected X or Z")
    total=lambda v:v.sum(axis=(1,2),dtype=float)
    cols={"defects":total(bits),"logical":parity.astype(float)}
    nearest=np.zeros_like(bits)
    for r in range(1,4):
        shell=np.zeros_like(bits)
        for dy in range(-r,r+1):
            dist=r-abs(dy)
            for dx in {dist,-dist}:
                shell+=np.roll(bits,(dy,dx),axis=(1,2))
        nearest+=shell
        cols[f"pairs{r}"]=total(bits*shell)/2
        cols[f"isolated{r}"]=total(bits*(nearest==0))
        if r==1:
            cols["one_neighbor"]=total(bits*(shell==1))
            cols["three_neighbors"]=total(bits*(shell>=3))
    # Integer Fourier characters at separations longer than one. Translation
    # averaging reduces noise for stationary inputs.
    for r in [1,2,3]:
        corner=bits^np.roll(bits,r,axis=1)^np.roll(bits,r,axis=2)
        cols[f"three_parity{r}"]=total(corner)
    c0=bits[:,0,0]
    c1=bits[:,ay,ax]
    cols["adj_sum"]=(c0+c1).astype(float)
    cols["adj_both"]=(c0*c1).astype(float)
    # Only check signs and the observed parity enter the pairing rule. It
    # evaluates a measurement function with no modification to simulated states.
    decoded=np.empty((len(flat),4))
    _decoder()[0](L,len(flat),0 if species=="X" else 1,
               np.ascontiguousarray(bits), np.ascontiguousarray(parity), decoded)
    for j,name in enumerate(("pair_cost","longest_pair","long_pairs","decoded_logical")):
        cols[name]=decoded[:,j]
    if oracle is not None:
        ids=np.zeros(len(flat),dtype=np.int32)
        keep=oracle.keep(ids,flat)
        cols["patch_logodds"]=np.log(keep)-np.log1p(-keep)
    if score_oracles is not None:
        score=np.empty((len(flat),2))
        _decoder()[1](*(o.ptr for o in score_oracles),lat.N,len(flat),flat,score)
        cols["conditional_score"],cols["conditional_abs"]=score.T
    return cols


def feature_matrix(x,z,names=None):
    cols={"X_"+k:v for k,v in x.items()}
    cols.update({"Z_"+k:v for k,v in z.items()})
    for k in x.keys() & z.keys():
        if k not in ("logical","adj_sum","adj_both","patch_logodds"):
            cols["both_"+k]=x[k]+z[k]
    if names is None:
        names=sorted(cols)
    return np.column_stack([cols[k] for k in names]),names


def _best_threshold(score,weights):
    """Select a superlevel/sublevel event; permit ties but never split them."""
    order=np.argsort(score,kind="stable")
    s=score[order]
    cuts=np.flatnonzero(np.diff(s)>1e-7)
    if not len(cuts):
        return 0.,True,float(s[0])
    delta=np.cumsum(weights[order])[cuts]
    j=int(np.argmax(np.abs(delta)))
    return abs(delta[j]),bool(delta[j]>0),(s[cuts[j]]+s[cuts[j]+1])/2


def train(samples, weights, names):
    """Choose the largest training gap among thresholds and a shrinkage linear score."""
    arrays=[v for v,w in zip(samples,weights) if w]
    stack=np.vstack(arrays)
    w=np.concatenate([np.full(len(v),a/len(v)) for v,a in zip(samples,weights) if a])
    def candidates():
        for k,name in enumerate(names):
            c=np.zeros(len(names));c[k]=1
            yield name,c
        sd=stack.std(axis=0)
        sd[sd<1e-8]=1.
        scaled=(stack-np.mean(stack,axis=0))/sd
        # Full covariance is regularized because some features are linearly dependent.
        cov=(scaled.T@scaled)/len(scaled)+np.eye(scaled.shape[1])*.4
        vec=np.linalg.solve(cov,scaled.T@w)/sd
        yield "linear",vec
    best=None
    for name,vec in candidates():
        gap,le,theta=_best_threshold(stack@vec,w)
        if best is None or gap>best[0]:
            best=(gap,name,vec.copy(),le,theta)
    return best


def events(fit,x):
    _,_,v,le,theta=fit
    t=x@v
    return (t<=theta if le else t>theta).astype(np.int8)


def lower_paired(results,coeff,alpha):
    """One-sided finite-sample Bonferroni-Clopper-Pearson bound for a paired contrast.

    Each component is a {-1,0,+1} difference. Dependent components and shared
    reference samples are allowed; outer rows must be independent.
    """
    total=0.
    for diff,w in zip(results,coeff):
        n=len(diff)
        plus=np.count_nonzero(diff>0); minus=np.count_nonzero(diff<0)
        tail=alpha/(2*len(coeff))
        lo=0. if not plus else beta.ppf(tail,plus,n-plus+1)
        hi=1. if minus==n else beta.ppf(1-tail,minus+1,n-minus)
        total+=w*(lo-hi)
    return max(0.,total)


def contrast(metric,q):
    return {"drift":(-1.,1.,0.),"recovery":(-1.,1-q,q),"disturbance":(0.,-q,q)}[metric]


def estimate(fit, matrices, metric, q, alpha=.05):
    target,st,forced=[events(fit,v) for v in matrices]
    if metric=="recovery":
        diffs,weights=[st-target,forced-target],[1-q,q]
    elif metric=="disturbance":
        diffs,weights=[forced-st],[q]
    else:
        diffs,weights=[st-target],[1.]
    d=sum(w*v for w,v in zip(weights,diffs))
    se=d.std(ddof=1)/np.sqrt(len(d))
    return dict(gap=d.mean(),se=se,abs_gap=abs(d.mean()),
                lower95=lower_paired(diffs,weights,alpha),
                # No sign folding in finite sample confidence calculations.
                lower_simultaneous=lower_paired(diffs,weights,alpha/(3*24*7)),
                test_positive=int(np.sum(d>0)),test_negative=int(np.sum(d<0)))
