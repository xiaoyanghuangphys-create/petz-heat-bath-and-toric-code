"""Single-core conditional mutual information, in nats."""
import numpy as np
from scipy.special import expit

from .oracle import table
from .dynamics import ball


def binary_kl(log_odds, buffered):
    """KL from log odds. Use f(t)=(1+t)log(1+t)-t for a quadratic small-difference limit."""
    out = 0.
    for sign in (1., -1.):
        p, q = expit(sign*log_odds), expit(sign*buffered)
        d = (p-q)/q
        small = abs(d)<1e-3
        ds = np.where(small,d,0.)
        series = ds**2*(.5 + ds*(-1/6 + ds*(1/12-ds/20)))
        regular = p*(np.log(p)-np.log(q))-(p-q)
        out += np.where(small,q*series,regular)
    return out


def exact_cmi(lat, sp, p, e, radius):
    q = table(lat,sp,p)
    region = ball(lat,e,radius)
    qr = table(lat,sp,p,region)
    shift = np.arange(len(q)) ^ lat.columns[sp][e]
    return q @ binary_kl(np.log(q/q[shift]),np.log(qr/qr[shift]))


def patch_log_ratio(lat, species, p, reps, e, radius):
    """Positive open-strip sum on the spin graph for a contractible edge patch.

    Every retained physical bond enters with its original sign. All exterior
    bonds have zero coupling. The closure twist is invisible on this patch.
    Return log q_Q(s)/q_Q(s+v_e) for each supplied physical representative.
    """
    region = ball(lat,e,radius)
    bonds = {}
    for edge in region:
        y,x=divmod(edge//2,lat.L)
        d=edge%2
        if species=="Z":
            # Spin graph dual plaquettes; H is vertical, V is horizontal.
            x -= d
            y -= 1-d
            d=1-d
        bonds[(y,x,d)] = edge
    xs = [x+i*(d==0) for y,x,d in bonds for i in (0,1)]
    ys = [y+i*(d==1) for y,x,d in bonds for i in (0,1)]
    x0,x1=min(xs),max(xs)
    y0,y1=min(ys),max(ys)
    if x1-x0+1>=lat.L or y1-y0+1>=lat.L:
        raise ValueError("strip must fit strictly inside a torus cut; use the full marginal oracle")
    both = np.concatenate([reps,reps],axis=0)
    both[len(reps):,e] ^= True
    width=x1-x0+1
    states=np.arange(1<<width)
    vec=np.ones((len(both),len(states)))
    for y in range(y0,y1+1):
        for x in range(x0,x1):
            edge=bonds.get((y,x,0))
            if edge is None: continue
            wall=((states>>(x-x0)) ^ (states>>(x+1-x0))) & 1
            vec *= np.where(both[:,edge,None] ^ wall,p,1-p)
        if y==y1: break
        for x in range(x0,x1+1):
            edge=bonds.get((y,x,1))
            stay=.5 if edge is None else np.where(both[:,edge,None,None],p,1-p)
            v=vec.reshape(len(both),-1,2,1<<(x-x0))
            left=v[:,:,0].copy()
            right=v[:,:,1].copy()
            v[:,:,0]=stay*left+(1-stay)*right
            v[:,:,1]=stay*right+(1-stay)*left
    sums=vec.sum(axis=1)
    if not np.all(sums>0):
        raise ArithmeticError("patch transfer underflow")
    a,b=np.split(sums,2)
    return np.log(a/b)
