import numpy as np
import pytest

from src.oracle import Lattice, table, ProbabilityOracle
from src.pfaffian import log_probability, signed_pfaffian
from src.dynamics import ball
from src.cmi import patch_log_ratio, binary_kl, exact_cmi


@pytest.mark.parametrize("L",[2,3])
def test_four_spin_structures(L):
    # Enumerate the entire binary cycle space on the primal edge graph.
    lat=Lattice(L)
    weights=np.random.default_rng(L).uniform(.1,1.2,lat.N)
    expected=np.zeros((2,2))
    for mask in range(1<<lat.N):
        s=lat.label("Z",mask)
        if s & ((1<<(lat.m-1))-1): continue
        hx=s>>(lat.m-1)
        hy=sum((mask>>lat.edge(x,0,1)) & 1 for x in range(L))%2
        edges=[e for e in range(lat.N) if mask>>e & 1]
        w=np.prod(weights[edges])
        for a,b in np.ndindex(2,2):
            expected[a,b]+=(-1)**((hx+hy+hx*hy+a*hx+b*hy)%2)*w
    for a,b in np.ndindex(2,2):
        s,v=signed_pfaffian(weights.reshape(L,L,2),a,b)
        np.testing.assert_allclose(s*np.exp(v),expected[a,b],atol=1e-11)


@pytest.mark.parametrize("species",["X","Z"])
def test_pfaffian_full_and_erased(species):
    lat=Lattice(2)
    rng=np.random.default_rng(665)
    for p in [np.full(lat.N,.02),rng.uniform(.01,.5,lat.N),np.where(np.arange(lat.N)%2,.5,.109)]:
        q=table(lat,species,p)
        for label,pr in enumerate(q):
            mask=lat.representative(species,label)
            bits=[mask>>e & 1 for e in range(lat.N)]
            np.testing.assert_allclose(log_probability(lat.L,species,bits,p),np.log(pr),atol=1e-11)


def test_conditional_entropy_identities():
    lat=Lattice(3)
    q=lambda region: table(lat,"X",.11,region)
    Q=set(ball(lat,0,1))
    regions=[None,Q,Q-{0},set(range(lat.N))-{0}]
    full,qr,qb,qec=map(q,regions)
    H=lambda v:-np.dot(v,np.log(v))
    shift=np.arange(len(full)) ^ lat.columns["X"][0]
    after=(full+full[shift])*qr/(qr+qr[shift])
    expect=exact_cmi(lat,"X",.11,0,1)
    np.testing.assert_allclose(H(qr)+H(qec)-H(qb)-H(full),expect,atol=5e-15)
    np.testing.assert_allclose(full@np.log(full/after),expect,atol=1e-14)


@pytest.mark.parametrize("species",["X","Z"])
def test_open_patch_matches_torus(species):
    lat=Lattice(8)
    e=lat.edge(4,4,0)
    b=np.random.default_rng(1).random((3,lat.N))<.109
    for r in [1,2]:
        q=patch_log_ratio(lat,species,.109,b,e,r)
        for v,got in zip(b,q):
            rates=np.full(lat.N,.5)
            rates[list(ball(lat,e,r))]=.109
            alt=v.copy()
            alt[e]^=1
            exact=log_probability(8,species,v,rates)-log_probability(8,species,alt,rates)
            np.testing.assert_allclose(got,exact,atol=1e-11)


def test_common_backend_interface():
    lat=Lattice(3)
    used=ball(lat,1,1)
    compare=[ProbabilityOracle(lat,.02,.109,backend=k) for k in ("transfer","pfaffian")]
    for sp in ("X","Z"):
        for region in (None,used):
            np.testing.assert_allclose(compare[0].logq(sp,479,region),
                                       compare[1].logq(sp,479,region),atol=2e-12)
