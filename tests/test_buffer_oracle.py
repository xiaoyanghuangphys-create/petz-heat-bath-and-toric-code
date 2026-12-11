import numpy as np
import pytest
from scipy.special import expit

from src.buffer_oracle import BufferOracle
from src.dynamics import ball
from src.oracle import Lattice, ProbabilityOracle, table
from src.pfaffian import log_probability


@pytest.mark.parametrize("species",["X","Z"])
def test_every_basis_label_and_edge(species):
    rng=np.random.default_rng(6251)
    lat=Lattice(3)
    labels=np.arange(1<<lat.m)
    for radius in (0,1,4):
        plan=BufferOracle(lat,species,.2,radius)
        for e in rng.permutation(lat.N):
            q=table(lat,species,.2,ball(lat,e,radius))
            got=plan.keep_labels(np.full(len(q),e),labels)
            np.testing.assert_allclose(got,q/(q+q[labels^lat.columns[species][e]]),atol=1e-13)


@pytest.mark.parametrize("L", [8,12,16])
@pytest.mark.parametrize("species",["X","Z"])
def test_split_table_marginal(L,species):
    lat=Lattice(L)
    rng=np.random.default_rng(12995)
    edges=np.array([0,1,lat.edge(L-1,L-1,0),lat.edge(3,L-1,1)])
    for p in (.02,.2):
        plan=BufferOracle(lat,species,p,4)
        reps=rng.random((len(edges),lat.N))<p
        prob=plan.keep(edges,reps)
        for i,e in enumerate(edges):
            rates=np.full(lat.N,.5);rates[list(ball(lat,e,4))]=p
            v=reps[i].copy()
            a=log_probability(L,species,v,rates)
            v[e]^=True
            b=log_probability(L,species,v,rates)
            np.testing.assert_allclose(prob[i],expit(a-b),atol=1e-12)
        if L==8:
            # Independent positive contraction on high-disorder representatives.
            raw=ProbabilityOracle(lat,p,p)
            for i,e in enumerate(edges):
                mask=int.from_bytes(rng.bytes(lat.N//8),"little")
                s=lat.label(species,mask)
                reg=ball(lat,e,4)
                got=plan.keep_labels(e,s)
                want=expit(raw.logq(species,s,reg)-raw.logq(species,s^lat.columns[species][e],reg))
                np.testing.assert_allclose(got,want,atol=1e-12)
            assert all(v['quotient_dim']==33 for v in plan.info)
        else:
            assert all(v['quotient_dim']==32 for v in plan.info)


def test_uniform_limit_and_erase_core():
    lat=Lattice(8)
    rng=np.random.default_rng(14)
    edges=rng.integers(lat.N,size=50)
    reps=rng.integers(2,size=(50,lat.N),dtype=np.uint8)
    for p,r in [(.02,0),(.5,3),(.5,4)]:
        np.testing.assert_allclose(BufferOracle(lat,"X",p,r).keep(edges,reps),.5,atol=1e-15)
