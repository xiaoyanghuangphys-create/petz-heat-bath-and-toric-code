import numpy as np
import pytest
from scipy.special import logit
from src.path_kl import exact_keeps
from src.cmi import binary_kl
from src.oracle import Lattice, table
from src.buffer_oracle import BufferOracle
from src.dynamics import SectorModel


@pytest.mark.parametrize("L,sp,p",[(2,"X",.2),(3,"Z",.02),(4,"X",.2),(4,"Z",.2)])
def test_bond_derivative_probabilities(L,sp,p):
    lat=Lattice(L)
    rng=np.random.default_rng(700)
    q=table(lat,sp,p)
    for density in (p,.5):
        for _ in range(4):
            b=rng.random(lat.N)<density
            mask=sum(1<<int(e) for e in np.flatnonzero(b))
            s=lat.label(sp,mask)
            ref=q[s]/(q[s]+q[s^np.array(lat.columns[sp])])
            np.testing.assert_allclose(exact_keeps(L,sp,b,p),ref,atol=1e-11)


def test_stationary_derivative_and_bounds():
    lat=Lattice(2); p=.20; model=SectorModel(lat,p,p,1)
    means=[];ratios=[]
    for sp in ("X","Z"):
        q=table(lat,sp,p)
        ids=np.arange(len(q))
        half=[]; ratio=[]
        plan=BufferOracle(lat,sp,p,1)
        for e,v in enumerate(lat.columns[sp]):
            keep=q/(q+q[ids^v])
            local=plan.keep_labels(np.full(len(q),e),ids)
            half.append(q@binary_kl(logit(keep),logit(local)))
            ratio.append(local/keep)
        means.append(half)
        ratios.append(ratio)
    speed=.5*(model.q*np.abs((np.einsum('ez,ex->zx',ratios[1],ratios[0])-lat.N).ravel())).sum()
    direct=.5*lat.N*np.abs(model.jump(0)(model.q)-model.q).sum()
    np.testing.assert_allclose(speed,direct,atol=1e-14)
    for t in (.25,1.,2.):
        rho=model.evolve({0:model.q},t)
        actual=.5*np.abs(rho[0]-model.q).sum()
        assert actual<=t*speed+1e-14
        assert actual<=np.sqrt(.5*t*np.sum(means))+1e-14
