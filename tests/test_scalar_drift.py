import itertools
import numpy as np
from src.scalar_drift import native,scores,intervals
from src.oracle import Lattice
from src.buffer_oracle import BufferOracle
from src.dynamics import SectorModel


def test_jensen_and_heldout_sign_by_enumeration():
    # Stationary target [1/3,2/3]. A hypothetical conditional reverse law uses two
    # equiprobable weights at each endpoint. Their means have q-average one.
    q=np.array([1/3,2/3])
    ws=np.array([[.1,.3],[.8,2.]])
    exact=.5*(q*np.abs(1-ws.mean(axis=1))).sum()
    last=1.
    for k in range(2,8):
        avg=np.zeros(2)
        for s,inds in itertools.product(range(2),itertools.product(range(2),repeat=k)):
            w=ws[s,list(inds)]
            mixture=q[s]/(2**k)*(1+w.mean())/2
            avg+=mixture*np.array(scores(np.log(w)))
        assert avg[0]<=exact+1e-12<=avg[1]+2e-12
        assert avg[1]<=last+1e-12
        last=avg[1]


def test_small_system_drift_integral():
    p=.2;lat=Lattice(2)
    x,z=[BufferOracle(lat,s,p,1) for s in ("X","Z")]
    model=SectorModel(lat,p,p,1)
    exact=.5*np.abs(model.evolve({0:model.q},1.)[0]-model.q).sum()
    fn=native()
    logs=np.empty(16)
    estimate=[]
    for i in range(512):
        assert not fn(x.ptr,z.ptr,2,p,1.,len(logs),i,logs)
        estimate.append(scores(logs))
    meanlo,meanhi,se_l,se_u,lo95,hi95=intervals(np.array(estimate))
    assert meanlo-4*se_l<=exact<=meanhi+4*se_u
    assert lo95<=exact<=hi95
    assert not fn(x.ptr,z.ptr,2,p,0.,16,7755,logs)
    np.testing.assert_allclose(logs,0.,atol=1e-14)


def test_betting_upper_coverage_exact_binomial():
    from scipy.stats import binom
    from scripts.scalar_drift_confidence import upper_mean
    n=18
    highs=[upper_mean(np.r_[np.ones(k),np.zeros(n-k)],.05) for k in range(n+1)]
    for mu in (.07,.21,.5,.87):
        violation=sum(binom.pmf(k,n,mu) for k,upper in enumerate(highs) if upper<mu)
        assert violation<=.05+1e-12
