import numpy as np
from scipy.stats import binom

from scripts.run_stratified_cmi import sample_stratum
from src.cmi import binary_kl,exact_cmi
from src.dynamics import ball
from src.oracle import Lattice, table


def test_central_error_and_stratified_expectation():
    # Enumerate the physical errors outside the core. Their probability mass
    # in each count class and weighted KL recover both exact quantities.
    lat=Lattice(2)
    p=.02
    core=0
    near=np.array(sorted(set(ball(lat,core,2))-{core}))
    q=table(lat,"X",p)
    u=table(lat,"X",p,ball(lat,core,1))
    mates=np.arange(len(q)) ^ lat.columns["X"][core]
    kl=binary_kl(np.log(q/q[mates]),np.log(u/u[mates]))
    np.testing.assert_allclose(kl,kl[mates],atol=2e-15)
    mass=np.zeros(5)
    mean=0
    for mask in range(0,1<<lat.N,2):
        bits=(mask >> np.arange(lat.N)) & 1
        k=int(bits.sum())
        weight=p**k*(1-p)**(lat.N-1-k)
        mass[min(4,bits[near].sum())]+=weight
        mean+=weight*kl[lat.label("X",mask)]
    counts=np.arange(len(near)+1)
    praw=binom.pmf(counts,len(near),p)
    np.testing.assert_allclose(mass,np.r_[praw[:4],praw[4:].sum()])
    np.testing.assert_allclose(mean,exact_cmi(lat,"X",p,0,1))
    draws,k=sample_stratum(np.random.default_rng(3456),lat,p,core,near,
                           counts[4:],praw[4:]/praw[4:].sum(),120)
    assert not np.any(draws[:,core])
    np.testing.assert_array_equal(draws[:,near].sum(1),k)
