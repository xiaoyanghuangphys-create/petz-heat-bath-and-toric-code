import numpy as np
import pytest
from src.oracle import Lattice, table
from src.dynamics import SectorModel
from src.buffer_oracle import BufferOracle
from src.path_distances import log_pair,one_outer,eigtrace,sign_observable


@pytest.mark.parametrize("p",[.02,.2])
def test_rank_two_paired_probabilities(p):
    rng=np.random.default_rng(673)
    for L in (2,3,4):
        lat=Lattice(L)
        for sp in ("X","Z"):
            q=table(lat,sp,p)
            for i in range(20):
                b=(rng.random(lat.N)<(.5 if i%2 else p)).astype(np.uint8)
                s=lat.label(sp,sum(1<<e for e in range(lat.N) if b[e]))
                np.testing.assert_allclose(log_pair(L,sp,b,p),np.log(q[[s,s^lat.columns[sp][0]]]),atol=1e-9)


def test_witness_and_signed_trace():
    for d in ([3.,4.,1.],[-2.,1.,-3.],[-4.,-5.,0.],[0.,0.,0.]):
        d=np.array(d)
        D=np.array([[d[0],1j*d[2]],[-1j*d[2],d[1]]])
        H=sign_observable(d)
        np.testing.assert_allclose(H @ d+H[2]*d[2],abs(np.linalg.eigvalsh(D)).sum())
        np.testing.assert_allclose(eigtrace(d),abs(np.linalg.eigvalsh(D)).sum())


def test_t_zero_jensen_and_helstrom():
    lat=Lattice(2)
    oracle=[BufferOracle(lat,s,.2,1) for s in ("X","Z")]
    result=np.array([one_outer(2,.2,0,4,oracle,np.random.default_rng(i)) for i in range(160)])
    zz=result.reshape(-1,2,3,2)
    np.testing.assert_allclose(zz[:,:,:,0],zz[:,:,:,1],atol=1e-12)
    np.testing.assert_allclose(zz[:,:,1],0,atol=1e-12)
    model=SectorModel(lat,.2,.2)
    true=model.metrics(model.initial(0,"rotation"),0)['D']
    assert abs(zz[:,0,0,1].mean()-true)<4*zz[:,0,0,1].std()/np.sqrt(len(zz))


def test_double_double_homology_projection():
    from src.path_distances import native
    from src.oracle import ProbabilityOracle
    lat=Lattice(8)
    oracle=ProbabilityOracle(lat,.02,.02)
    b=np.zeros(lat.N,dtype=np.uint8)
    for x in range(8):
        b[lat.edge(x,0,0)]=1
    # A rare pure horizontal Z winding. The positive strip includes the
    # second, hidden winding and avoids subtracting near-equal Pfaffians.
    s=lat.label("Z",int.from_bytes(np.packbits(b,bitorder="little").tobytes(),"little"))
    q=np.zeros(1)
    assert native().precise_probability(8,1,.02,b,q)==0
    np.testing.assert_allclose(q[0],oracle.logq("Z",s),atol=1e-9)


def test_refined_population_bounds_against_exact_evolution():
    from scripts.refine_rotation import one

    L, p, r, t = 2, .2, 1, .75
    lattice = Lattice(L)
    model = SectorModel(lattice, p, p, r)
    oracles = [BufferOracle(lattice, species, p, r) for species in ("X", "Z")]
    evolved = model.evolve({0: model.q}, t)[0]
    initial_rotation = model.initial(0, "rotation")[0]
    perturbed = model.evolve({0: initial_rotation}, t)[0]
    exact = [np.linalg.norm(difference, 1) / 2 for difference in
             (perturbed - model.q, evolved - model.q, perturbed - evolved)]
    rng = np.random.default_rng(17735)
    scores = np.stack([one(L, p, 16, t, oracles, rng) for _ in range(350)])
    for level in (scores[:, :3], scores[:, 3:]):
        lower, upper = level.mean(axis=0).T
        se_lower, se_upper = level.std(axis=0, ddof=1).T / np.sqrt(len(level))
        assert np.all(lower - 4 * se_lower <= exact)
        assert np.all(exact <= upper + 4 * se_upper)
