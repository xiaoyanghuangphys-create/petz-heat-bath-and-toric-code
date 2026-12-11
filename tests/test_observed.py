import numpy as np
from src.oracle import Lattice
from src.observed import features,feature_matrix,train,events,estimate


def test_label_level_witness_features():
    lat=Lattice(8)
    rng=np.random.default_rng(71)
    a=(rng.random((19,lat.N))<.1).astype(np.uint8)
    for sp in ("X","Z"):
        alt=a.copy()
        # Add the X star at (0,0), or the Z plaquette there, both stabilizers.
        edges=[0,1,lat.edge(-1,0,0),lat.edge(0,-1,1)] if sp=="X" else [0,1,lat.edge(0,1,0),lat.edge(1,0,1)]
        alt[:,edges]^=1
        pack=lambda z:np.packbits(z,axis=1,bitorder="little")
        fa,fb=(features(lat,pack(z),sp) for z in (a,alt))
        for k in fa: np.testing.assert_array_equal(fa[k],fb[k])


def test_heldout_pulse_contrast():
    target=np.tile(np.arange(2),500).reshape(-1,1)
    other=target.copy();other[:500]=1
    fit=train([target,target,other],(0,-.3,.3),["binary"])
    stats=estimate(fit,[target,target,other],"disturbance",.3)
    assert abs(stats["gap"]-.075)<1e-14
    assert 0.05 < stats["lower95"] < stats["gap"]


def test_probability_score_matches_sum_over_queried_orbits():
    from src.buffer_oracle import BufferOracle
    lat=Lattice(4)
    rng=np.random.default_rng(7719)
    reps=rng.integers(0,2,(12,lat.N),dtype=np.uint8)
    first,second=[BufferOracle(lat,"X",.2,k) for k in (1,2)]
    got=features(lat,np.packbits(reps,axis=1,bitorder="little"),"X",first,(first,second))
    parts=np.array([first.keep(np.full(len(reps),e),reps)/second.keep(np.full(len(reps),e),reps)-1 for e in range(lat.N)])
    np.testing.assert_allclose(got["conditional_score"],parts.sum(axis=0),atol=1e-12)
    np.testing.assert_allclose(got["conditional_abs"],abs(parts).sum(axis=0),atol=1e-12)


def test_initial_global_orbit_imbalance_equals_trace_norm():
    from src.oracle import table
    lat=Lattice(3)
    q=table(lat,"X",.2)
    translated=q[np.arange(len(q))^lat.columns["X"][0]]
    arg=np.abs(np.log(q)-np.log(translated))
    np.testing.assert_allclose(.3*np.dot(q,np.tanh(arg/2)),.5*np.abs(.3*(translated-q)).sum())


def test_quantum_y_rotation_x_witness_reduction():
    from src.dynamics import SectorModel
    lat=Lattice(2)
    for radius in (1,None):
        model=SectorModel(lat,.02,.2,radius)
        populations=[]
        for name in ("identity","bitflip","rotation"):
            v=model.evolve(model.initial(0,name),.83)[0]
            populations.append(v.reshape(1<<lat.m,1<<lat.m).sum(axis=0))
        stationary,flip,rot=populations
        np.testing.assert_allclose(rot-stationary,(.5/.3)*(flip-stationary),atol=2e-14)
