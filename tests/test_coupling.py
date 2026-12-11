import numpy as np
from scipy.stats import binom
from src.coupling import sample, upper_confidence
from src.oracle import Lattice
from src.dynamics import SectorModel


def test_coupled_paths_marginals_and_bounds():
    lat=Lattice(2)
    n=16384
    times=[0.,.5,2.]
    model=SectorModel(lat,.2,.2,1)
    paths=sample(lat,.2,1,n,times,4213)
    def labels(name, sp):
        b=np.unpackbits(paths[name],axis=-1,bitorder="little")[:,:,:lat.N]
        return np.bitwise_xor.reduce(b*np.array(lat.columns[sp]),axis=2)
    x,y,z=labels("x_ref","X"),labels("x_flip","X"),labels("z_ref","Z")
    np.testing.assert_array_equal(x!=y,paths["alive"].astype(bool))
    assert np.all(np.diff(paths['alive'].astype(int),axis=1)<=0)
    a=model.initial(0,"identity")
    b=model.initial(0,"bitflip")
    for j,t in enumerate(times):
        mass=model.evolve(a,t)[0]
        pert=model.evolve(b,t)[0]
        qx=np.bincount(x[:,j]+(z[:,j]<<lat.m),minlength=len(mass))/n
        qy=np.bincount(y[:,j]+(z[:,j]<<lat.m),minlength=len(mass))/n
        for ref,est in ((mass,qx),((pert-.7*mass)/.3,qy)):
            # Per-label deviation compared to its binomial standard deviation.
            assert np.all(abs(ref-est) < 5*np.sqrt(np.maximum(ref*(1-ref),0)/n)+3/n)
        truth=.5*abs(pert-mass).sum()
        assert truth <= .3*upper_confidence(paths["alive"][:,j].sum(),n,.001)


def test_rotation_envelope_and_coherence_erasure():
    from src.coupling import y_initial,sample_y_survival

    lat=Lattice(2)
    model=SectorModel(lat,.2,.2,1)
    n=2048
    times=[0.,.5,2.]
    initial=y_initial(lat,.2,0,n,4217)
    alive=sample_y_survival(lat,.2,1,times,initial,275)
    assert np.all(np.diff((alive!=0).astype(int),axis=1)<=0)
    a=model.initial(0,"rotation")
    h=model.basis.pauli(0,"Y")[0]
    tv=.5*abs(model.q-model.q[model.labels^h]).sum()
    assert abs(model.metrics(a,0)["D"]-tv/np.sqrt(2))<1e-13
    assert np.max(abs(model.edge_action(a[h],0,h)))<1e-14
    for idx,t in enumerate(times):
        rho=model.evolve(a,t)
        ref=model.evolve({0:model.q},t)
        coh=.5*abs(rho[h]).sum()
        assert coh<=.5*np.exp(-t)*tv+1e-12
        delta={**rho,0:rho[0]-ref[0]+model.q}
        true=model.metrics(delta,0)["D"]
        k=np.count_nonzero(alive[:,idx])
        assert true<=.5*(upper_confidence(k,n,.0001)+np.exp(-t)*tv)+1e-12
