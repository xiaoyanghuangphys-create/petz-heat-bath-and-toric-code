"""Verify exact endpoint likelihood and the use of a different reverse buffer."""
import numpy as np

from src.oracle import Lattice, table
from src.buffer_oracle import BufferOracle
from src.dynamics import SectorModel
from src.ll_stationary import native, walk, proposal_walk
from scripts.run_ll_endpoint import deficit


def test_positive_deficit_and_unresolved_scores():
    w=np.log([[.4,.1],[.8,2.5]])
    np.testing.assert_allclose(deficit(w),[.4,0.])
    w[0,0]=-np.inf
    np.testing.assert_allclose(deficit(w),[.6,0.])


def test_guided_conditional_likelihood_against_exact_small_torus():
    L,p,t=2,.2,.3
    lat=Lattice(L); model=SectorModel(lat,p,p,1)
    evolved=model.evolve({0:model.q},t)[0]
    bits=np.zeros((2,lat.N),np.uint8)
    # A fixed target endpoint; the proposal uses a different edge conditional.
    true=evolved[0]/model.q[0]
    specific=[BufferOracle(lat,s,p,1) for s in ('X','Z')]
    guides=[BufferOracle(lat,s,p,0) for s in ('X','Z')]
    target=[x.ptr for x in specific];proposal=[x.ptr for x in guides]
    keep=native().short_patch_keep
    tabs=[table(lat,s,p) for s in ('X','Z')]
    def log_mass(state):
        labels=[lat.label(s,int(b[0])) for s,b in zip(('X','Z'),np.packbits(state,axis=-1,bitorder='little'))]
        return sum(np.log(q[s]) for q,s in zip(tabs,labels))
    initial=log_mass(bits);weights=[]
    for seed in range(4096):
        end,ratio=proposal_walk(keep,proposal,target,L,[t],seed,bits)
        weights.append(np.exp(log_mass(end[0])-initial-ratio[0]))
        if seed<8:
            reference,_=walk(keep,proposal,L,[t],seed,bits)
            np.testing.assert_array_equal(end,reference)
    assert abs(np.mean(weights)-true)<4*np.std(weights,ddof=1)/np.sqrt(len(weights))
