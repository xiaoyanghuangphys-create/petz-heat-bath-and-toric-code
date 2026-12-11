import numpy as np
import pytest
from src.large_kl import AllEdgeTarget
from src.path_kl import exact_keeps
from src.pfaffian import log_probability
from src.oracle import Lattice, table


@pytest.mark.parametrize("p",[.02,.2])
def test_clean_update_log_mass_and_derivatives(p):
    L=4
    model=AllEdgeTarget(L,p)
    rng=np.random.default_rng(7412)
    lat=Lattice(L)
    for species in ("X","Z"):
        probabilities=table(lat,species,p)
        for i in range(7):
            bits=(rng.random(lat.N)<p) if i else np.zeros(lat.N,bool)
            label=lat.label(species,sum(1<<int(e) for e in np.flatnonzero(bits)))
            q=probabilities[label]
            neighbor=probabilities[label^np.array(lat.columns[species])]
            np.testing.assert_allclose(model.keep(bits,species),q/(q+neighbor),atol=1e-10)
            assert abs(model.logq(bits,species)-np.log(q))<1e-10


def test_large_torus_patch_update_signs():
    # A dilute low-temperature sample including errors that cross both cuts.
    L,p=12,.02
    rep=np.random.default_rng(37383).random(2*L*L)<p
    rep[2*(L-1)]=True
    rep[2*(L*L-L)+1]=True
    model=AllEdgeTarget(L,p)
    for species in ("X","Z"):
        np.testing.assert_allclose(model.logq(rep,species),log_probability(L,species,rep,p),atol=1e-10)
        np.testing.assert_allclose(model.keep(rep,species),exact_keeps(L,species,rep,p),atol=1e-9)


def test_erased_panel_agrees_with_torus_projection_and_patch_transfer():
    from scipy.special import expit
    from src.large_kl import StaticPatch
    from src.cmi import patch_log_ratio
    from src.dynamics import ball
    L=20
    lattice=Lattice(L)
    rng=np.random.default_rng(19552)
    rep=rng.random(lattice.N)<.045
    for species in ('X','Z'):
        r=5
        panel=StaticPatch(L,r,.02,species)
        values=panel.all_keeps(rep)
        for edge in (0,lattice.edge(L//2,L//2,1), lattice.edge(L-1,0,0)):
            qs=np.full(lattice.N,.5)
            qs[list(ball(lattice,edge,r))]=.02
            second=rep.copy();second[edge]^=True
            ref=expit(log_probability(L,species,rep,qs)-log_probability(L,species,second,qs))
            assert abs(values[edge]-ref)<1e-10
        edge=lattice.edge(L//2,L//2,1)
        positive=expit(patch_log_ratio(lattice,species,.02,rep[None,:],edge,r))[0]
        assert abs(values[edge]-positive)<1e-10
