import numpy as np
import pytest

from src.dynamics import SectorModel, parity, vector_sign
from src.logical import logical_witness, loop_mask, phase_predictor, phase_sector_eigenvalue
from src.oracle import Lattice


@pytest.mark.parametrize("shifted", ["X","Z"])
def test_full_quantum_witness(shifted):
    lat = Lattice(2)
    ps, pp = .27, .07
    px, pz = (ps, pp) if shifted == "X" else (pp, ps)
    model = SectorModel(lat, px, pz)
    loop = loop_mask(lat, shifted)
    phase_species = "Z" if shifted == "X" else "X"
    f, _ = phase_predictor(lat, phase_species, loop, pp)
    h, sign, phase = model.basis.string(loop if shifted=="X" else 0,
                                        loop if shifted=="Z" else 0)
    indices = model.labels
    zlabels = indices >> lat.m if shifted=="X" else indices % model.n
    Q = phase * vector_sign(indices, sign) * f[zlabels]
    # The actual observable matrix element Q[s,s+h] and its KMS dual.
    assert not parity(h & sign)
    root = np.sqrt(model.q * model.q[indices ^ h])
    rho = root * Q
    energy = lat.N * np.vdot(Q, rho - model.jump(h)(rho)).real
    res = logical_witness(lat, shifted, ps, pp)
    np.testing.assert_allclose(energy, res['energy'], rtol=1e-12)


def test_logical_sector_eigenvalue():
    lat = Lattice(2)
    g, err = phase_sector_eigenvalue(lat, "X", .5, seed=2008)
    assert abs(g-2) < 1e-12
    assert err < 1e-12
    model = SectorModel(lat, .5, .02)
    h = 1 << (lat.m-1)
    op = model.jump(h)
    # Direct full sector only on 2x2; small enough for independent certification.
    J = np.asarray(op(np.eye(len(model.q))))
    weight = (model.q*model.q[model.labels ^ h])**.25
    symmetric = J * weight[None,:] / weight[:,None]
    np.testing.assert_allclose(symmetric, symmetric.T, atol=1e-15)
    direct = lat.N*(1-np.linalg.eigvalsh(symmetric)[-1])
    g, err = phase_sector_eigenvalue(lat, "X", .02, 8871)
    assert abs(g - direct) < 2e-13
