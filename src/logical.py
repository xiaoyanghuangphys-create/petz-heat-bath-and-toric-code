"""Rayleigh quotient of a syndrome-dressed nonlocal logical Pauli.

Here h flips the last bit of the 'shifted' species and Rh is a physical
horizontal loop of its error type. Its conjugate phase comes from the other
species. We use a maximum-likelihood *phase* predictor given only the checks.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from .oracle import table


def loop_mask(lat, shifted):
    # X dual horizontal loop crosses vertical edges; Z primal horizontal loop
    # traverses horizontal edges.
    return sum(1 << lat.edge(x, 0, int(shifted == "X")) for x in range(lat.L))


def phase_predictor(lat, phase_species, loop, p):
    logical_bit = 1 << (lat.m-1)
    labels = np.arange(2 * logical_bit)
    probs = np.zeros(len(labels))
    probs[0] = 1
    for e, col in enumerate(lat.columns[phase_species]):
        shift = (col & (logical_bit-1)) | (((loop >> e) & 1) * logical_bit)
        probs = (1-p)*probs + p*probs[labels ^ shift]
    # Each syndrome has two sums over all physical errors, one for each phase.
    phase = np.where(probs[:logical_bit] >= probs[logical_bit:], 1, -1)
    return np.tile(phase, 2), np.minimum(probs[:logical_bit], probs[logical_bit:]).sum()


def logical_witness(lat, shifted, p_shift, p_phase):
    """Deterministic finite-L gap upper bound. This is not a local disturbance."""
    phase_species = "Z" if shifted == "X" else "X"
    q = table(lat, shifted, p_shift)
    z = table(lat, phase_species, p_phase)
    labels = np.arange(len(q))
    h = 1 << (lat.m-1)
    loop = loop_mask(lat, shifted)
    f, failure = phase_predictor(lat, phase_species, loop, p_phase)
    overlap = np.sqrt(q * q[labels ^ h])
    F = overlap.sum()
    per_edge = []
    shift_loss = 0.0
    for e, (u, v) in enumerate(zip(lat.columns[shifted], lat.columns[phase_species])):
        rep = labels[labels < (labels ^ u)]
        mate = rep ^ u
        complement = np.sqrt((q[rep]+q[mate]) * (q[rep ^ h]+q[mate ^ h]))
        pair_overlap = overlap[rep] + overlap[mate]
        # b - (sqrt(ac)+sqrt(bd)) =
        # (sqrt(ad)-sqrt(bc))^2 / (b + sqrt(ac)+sqrt(bd)).
        defect = (np.sqrt(q[rep]*q[mate ^ h])-np.sqrt(q[mate]*q[rep ^ h]))**2
        loss = (pair_overlap / complement * defect / (complement + pair_overlap)).sum()
        shift_loss += loss
        sign = 1 - 2*((loop >> e) & 1)
        rep = labels[labels < (labels ^ v)]
        mate = rep ^ v
        disagree = (f[rep] != sign * f[mate])
        dz = (4*z[rep]*z[mate]/(z[rep]+z[mate]))[disagree].sum()
        per_edge.append(loss + (F-loss)*dz)
    return dict(overlap=F, phase_failure=failure, energy=sum(per_edge),
                sector_bracket_width=shift_loss/F,
                rayleigh=sum(per_edge)/F)


def phase_sector_eigenvalue(lat, shifted, p_phase, seed, tol=1e-10):
    """Exact logical-sector minimum when the shifted species is uniform.

    The complementary signed pair kernels are positive rank-one projections.
    On a tensor product with an X-pair projection, their sum is bounded above
    by the same sum tensored with identity. A constant vector in X attains it.
    """
    phase_species = "Z" if shifted == "X" else "X"
    z = table(lat, phase_species, p_phase)
    loop = loop_mask(lat, shifted)
    labels = np.arange(len(z))
    # Subtract from the identity analytically to minimize roundoff on diagonal.
    diag = np.zeros(len(z))
    row, col, val = [], [], []
    for e, v in enumerate(lat.columns[phase_species]):
        mate = labels ^ v
        den = z + z[mate]
        sign = 1 - 2*((loop >> e) & 1)
        diag += z[mate] / den
        row.append(labels)
        col.append(mate)
        val.append(-sign*np.sqrt(z*z[mate])/den)
    a = sparse.coo_matrix((np.concatenate(val), (np.concatenate(row),np.concatenate(col))),
                          shape=(len(z),len(z))).tocsr()
    a.setdiag(diag)
    values, vec = eigsh(a, k=1, which="SA", tol=tol, v0=np.random.default_rng(seed).normal(size=len(z)))
    g = values[0]
    return g, np.linalg.norm(a @ vec[:,0] - g*vec[:,0])
