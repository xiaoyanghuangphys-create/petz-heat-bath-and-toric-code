import numpy as np
import pytest

from src.oracle import Lattice, ProbabilityOracle, edge_rates, fourier_table, table


def enumerate_errors(lat, species, rates):
    out = np.zeros(1 << lat.m)
    for error in range(1 << lat.N):
        bits = ((error >> np.arange(lat.N)) & 1).astype(bool)
        out[lat.label(species, error)] += np.prod(np.where(bits, rates, 1-rates))
    return out


@pytest.mark.parametrize("species", ["X", "Z"])
def test_all_raw_labels_and_marginals(species):
    lat = Lattice(2)
    p = np.linspace(.021, .5, lat.N)
    oracle = ProbabilityOracle(lat, p, p)
    full = enumerate_errors(lat, species, p)
    for region in (None, [], [0, 1, 2, 6], list(range(lat.N))):
        rates = edge_rates(lat, p, region)
        exact = enumerate_errors(lat, species, rates)
        twirled = full.copy()
        for e, col in enumerate(lat.columns[species]):
            if region is not None and e not in region:
                twirled = (twirled + twirled[np.arange(len(full)) ^ col])/2
        from_transfer = np.exp([oracle.logq(species, k, region) for k in range(len(full))])
        for result in (twirled, table(lat, species, p, region),
                       fourier_table(lat, species, p, region), from_transfer):
            np.testing.assert_allclose(result, exact, atol=1e-16, rtol=2e-13)
            np.testing.assert_allclose(result.sum(), 1, atol=1e-15)
        for label in range(len(full)):
            assert lat.label(species, lat.representative(species, label)) == label


def test_cycle_conventions():
    lat = Lattice(4)
    for species, d_horizontal, d_vertical in (("X", 1, 0), ("Z", 0, 1)):
        observed = sum(1 << lat.edge(x, 0, d_horizontal) for x in range(lat.L))
        hidden = sum(1 << lat.edge(0, y, d_vertical) for y in range(lat.L))
        assert lat.label(species, observed) == 1 << (lat.m-1)
        assert lat.label(species, hidden) == 0


@pytest.mark.parametrize("species", ["X","Z"])
def test_four_by_four_low_precision(species):
    lat = Lattice(4)
    p = 0.0003
    positive = table(lat, species, p)
    assert positive.min() > 0
    oracle = ProbabilityOracle(lat, p, p)
    for idx in (positive.argmin(), 0, 8617):
        assert abs(oracle.logq(species, idx) - np.log(positive[idx])) < 1e-12
    with pytest.raises(ArithmeticError, match="cancellation floor"):
        fourier_table(lat, species, p)
    np.testing.assert_allclose(fourier_table(lat, species, .2),
                               table(lat, species, .2), rtol=2e-11, atol=0)


def test_uniform_edges():
    lat = Lattice(6)
    oracle = ProbabilityOracle(lat, .5, .01)
    for label in (0, 183, (1 << 36) - 1):
        assert oracle.logq("X", label) == pytest.approx(-36 * np.log(2))
        assert oracle.logq("Z", label, []) == pytest.approx(-36 * np.log(2))
