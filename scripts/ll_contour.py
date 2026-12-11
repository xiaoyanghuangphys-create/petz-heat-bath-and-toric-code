"""Long-time logical drift bound for finite buffered tori under LL noise."""
import csv
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

from src.dynamics import ball
from src.oracle import Lattice


def erased_logical(lat, species, region):
    """Find whether the single measured logical shift lies in the exterior image."""
    pivots = {}
    for e, col in enumerate(lat.columns[species]):
        if e in region:
            continue
        while col:
            i = col.bit_length() - 1
            if i not in pivots:
                pivots[i] = col
                break
            col ^= pivots[i]
    logical = 1 << (lat.m - 1)
    while logical:
        i = logical.bit_length() - 1
        if i not in pivots:
            return False
        logical ^= pivots[i]
    return True


def neighbors(array):
    return (np.roll(array, 1, 0) + np.roll(array, -1, 0)
            + np.roll(array, 1, 1) + np.roll(array, -1, 1))


def odd_winding_walks(L, cutoff):
    """Integer counts of non-backtracking walks closed with odd x winding."""
    origin = np.zeros((L, 2*L), dtype=object)
    origin[0, 0] = 1
    previous, current = origin, neighbors(origin)
    for length in range(1, cutoff + 1):
        yield current[0, L]
        # Of four choices on the first step, one reversal is forbidden later.
        subtract = 4 if length == 1 else 3
        previous, current = current, neighbors(current) - subtract * previous


def failure_bound(L, cutoff=256):
    """Peierls union bound for one measured homology bit at p=1/50."""
    # All combinatorial/probability calculations use integers or rationals.
    finite_sum = Fraction(0)
    for length, count in enumerate(odd_winding_walks(L, cutoff), 1):
        if not count:
            continue
        numerator = sum(comb(length, k) * 49**(length-k)
                        for k in range((length+1)//2, length+1))
        fault_tail = Fraction(numerator, 50**length)
        finite_sum += Fraction(L**2 * count, 2*length) * fault_tail
    b = Fraction(21, 25)  # 3 * 2 sqrt(p(1-p)) = 0.84
    rest = (Fraction(2*L**2, 3*(cutoff+1)) * b**(cutoff+1) / (1-b)
            if cutoff < L**2 else 0)
    return min(Fraction(1), finite_sum + rest)


def main():
    output = Path('data/ll_contour.csv')
    with output.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('L r patch_size edges exterior_hides_both_logicals_per_orientation max_counted_length decoder_failure_upper_one_species stationary_drift_lower'.split())
        for L in (20, 24, 28, 32, 40):
            lattice = Lattice(L)
            bound = failure_bound(L)
            for r in (5, 6, 7, 8):
                if r > L//4:
                    continue
                regions = [set(ball(lattice, edge, r)) for edge in (0, 1)]
                hidden = all(erased_logical(lattice, species, region)
                             for species in ('X', 'Z') for region in regions)
                if not hidden:
                    raise ValueError(f'Logical shift visible at L={L}, r={r}')
                lower = max(Fraction(0), (1-bound)**2 - Fraction(1, 4))
                # Round conservatively for public floating outputs.
                upper_float = np.nextafter(float(bound), np.inf)
                lower_float = np.nextafter(float(lower), -np.inf)
                writer.writerow([L, r, len(regions[0]), lattice.N, int(hidden), 256,
                                 upper_float, lower_float])
            f.flush()
            print(L, float(bound), flush=True)


if __name__ == '__main__':
    main()
