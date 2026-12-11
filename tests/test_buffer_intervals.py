"""The exported confidence limits must agree with structural identities of the bath."""
import csv
from itertools import permutations, product
from pathlib import Path

import numpy as np

from scripts.summarize_buffer_grid import LS, PS, RS, TS, METRICS, bounds


def test_published_global_intervals_and_shared_drift():
    intervals = bounds()
    data = Path(__file__).resolve().parents[1] / 'data' / 'buffer_distance_limits.csv'
    with data.open() as f:
        published = {(r['channel'], int(r['L']), float(r['p']), int(r['radius']),
                      float(r['t']), r['metric']): [float(r['global_lower']), float(r['global_upper'])]
                     for r in csv.DictReader(f)}
    assert len(published) == 1008
    assert published.keys() == intervals.keys()
    for key, limits in intervals.items():
        np.testing.assert_allclose(published[key], limits, rtol=0, atol=1e-9)
    for channel, L, p, radius in product(('rotation', 'bitflip'), LS, PS, RS):
        previous = (1., 1.)
        for t in TS:
            at_time = {m: intervals[channel, L, p, radius, t, m] for m in METRICS}
            assert at_time['drift'] == intervals['rotation', L, p, radius, t, 'drift']
            for m, a, b in permutations(METRICS):
                lower, upper = at_time[m]
                assert 0 <= lower <= upper <= 1
                assert lower >= at_time[a][0] - at_time[b][1] - 1e-12
                assert upper <= at_time[a][1] + at_time[b][1] + 1e-12
            disturbance = at_time['disturbance']
            assert all(value <= earlier + 1e-12 for value, earlier in zip(disturbance, previous))
            previous = disturbance
