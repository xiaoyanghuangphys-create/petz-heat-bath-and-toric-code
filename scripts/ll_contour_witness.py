"""Evaluate a fixed logical measurement on completed stationary-input path batches."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta
from src.ll_contour_decoder import measure


def binomial_limits(k, n, tail):
    lower = beta.ppf(tail,k,n-k+1) if k else 0.
    upper = beta.isf(tail,k+1,n-k) if k<n else 1.
    return lower, upper


def confidence(n, plus, minus, evolved, target_bound, delta):
    # Six one-sided exact binomial limits, including the marginal endpoint rate.
    # Correlation within a target/endpoint pair is allowed. Batches are independent.
    lp, up = binomial_limits(plus,n,delta/6)
    lm, um = binomial_limits(minus,n,delta/6)
    le, ue = binomial_limits(evolved,n,delta/6)
    lower = max(lp - um, le - target_bound, -target_bound)
    upper = min(up - lm, ue)
    return max(0.,lower,-upper), max(abs(lower),abs(upper)), le, ue


def run(raw_dir, output, family_size=None):
    targets = {}
    with open('data/ll_contour.csv') as stream:
        for row in csv.DictReader(stream):
            single = float(row['decoder_failure_upper_one_species'])
            targets[int(row['L'])] = 2*single - single**2
    cases = defaultdict(lambda: np.zeros(6, dtype=int))
    for path in sorted(raw_dir.glob('L*_r*_b*.npz')):
        match = re.fullmatch(r'L(\d+)_r(\d+)_b(\d+)\.npz', path.name)
        if not match:
            raise ValueError('unexpected batch name: '+path.name)
        L, r, _ = map(int, match.groups())
        if L not in targets:
            raise ValueError(f'First calculate the analytic target bound for L={L}')
        with np.load(path) as data:
            # A minimum-cost correction chosen solely from the syndrome defines
            # a fixed distinguishing measurement, including when multiple optima exist.
            initial = measure(data['initial'],L).any(axis=-1)
            final = measure(data['states'],L).any(axis=-1)
            times = data['times']
            if final.shape != (len(initial),len(times)):
                raise ValueError('incorrect batch or time axis in '+path.name)
            for j, t in enumerate(times):
                end = final[:,j]
                cases[L,r,float(t)] += [1,len(initial),initial.sum(),end.sum(),
                                        (end & ~initial).sum(),(initial & ~end).sum()]
    if not cases:
        raise ValueError('No complete NPZ batches at '+str(raw_dir))
    family = len(cases) if family_size is None else family_size
    if family < len(cases):
        raise ValueError('family size must cover all reported comparisons')
    with output.open('w',newline='') as stream:
        fields = ('L radius time batches n target_failed endpoint_failed positive negative '
                  'gap se gap_abs_lower95 measured_distance_upper95 endpoint_failure_lower95 endpoint_failure_upper95 '
                  'global_lower_sim95 measured_distance_upper_sim95 endpoint_failure_lower_sim95 '
                  'endpoint_failure_upper_sim95 target_failure_upper_analytic comparisons').split()
        writer = csv.writer(stream)
        writer.writerow(fields)
        for (L,r,t), (batches,n,init,end,plus,minus) in sorted(cases.items()):
            mean = (plus-minus)/n
            se = np.sqrt(max(0.,((plus+minus)/n-mean**2)/(n-1))) if n>1 else float('nan')
            limits = []
            for delta in (.05,.05/family):
                ll,uu,el,eu = confidence(n,plus,minus,end,targets[L],delta)
                if t==0:
                    if plus or minus:
                        raise ValueError('initial and zero-time measurements disagree')
                    ll,uu,eu = 0.,0.,min(eu,targets[L])
                limits.extend([ll,uu,el,eu])
            writer.writerow([L,r,t,batches,n,init,end,plus,minus,mean,se,*limits,targets[L],family])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',required=True,type=Path)
    parser.add_argument('--output',default='data/ll_stationary_witness.csv',type=Path)
    parser.add_argument('--family-size',type=int,help='total preassigned size/radius/time comparisons')
    args = parser.parse_args()
    run(args.raw_dir,args.output,args.family_size)
