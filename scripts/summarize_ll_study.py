"""Combine stationary-input measurements in one 95% simultaneous confidence band."""
import csv
import gzip
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta
from scripts.scalar_drift_confidence import upper_mean

SIZES = (32, 40)
RADII = (5, 6, 7, 8)
TIMES = (1, 2, 3, 4, 6, 8)
DATA = Path('data')


def rows(name):
    path = DATA / name
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt') as f:
        yield from csv.DictReader(f)


def key(row):
    return (int(row['L']), int(row.get('r', row.get('radius'))),
            int(float(row.get('t', row.get('time')))))


def beta_lower(k, n, delta):
    return beta.ppf(delta, k, n-k+1) if k else 0.


def beta_upper(k, n, delta):
    return beta.isf(delta, k+1, n-k) if k<n else 1.


def write(name, columns, values):
    with (DATA/name).open('w', newline='') as f:
        w = csv.writer(f); w.writerow(columns.split()); w.writerows(values)


def compute():
    # All base means are over independent initial endpoints. Within an endpoint,
    # different times and inner counts are dependent and never treated as replicates.
    limits = {k: [0., 1., 1/np.sqrt(2)] for k in product(SIZES, RADII, TIMES)}
    methods = []
    single, endpoint, guided, planted, prefix, overlap = [defaultdict(list) for _ in range(6)]
    for name, family, col, level in (
        ('ll_stationary_raw.csv', single, 'upper_score', None),
        ('ll_holding_raw.csv', single, 'deficit', 1),
        ('large_kl_reversal_outer.csv.gz', single, 'sym', None),
        ('ll_endpoint_raw.csv', endpoint, 'deficit', 12),
        ('ll_guided_endpoint_raw.csv', guided, 'deficit', 8),
        ('ll_holding_prefix.csv', prefix, 'score', None),
        ('ll_planted_raw.csv', planted, 'drift_score', 24),
        ('ll_planted_raw.csv', overlap, 'disturbance_score', 24)):
        for a in rows(name):
            if level is None or int(a.get('k', a.get('histories'))) == level:
                family[key(a)].append(float(a[col]))

    for family, count in ((single,48),(endpoint,12),(guided,6),(planted,4),(prefix,48),(overlap,4)):
        if len(family)!=count:
            raise ValueError('incomplete input grid')
    for k in planted:
        if len(planted[k])!=512:
            raise ValueError('incomplete planted experiment')
    combined = {k: endpoint[k]+guided.get(k,[])+planted.get(k,[]) for k in endpoint}
    # The sum of these family budgets plus the three witness families is <=0.05.
    for name, tensors, budget, column in (
        ('single_history',single,.006,1), ('target_endpoint',endpoint,.005,1),
        ('larger_proposal',guided,.005,1), ('evolved_endpoint',planted,.004,1),
        ('pooled_endpoint',combined,.007,1), ('stationary_prefix',prefix,.004,2),
        ('endpoint_overlap',overlap,.006,2)):
        delta=budget/len(tensors)
        for k, scores in tensors.items():
            m=np.mean(scores); se=np.std(scores,ddof=1)/np.sqrt(len(scores))
            cap=upper_mean(scores,delta)
            if column==2:
                no_hit=np.exp(-k[-1])*(1 if name=='stationary_prefix' else .5)
                cap=no_hit+cap/2
            limits[k][column]=min(limits[k][column],cap)
            methods.append([*k,name,len(scores),m,se,delta,cap])

    # Each pooled target threshold is shared across independent radius batches.
    pairs=list(rows('ll_stationary_long_pairs.csv'))
    n_lower=len(pairs)+len({(a['L'],a['minimum_pair_length']) for a in pairs})
    delta=.010/n_lower
    for a in pairs:
        k=key(a)
        lo=beta_lower(int(a['endpoint_positive']),int(a['n']),delta)
        hi=beta_upper(int(a['pooled_target_positive']),int(a['pooled_n']),delta)
        limits[k][0]=max(limits[k][0],lo-hi)
    simple=list(rows('ll_stationary_geometry.csv'))
    delta=.001/(2*len(simple))
    for a in simple:
        k=key(a); n=int(a['n'])
        limits[k][0]=max(limits[k][0],beta_lower(int(a['positive']),n,delta)-
                         beta_upper(int(a['negative']),n,delta))
    logical=list(rows('ll_stationary_witness.csv'))
    delta=.001/len(logical)
    for a in logical:
        k=key(a)
        limits[k][0]=max(limits[k][0],beta_lower(int(a['endpoint_failed']),int(a['n']),delta)-
                         float(a['target_failure_upper_analytic']))
    for L,r in product(SIZES,RADII):
        # No monotonicity assumption on drift. Its subadditivity follows by
        # contraction of both inputs for a common extra evolution time.
        for t in TIMES:
            z=limits[L,r,t]
            z[2]=min(limits[L,r,s][2] for s in TIMES if s<=t)
            for s in TIMES:
                if t-s in TIMES: z[1]=min(z[1],limits[L,r,s][1]+limits[L,r,t-s][1])
            if z[0]>z[1]:raise ArithmeticError('inconsistent bounds')
    write('ll_drift_limits.csv','L radius t global_drift_lower global_drift_upper isolated_rotation_upper',
          ([*k,*limits[k]] for k in sorted(limits)))
    write('ll_drift_upper_methods.csv','L radius t method outer_samples score_mean score_se one_sided_alpha physical_upper',methods)
    return limits


def plot(grid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.2),layout='constrained',sharey='row')
    for j,L in enumerate(SIZES):
        ax=axes[0,j]
        for t,shift,color in [(4,-.08,'#146b70'),(8,.08,'#ae542d')]:
            x=np.array(RADII)+shift
            lo,hi=np.array([grid[L,r,t][:2] for r in RADII]).T
            ax.vlines(x,lo,hi,color=color,lw=2.8,label=f'$t={t}$')
            for ends in (lo,hi):ax.plot(x,ends,ls='none',marker='_',color=color,ms=8,mew=1.5)
        ax.set(xticks=RADII,xlim=(4.6,8.4),ylim=(-.012,1.025),xlabel='Buffer radius',title=f'$L={L}$')
        if j==0:ax.set_ylabel('Global target drift');ax.legend(frameon=False,ncol=2)
        ax=axes[1,j];x=np.array(TIMES)
        lo,hi=np.array([grid[L,8,t][:2] for t in TIMES]).T
        ax.vlines(x,lo,hi,color='#1d647d',lw=2.8)
        for ends in (lo,hi):ax.plot(x,ends,ls='none',marker='_',color='#1d647d',ms=8,mew=1.5)
        ax.set(xticks=TIMES,xlim=(.6,8.4),ylim=(-.002,.15),xlabel='Time in updates per edge',title=f'$L={L}$, radius eight')
        if j==0:ax.set_ylabel('Global target drift')
        for a in axes[:,j]:
            a.axhline(.05,color='.32',lw=1.1,ls=':');a.grid(axis='y',alpha=.19)
    fig.suptitle('Drift of the low-noise toric-code target',fontsize=15,fontweight='semibold')
    fig.supxlabel('Bars span simultaneous 95% bounds. The dotted line marks 0.05.',fontsize=9)
    for ext in ('pdf','png'):fig.savefig(f'figures/ll_large_radius_drift.{ext}',dpi=210)
    plt.close(fig)

    # The recovery interval uses the triangle inequality. All three distances
    # refer to the same fixed channel and the same time.
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.0),layout='constrained',sharey=True)
    times=np.array((0, *TIMES))
    p=.02
    a,b=(1-2*p)**4,(1-2*p)**6
    one=np.array([1+2*a+b,1-b,1-b,1-2*a+b])/4
    marginal=np.outer(one,one)
    initial=[np.abs(marginal-marginal[::-1,::-1]).sum()/(2*np.sqrt(2)),(1-2*p)/np.sqrt(2)]
    for L,shift,color in ((32,-.08,'#146b70'),(40,.08,'#ae542d')):
        disturbance=[initial]
        recovery=[initial]
        for t in TIMES:
            lo,hi,signal=grid[L,8,t]
            disturbance.append([0,signal])
            recovery.append([max(0,lo-signal),min(1,hi+signal)])
        for ax,intervals in zip(axes,(disturbance,recovery)):
            lo,hi=np.array(intervals).T
            ax.vlines(times+shift,lo,hi,color=color,lw=2.4,label=f'$L={L}$')
            for end in (lo,hi):
                ax.plot(times+shift,end,ls='none',marker='_',color=color,ms=7)
    for ax,title in zip(axes,('Isolated rotation','Recovery relative to the target')):
        ax.set(xticks=times,xlim=(-.4,8.4),ylim=(-.012,.77),xlabel='Time in updates per edge',title=title)
        ax.axhline(.05,color='.32',ls=':',lw=1)
        ax.grid(axis='y',alpha=.19)
    axes[0].set_ylabel('Trace distance')
    axes[1].legend(frameon=False,ncol=2)
    fig.suptitle('Radius eight at low noise',fontsize=14)
    for ext in ('pdf','png'):
        fig.savefig(f'figures/ll_large_radius_rotation.{ext}',dpi=210)
    plt.close(fig)


if __name__=='__main__':plot(compute())
