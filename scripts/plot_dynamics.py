"""Figures and grid-based summaries of deterministic trace/KMS distances."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'figures'
COL = ['#26718d','#ce6634','#26836c','#8463a3']

def read(name):
    with (ROOT/'data'/name).open() as f:
        return [{k:(v if k in ('channel','radius') or v=='' else float(v))
                for k,v in row.items()} for row in csv.DictReader(f)]

def subset(rows, **key):
    return sorted([a for a in rows if all(a[k]==v for k,v in key.items())],key=lambda r:r['t'])

def plot(ax,rows,key,c,**kw):
    xy=[(a['t'],a[key]) for a in rows if a[key]!='' and a[key]>1e-14]
    if xy:
        x,y=zip(*xy)
        ax.plot(x,y,c=c,**kw)

def frame(ax,title,ylabel,log=True,tmax=8):
    ax.set(xlabel='Time (updates per edge)',ylabel=ylabel,title=title,xlim=(-.13,tmax+.15))
    if log:
        ax.set_yscale('log')
    ax.grid(axis='y',alpha=.14)
    ax.spines[['top','right']].set_visible(False)

def save(fig,stem):
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{stem}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)

def summary(rows):
    groups={}
    for row in rows:
        k=tuple(row[v] for v in ['L','px','pz','edge','channel','radius'])
        groups.setdefault(k,{})[row['t']]=row
    with (ROOT/'data/dynamics_summary.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['L','px','pz','edge','channel','radius','t_last','grid_D_le_0.1','grid_D_le_0.05',
                     'grid_D_le_0.01','grid_E2half_le_0.05','max_D_grid_4_to_8','slope_logD_1_to_4',
                     'slope_1_to_2','slope_2_to_4'])
        for key,bytime in groups.items():
            path=sorted(bytime.values(),key=lambda a:a['t'])
            ts=np.array([r['t'] for r in path])
            ds=np.array([r['D'] for r in path])
            es=np.array([r['E2']/2 for r in path])
            first=lambda vals,tol: next((t for t,d in zip(ts,vals) if d<=tol),'censored')
            def fit(lo,hi):
                sel=(ts>=lo)&(ts<=hi)&(ds>1e-13)
                if key[-1]=='exact' and np.count_nonzero(sel)>=2:
                    return -np.polyfit(ts[sel],np.log(ds[sel]),1)[0]
                return ''
            window=ds[(ts>=4)&(ts<=8)]
            wr.writerow([*key,ts.max(),*[first(ds,tol) for tol in (.1,.05,.01)],first(es,.05),
                         window.max() if len(window) else '',fit(1,4),fit(1,2),fit(2,4)])

def main():
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'semibold',
                         'legend.fontsize':8,'pdf.fonttype':42,'axes.labelsize':9})
    files=['dynamics_l2','dynamics_l3','dynamics_pop','dynamics_uniform']
    supplemental=['dynamics_l3_extra']+[f'asymmetric_reset_L{i}' for i in (2,3,4)]
    rows=[]
    for name in files+supplemental:
        p=ROOT/f'data/{name}.csv'
        if p.exists() and p.stat().st_size:
            rows+=read(name+'.csv')
    summary(rows)
    holding=read('holding_l4.csv')
    with (ROOT/'data/holding_summary.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['channel','radius','t_start','t_end','step','grid_points','max_grid_D','intergrid_upper_D'])
        for channel in ('reset','identity'):
            for r in ('exact','1','2'):
                a=[v for v in subset(holding,channel=channel,radius=r) if v['t']>=4]
                speed=[v['trace_speed'] for v in a]
                ds=np.array([v['D'] for v in a])
                dt=np.diff([v['t'] for v in a])
                upper=(ds[:-1]+ds[1:]+dt*speed[:-1])/2
                w.writerow([channel,r,a[0]['t'],a[-1]['t'],max(dt),len(a),ds.max(),upper.max()])
    def select(**kw):
        data=subset(rows,edge=0,**kw)
        return list({a['t']:a for a in data if a['t']<=8}.values())
    pairs=[(.02,.02),(.109,.109),(.495,.02)]
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.45),layout='constrained')
    for j,(name,title) in enumerate([('reset','Single-edge reset'),('rotation','Coherent Y rotation'),('bitflip','Bit-flip channel')]):
        ax=axes[j]
        frame(ax,title,'Relative trace distance  D(t) / D(0)')
        rates=(pairs if j<2 else [(.02,.02),(.109,.109),(.2,.2)])
        for ((x,z),c) in zip(rates,COL):
            for L in ((2,3) if j<2 else (2,3,4)):
                data=select(L=L,channel=name,radius='exact',px=x,pz=z)
                line,marker={2:(':','o'),3:('--','s'),4:('-','^')}[L]
                plot(ax,data,'D_rel',c,ls=line,marker=marker,ms=3,mfc='white',lw=1.2)
        ax.set_ylim(top=1.4)
        peak= [Line2D([],[],c=c,label=f'({x:g}, {z:g})') for (x,z),c in zip(rates,COL)]
        ax.legend(handles=peak,loc='lower left',frameon=False)
    fig.suptitle('Exact recovery across lattice sizes',fontsize=14,fontweight='semibold')
    fig.supxlabel('L = 2   dotted circles      L = 3   dashed squares      L = 4   solid triangles',fontsize=9)
    save(fig,'exact_recovery')
    fig,axes=plt.subplots(1,3,figsize=(10.3,3.4),layout='constrained')
    for ax,(x,z),name in zip(axes,[pairs[0],pairs[2],(.02,.5)],['rotation','reset','reset']):
        L=4 if z==.5 else 3
        frame(ax,f'{name.capitalize()}  ·  ({x:g}, {z:g}), L = {L}','Weighted error')
        data=select(L=L,channel=name,radius='exact',px=x,pz=z)
        for k,c,lab,mark in zip(['E2','E2_pop','E2_coh'],COL,['Total $E_2$','Population term','Coherence term'],['o','s','^']):
            plot(ax,data,k,c,marker=mark,ms=4,label=lab,mfc='white',lw=1.4)
        ax.legend(frameon=False)
    fig.suptitle('Population and coherence contributions to the KMS error',fontsize=13,fontweight='semibold')
    save(fig,'quantum_sectors')
    m=read('buffer_marginals.csv')
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.45),layout='constrained')
    for ax,L,x,z in [(axes[0],3,.02,.02),(axes[1],4,.5,.02)]:
        frame(ax,f'Full trace distance  ·  L = {L}','Trace distance from target',False)
        for r,c in zip((['exact','1'] if L==3 else ['exact','1','2']),COL):
            for ch,style,mark in [('reset','-','o'),('identity','--','s')]:
                if ch=='identity' and r=='exact':
                    continue
                data=select(L=L,channel=ch,radius=r,px=x,pz=z)
                ax.plot([a['t'] for a in data],[a['D'] for a in data],style,c=c,marker=mark,
                        ms=3,mfc='white',label=('Exact' if r=='exact' else f'r = {r}') +' '+ ('reset' if ch=='reset' else 'drift'))
        ax.legend(frameon=False,title=f'$p_X,p_Z$ = {x:g}, {z:g}',title_fontsize=8)
        ax.set_ylim(-.015,.91)
    ax=axes[2]
    frame(ax,'Marginal lower bound  ·  L = 4','Stationary-input drift (lower bound)',False)
    for x,c in zip([.02,.109],COL):
        for r,style in [('1','-'),('2','--')]:
            data=subset(m,px=x,pz=x,edge=0,channel='identity',radius=r)
            ax.plot([a['t'] for a in data],[a['D_lower_bound'] for a in data],style,c=c,
                    marker='o',ms=3,label=f'p = {x:g}, r = {r}')
    ax.legend(frameon=True,facecolor='white',edgecolor='none',framealpha=.94)
    ax.set_ylim(-.015,.91)
    fig.suptitle('Recovery and stationary-input drift under a fixed buffer',fontsize=13,fontweight='semibold')
    save(fig,'buffered_recovery')
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.1),layout='constrained')
    for L,c in zip((2,3,4),COL):
        long=read(f'asymmetric_reset_L{L}.csv')
        plot(axes[0],long,'D',c,marker='o',ms=3,label=f'L = {L}')
        x=np.array([r['t'] for r in long])
        y=np.log([r['D'] for r in long])
        axes[1].plot((x[1:]+x[:-1])/2,-np.diff(y)/np.diff(x),c=c,marker='o',ms=3,label=f'L = {L}')
    axes[0].axhline(.01,color='0.6',lw=.8,linestyle='--')
    frame(axes[0],'Trace-distance tail','Trace distance from target',True,256)
    frame(axes[1],'Interval decay rates',r'$-\Delta\log D / \Delta t$',True,200)
    for ax in axes:
        ax.legend(frameon=False)
    fig.suptitle(r'Horizontal reset,  $p_X=0.02,\ p_Z=1/2$',fontsize=13,fontweight='semibold')
    save(fig,'asymmetric_reset')

if __name__=='__main__':
    main()
