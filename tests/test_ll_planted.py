"""Exhaustive finite-history checks of the planted drift and rotation observables."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from scripts.run_ll_planted import bounded_scores


def test_planted_auxiliary_distributions_and_upper_scores():
    # Two full raw bits, two heat-bath orbits. Bit 0 is the injected shift.
    # A two-clock marked history has symmetric clock-sequence probabilities.
    q=np.array([.57,.21,.13,.09])
    arrival=np.array([[.62,.38,.2,.8],[.73,.17,.27,.83]])
    x=np.arange(4)
    for f in range(2):assert_allclose(arrival[f]+arrival[f,x^(1<<f)],1.)
    end=np.zeros(4); shifted=np.zeros(4); hit_shift=np.zeros(4)
    histories=[[] for s in x]
    for s in x:
        for events in product(range(2),repeat=2):
            for marks in product(range(2),repeat=2):
                path=[s]
                for f,m in zip(events,marks):path.append(path[-1]^(m<<f))
                prob_f=.25*np.prod([arrival[f,a] for f,a in zip(events,path[1:])])
                prob_r=.25*np.prod([arrival[f,a] for f,a in zip(events,path)])
                z=path[-1]
                end[z]+=q[s]*prob_f
                shifted[z]+=q[s^1]*prob_f
                if 0 in events:hit_shift[z]+=q[s^1]*prob_f
                psi=0.
                if 0 in events:
                    prefix=events.index(0)
                    psi=np.prod([arrival[f,a^1]/arrival[f,a]
                                 for f,a in zip(events[:prefix],path[1:prefix+1])])
                # Reverse current state corresponds to a forward arrival. Repeated
                # core marks reset the suffix so only events before the first count.
                log_rev=0.;hit=False
                for f,a in zip(events[::-1],path[:0:-1]):
                    if f==0:hit=True; log_rev=0.
                    elif hit:log_rev+=np.log(arrival[f,a^1]/arrival[f,a])
                assert_allclose(psi,np.exp(log_rev) if hit else 0.)
                histories[z].append((prob_r,q[s]*prob_f/(q[z]*prob_r),psi))
    assert_allclose(end.sum(),1.);assert_allclose(shifted.sum(),1.)
    assert_allclose(hit_shift.sum(),.75)
    last=np.full(2,np.inf)
    for k in (1,2,3):
        score=np.zeros(2)
        for z,records in enumerate(histories):
            r,w,h=np.array(records).T
            inds=np.indices((len(w),)*k).reshape(k,-1)
            proposal=q[z]*np.prod(r[inds],axis=0)
            joint=proposal*np.mean(w[inds],axis=0)
            mapped=proposal*np.mean((w*h)[inds],axis=0)
            assert_allclose([proposal.sum(),joint.sum(),mapped.sum()],
                            [q[z],end[z],hit_shift[z]],atol=2e-14)
            score[0]+=np.sum(np.maximum(0.,joint-proposal))
            score[1]+=np.sum(np.maximum(0.,joint-mapped))
        assert np.all(score<=last+2e-14)
        assert score[0]>=np.abs(q-end).sum()/2-1e-13
        assert score[1]>=np.abs(shifted-end).sum()/2-1e-13
        last=score


def test_native_signed_prefix_matches_complete_recorded_marked_path():
    import ctypes as ct
    from src.ll_stationary import walk,walk_with_log_prefix,walk_with_prefix
    from src.dynamics import SectorModel
    from src.oracle import Lattice
    lat=Lattice(2)
    model=SectorModel(lat,.19,.22,1)
    core=0
    species=['X','Z']
    callback_type=ct.CFUNCTYPE(ct.c_double,ct.c_void_p,ct.c_int,ct.POINTER(ct.c_uint8))
    events=[[],[]]
    def keep(plan,e,arr):
        sp=plan-1
        vals=np.ctypeslib.as_array(arr,shape=(lat.N,))
        mask=int.from_bytes(np.packbits(vals,bitorder='little').tobytes(),'little')
        lab=lat.label(species[sp],mask)
        events[sp].append((e,lab))
        return model.conds[e][sp][lab]
    fn=callback_type(keep)
    handles=[ct.c_void_p(1),ct.c_void_p(2)]
    rng=np.random.default_rng(8)
    seen=[]
    for seed in range(10):
        initial=(rng.random((2,lat.N))<.22).astype(np.uint8)
        for t in (0.,.65,4.):
            events[0].clear();events[1].clear()
            states,ratio=walk(fn,handles,lat.L,[t],seed,initial)
            fwd=rev=0.
            for sp,marked in enumerate(events):
                labels=[s for e,s in marked]
                vals=states[0,sp]
                mask=int.from_bytes(np.packbits(vals,bitorder='little').tobytes(),'little')
                labels.append(lat.label(species[sp],mask))
                hit=False
                shift=lat.columns[species[sp]][core]
                for j,(e,s) in enumerate(marked):
                    if e==core:
                        hit=True
                        if sp==0:seen.append(seed)
                        continue
                    a=model.conds[e][sp]
                    if not hit:fwd+=np.log(a[labels[j+1]^shift]/a[labels[j+1]])
                w=0.;hit=False
                for e,s in marked:
                    if e==core:hit=True;w=0.
                    elif hit:
                        a=model.conds[e][sp]
                        w+=np.log(a[s^shift]/a[s])
                rev+=w
            for reverse,expect in [(False,fwd),(True,rev)]:
                state,lr,prefix=walk_with_log_prefix(fn,handles,lat.L,[t],seed,initial,
                                                     1,core,reverse=reverse)
                assert_allclose(state,states);assert_allclose(lr,ratio)
                assert_allclose(prefix[0],expect if hit else -np.inf,atol=2e-11)
            _,_,loss=walk_with_prefix(fn,handles,lat.L,[t],seed,initial,1,core)
            assert_allclose(loss[0],max(0.,1.-np.exp(fwd)) if hit else 0.,atol=2e-11)
    assert len(seen)>8


def test_deficit_scores_are_conservative_for_unresolved_masses():
    rng=np.random.default_rng(691)
    for _ in range(50):
        size=7
        weights=rng.normal(size=size)
        psi=np.where(rng.random(size)<.2,-np.inf,rng.normal(size=size))
        end=rng.normal()
        scores=bounded_scores(weights,psi,end)
        for missing in ([1,2],np.arange(size)):
            w=weights.copy()
            w[missing]=np.nan
            assert np.all(np.array(bounded_scores(w,psi,end))>=np.array(scores)-1e-14)
        assert np.all(np.array(bounded_scores(weights,psi,np.nan))>=np.array(scores)-1e-14)


def test_initial_rotation_scale_with_local_trace_measurement():
    from src.oracle import Lattice,table
    lat=Lattice(3);p=.02
    marg=[]
    for sp in ('X','Z'):
        q=table(lat,sp,p)
        shifted=q[np.arange(len(q))^lat.columns[sp][0]]
        marg.append((q,shifted))
    a=(1-2*p)**4;b=(1-2*p)**6
    local=np.array([1+2*a+b,1-b,1-b,1-2*a+b])/4
    before=np.outer(local,local)
    measured=np.abs(before-before[::-1,::-1]).sum()/2
    qx,qhx=marg[0];qz,qhz=marg[1]
    q=np.outer(qz,qx);qh=np.outer(qhz,qhx)
    exact=np.abs(q-qh).sum()/2
    assert_allclose(measured/np.sqrt(2),.6658142355983412)
    assert measured<=exact<=1-2*p+2e-14


def test_planted_density_and_shifted_submeasure_on_every_two_torus_endpoint():
    from src.dynamics import SectorModel
    from src.oracle import Lattice
    lat=Lattice(2)
    model=SectorModel(lat,.17,.21,1)
    q=model.q;z=np.arange(len(q));n=model.n
    shifts={f:[0,lat.columns['X'][f],n*lat.columns['Z'][f],
               lat.columns['X'][f]^int(n*lat.columns['Z'][f])]
            for f in (0,1,2)}
    h=shifts[0][-1]
    def arrival(f,s):
        a,b=model.conds[f]
        return a[s%n]*b[s//n]
    def update(f,mass):
        return arrival(f,z)*sum(mass[z^a] for a in shifts[f])
    schedules=[(1,2),(2,1),(1,0),(0,1)]
    exact=np.zeros_like(q)
    shifted=np.zeros_like(q)
    hit_shift=np.zeros_like(q)
    records=[]
    for f,g in schedules:
        exact+=update(g,update(f,q))/4
        translated=update(g,update(f,q[z^h]))/4
        shifted+=translated
        if 0 in (f,g):hit_shift+=translated
        for a,b in product(shifts[f],shifts[g]):
            v=z^b;u=v^a
            r=arrival(g,v)*arrival(f,u)/4
            w=q[u]*arrival(f,v)*arrival(g,z)/(4*r*q)
            psi=np.zeros_like(q)
            if f==0: psi[:]=1.
            elif g==0: psi=arrival(f,v^h)/arrival(f,v)
            records.append((r,w,psi))
    r,w,p=np.array(records).transpose(1,2,0)
    assert_allclose(r.sum(axis=1),1.,atol=4e-14)
    a=q[:,None,None]*r[:,:,None]*r[:,None,:]
    b=.5*a*(w[:,:,None]+w[:,None,:])
    wp=w*p
    c=.5*a*(wp[:,:,None]+wp[:,None,:])
    for actual,reference in [(a,q),(b,exact),(c,hit_shift)]:
        assert_allclose(actual.sum(axis=(1,2)),reference,atol=2e-15)
    assert np.maximum(b-a,0.).sum() >= .5*abs(exact-q).sum()-1e-13
    assert np.maximum(b-c,0.).sum() >= .5*abs(exact-shifted).sum()-1e-13
