"""Independent checks of the logical and counting steps in the limiting drift bound."""
from fractions import Fraction

from scripts.ll_contour import odd_winding_walks, failure_bound, erased_logical
from src.oracle import Lattice, table
from src.dynamics import ball


def test_nonbacktracking_winding_counts():
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    walks = [(0, 0, None)]
    counts = []
    L = 4
    for length in range(1, 9):
        walks = [(x+dx, y+dy, (dx, dy)) for x, y, previous in walks
                 for dx, dy in directions if previous != (-dx, -dy)]
        counts.append(sum(x % (2*L) == L and y % L == 0 for x, y, _ in walks))
    assert counts == list(odd_winding_walks(L, 8))
    assert counts[L-1] == 2


def test_exterior_erases_parity_and_conditional_is_invariant():
    lat = Lattice(3)
    logical = 1 << (lat.m-1)
    for species in ('X', 'Z'):
        for axis in (0, 1):
            patch = set(ball(lat, axis, 0))
            assert erased_logical(lat, species, patch)
            assert not erased_logical(lat, species, set(range(lat.N)))
            q = table(lat, species, .02, patch)
            h = lat.columns[species][axis]
            for s in range(len(q)):
                keep = q[s]/(q[s]+q[s^h])
                partner = q[s^logical]/(q[s^logical]+q[s^logical^h])
                assert abs(keep-partner) < 1e-13


def test_contour_bound_dominates_exact_physical_decoder_failure():
    lat = Lattice(2)
    # Enumerate physical chains. Decode each syndrome with a minimum-weight chain.
    errors = [(lat.label('Z', mask), bin(mask).count('1')) for mask in range(1 << lat.N)]
    logical = 1 << (lat.m - 1)
    best = {}
    for s, weight in errors:
        syndrome = s % logical
        best[syndrome] = min((weight, s // logical), best.get(syndrome, (lat.N+1, 0)))
    error = sum(Fraction(49**(lat.N-w), 50**lat.N) for s, w in errors
                if best[s % logical][1] != s // logical)
    assert error <= failure_bound(lat.L, cutoff=lat.L**2)


def test_minimum_matching_odd_cycles_and_torus_costs():
    from functools import lru_cache
    import numpy as np
    from src.ll_contour_decoder import _perfect_pairs
    rng = np.random.default_rng(9701)
    separate = np.full((6,6),10)
    separate[:3,:3] = separate[3:,3:] = 1
    np.fill_diagonal(separate,0)
    cases = [separate]
    for n in (2,4,6,8,12):
        x = rng.choice(256,n,replace=False)
        dy,dx = (np.abs(a[:,None]-a[None,:]) for a in np.divmod(x,16))
        cases.append(np.minimum(dx,16-dx)+np.minimum(dy,16-dy))
    for costs in cases:
        @lru_cache(None)
        def brute(left):
            if not left:
                return 0
            return min(costs[left[0],left[i]] + brute(left[1:i]+left[i+1:]) for i in range(1,len(left)))
        pairs = _perfect_pairs(costs)
        assert sorted(x for pair in pairs for x in pair) == list(range(len(costs)))
        assert sum(costs[i,j] for i,j in pairs) == brute(tuple(range(len(costs))))


def test_minimum_decoder_reads_complete_logical_label():
    import numpy as np
    from src.ll_contour_decoder import measure
    L=6
    lat=Lattice(L)
    single=np.zeros((lat.N,2,lat.N),dtype=np.uint8)
    for e in range(lat.N):single[e,:,e]=1
    bits=measure(np.packbits(single,axis=-1,bitorder='little'),L)
    assert not np.any(bits)  # includes a single fault crossing either species' cut
    for sp,species in enumerate(('X','Z')):
        pure_shift=lat.representative(species,1 << (lat.m-1))
        shift=np.array([pure_shift >> e & 1 for e in range(lat.N)],dtype=np.uint8)
        flipped=single.copy();flipped[:,sp]^=shift
        changed=measure(np.packbits(flipped,axis=-1,bitorder='little'),L)
        assert np.all(changed[:,sp]==1)
        assert np.all(changed[:,1-sp]==0)


def test_isolated_syndrome_shell():
    import numpy as np
    from scripts.ll_contour_geometry import isolated_events
    # A straight primal error segment has exactly two star defects four steps apart.
    lat=Lattice(10)
    rep=np.zeros((2,lat.N),dtype=np.uint8)
    for x in range(4):rep[1,lat.edge(x,0,0)]=1
    packed=np.packbits(rep,axis=-1,bitorder='little')
    np.testing.assert_array_equal(isolated_events(packed,lat.L), [True,True,False,False])


def test_core_prefix_weight_by_enumerating_every_marked_history():
    import itertools
    import numpy as np
    from src.dynamics import SectorModel
    lat = Lattice(2)
    model = SectorModel(lat,.2,.2,1)
    q = model.q
    x = np.arange(len(q))
    n = lat.m
    labels = {e: [0,lat.columns['X'][e],lat.columns['Z'][e]<<n,
                  lat.columns['X'][e] ^ (lat.columns['Z'][e]<<n)]
              for e in range(lat.N)}
    core = labels[0][3]
    schedule = (1,2,0,3)
    def arrival(f,s):
        cx,cz = model.conds[f]
        return cx[s % (1 << n)] * cz[s >> n]
    def forward(law):
        for f in schedule:
            law = arrival(f,x)*sum(law[x^h] for h in labels[f])
        return law
    base_end, shifted_end = np.zeros_like(q),np.zeros_like(q)
    loss = 0.
    for marks in itertools.product(range(4),repeat=len(schedule)):
        s = x.copy(); base = q.copy(); shifted = q.copy()
        prefix_log = np.zeros(len(q)); before = True
        for f,mark in zip(schedule,marks):
            s ^= labels[f][mark]
            if f == 0:before = False
            a = arrival(f,s)
            b = arrival(f,s ^ (core if before else 0))
            if before:prefix_log += np.log(b/a)
            base *= a; shifted *= b
        np.testing.assert_allclose(base*np.exp(prefix_log),shifted,atol=1e-15)
        base_end[s] += base; shifted_end[s] += shifted
        loss += (base * np.maximum(0.,-np.expm1(prefix_log))).sum()
    np.testing.assert_allclose(base_end,forward(q),atol=1e-14)
    np.testing.assert_allclose(shifted_end,forward(q[x^core]),atol=1e-14)
    assert .5*abs(base_end-shifted_end).sum() <= loss + 1e-12
    assert loss > .01


def test_prefix_keeps_stationary_walk_and_rng_identical():
    import ctypes as ct
    import numpy as np
    from src.ll_stationary import native, walk, walk_with_prefix
    from src.buffer_oracle import BufferOracle
    lat = Lattice(3)
    rng = np.random.default_rng(414)
    initial = (rng.random((2,lat.N))<.2).astype(np.uint8)
    times = [0., .25, 1., 3., 8.]
    keep = ct.cast(native().short_patch_keep,ct.c_void_p)
    pool = [BufferOracle(lat,sp,.2,1) for sp in ('X','Z')]
    plans = [o.ptr for o in pool]
    losses=[]
    for seed in range(16):
        baseline, ratio = walk(keep,plans,lat.L,times,seed,initial)
        state, same, score = walk_with_prefix(keep,plans,lat.L,times,seed,initial,1)
        np.testing.assert_array_equal(baseline,state)
        np.testing.assert_array_equal(ratio,same)
        assert np.all((score>=0)&(score<=1)) and score[0]==0
        # Before the first core event the recorded loss is zero. After it the
        # common continuation leaves the recorded prefix ratio fixed forever.
        nonzero = np.flatnonzero(score)
        if len(nonzero):np.testing.assert_array_equal(score[nonzero[0]:],score[nonzero[0]])
        losses.extend(score)
    assert max(losses) > .01


def test_canonical_score_representative_depends_only_on_the_measured_label():
    import numpy as np
    from src.ll_contour_decoder import canonical_representative
    rng=np.random.default_rng(479502)
    for L in (4,6,7):
        lat=Lattice(L)
        for sp in ('X','Z'):
            for _ in range(16):
                original=(rng.random(lat.N)<.2).astype(np.uint8)
                mask=lambda x:int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
                label=lat.label(sp,mask(original))
                alternate=lat.representative(sp,label)
                other=np.array([alternate >> e & 1 for e in range(lat.N)],dtype=np.uint8)
                a=canonical_representative(original,L,sp)
                b=canonical_representative(other,L,sp)
                assert label==lat.label(sp,mask(a))
                np.testing.assert_array_equal(a,b)
