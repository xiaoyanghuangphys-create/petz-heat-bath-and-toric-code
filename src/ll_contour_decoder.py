"""Minimum-weight toric chain correction from a measured syndrome and logical parity."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix


def _perfect_pairs(weights):
    """Solve symmetric minimum-weight perfect matching with integer Manhattan costs."""
    n = len(weights)
    if n == 0:
        return []
    if n % 2:
        raise ValueError('syndrome must have an even number of defects')
    # A perfect pairing induces an assignment of twice its cost. An even cycle
    # in an optimal assignment gives two alternating pairings. Taking the
    # cheaper one on each cycle attains the relaxation whenever all are even.
    assignment = weights.copy()
    np.fill_diagonal(assignment, np.max(weights)*n + 1)
    successor = linear_sum_assignment(assignment)[1]
    visited = np.zeros(n, dtype=bool)
    pairs = []
    for i in range(n):
        if visited[i]:
            continue
        cycle = []
        j = i
        while not visited[j]:
            visited[j] = True
            cycle.append(j)
            j = successor[j]
        if len(cycle) % 2:
            break
        first = list(zip(cycle[::2], cycle[1::2]))
        second = list(zip(cycle[1::2], cycle[2::2]+[cycle[0]]))
        pairs.extend(min((first, second), key=lambda matching: sum(weights[a,b] for a,b in matching)))
    else:
        return pairs

    # Prune only edges whose use would exceed the cost of a known feasible
    # pairing even if all remaining vertices used their nearest incident edge.
    a, b = np.triu_indices(n, 1)
    costs = weights[a,b]
    available = np.ones(n, dtype=bool)
    feasible = 0
    for k in np.argsort(costs, kind='stable'):
        i, j = a[k], b[k]
        if available[i] and available[j]:
            available[[i,j]] = False
            feasible += costs[k]
    nearest = assignment.min(axis=0)
    keep = 2*costs + nearest.sum() - nearest[a] - nearest[b] <= 2*feasible
    a, b, costs = a[keep], b[keep], costs[keep]
    edges = np.arange(len(a))
    incidence = coo_matrix((np.ones(2*len(edges)), (np.r_[a,b], np.tile(edges,2))),
                           shape=(n,len(edges))).tocsc()
    result = milp(costs, integrality=np.ones(len(edges)), bounds=Bounds(0,1),
                  constraints=LinearConstraint(incidence,1,1), options={'mip_rel_gap':0.})
    if not result.success:
        raise ArithmeticError('minimum-weight matching did not converge')
    chosen = result.x > .5
    if not np.all(incidence @ chosen == 1):
        raise ArithmeticError('matching omitted a syndrome defect')
    return list(zip(a[chosen], b[chosen]))


def parity_and_weight(defects, raw_parity, L, cut, details=False):
    """Return residual parity and minimum length. Equal seam distances avoid the cut."""
    y, x = np.divmod(np.asarray(defects, dtype=int), L)
    x = (x - cut) % L
    dx = np.abs(x[:,None] - x[None,:])
    dy = np.abs(y[:,None] - y[None,:])
    distance = np.minimum(dx,L-dx) + np.minimum(dy,L-dy)
    result = int(raw_parity)
    weight = 0
    longest = 0
    for i, j in _perfect_pairs(distance):
        result ^= int(2*dx[i,j] > L)
        weight += distance[i,j]
        longest = max(longest, distance[i,j])
    if details:
        return result, int(weight), int(longest)
    return result, int(weight)


def measure(packed, L, details=False):
    """Paired residual logical bits for little-endian X/Z physical representatives."""
    values = np.asarray(packed)
    if values.shape[-2:] != (2,(2*L*L+7)//8):
        raise ValueError('expected two packed physical representatives')
    states = np.unpackbits(values, axis=-1, count=2*L*L, bitorder='little').reshape(-1,2,L,L,2)
    out = np.empty((len(states),2,3), dtype=int)
    for a in range(2):
        h, v = states[:,a,:,:,0], states[:,a,:,:,1]
        if a == 0:  # dual faces and vertical primal Z loop, cut between columns L-1 and 0
            checks = h ^ v ^ np.roll(h,-1,axis=1) ^ np.roll(v,-1,axis=2)
            raw = np.bitwise_xor.reduce(v[:,:,0], axis=1)
        else:  # primal stars and vertical dual X loop, cut between columns 0 and 1
            checks = h ^ v ^ np.roll(h,1,axis=2) ^ np.roll(v,1,axis=1)
            raw = np.bitwise_xor.reduce(h[:,:,0], axis=1)
        for j in range(len(states)):
            out[j,a] = parity_and_weight(np.flatnonzero(checks[j]),raw[j],L,a,details=True)
    if details:
        return out.reshape(values.shape[:-2] + (2,3))
    return out[:,:,0].reshape(values.shape[:-2] + (2,)).astype(np.uint8)


def canonical_representative(rep, L, species):
    """One sparse physical chain fixed entirely by the checks and measured parity."""
    state=np.asarray(rep,dtype=np.uint8).reshape(L,L,2)
    h,v=state[:,:,0],state[:,:,1]
    if species=='X':
        checks=h ^ v ^ np.roll(h,-1,axis=0) ^ np.roll(v,-1,axis=1)
        cut=0; winding_dir=1
    elif species=='Z':
        checks=h ^ v ^ np.roll(h,1,axis=1) ^ np.roll(v,1,axis=0)
        cut=1; winding_dir=0
    else:
        raise ValueError('invalid species')
    parity=np.bitwise_xor.reduce(state[:,0,winding_dir])
    ys,xs=np.nonzero(checks)
    coords=(xs-cut)%L
    dx=np.abs(coords[:,None]-coords[None,:]);dy=np.abs(ys[:,None]-ys[None,:])
    pairs=_perfect_pairs(np.minimum(dx,L-dx)+np.minimum(dy,L-dy))
    result=np.zeros_like(state)
    def steps(delta):
        if 2*abs(delta)>L:
            delta+=-L if delta>0 else L
        return (1 if delta>0 else -1),abs(delta)
    for i,j in pairs:
        x=xs[i];y=ys[i]
        sx,nx=steps(coords[j]-coords[i]);sy,ny=steps(ys[j]-ys[i])
        for _ in range(nx):
            if species=='Z':result[y,(x-(sx<0))%L,0]^=1
            else:result[y,(x+(sx>0))%L,1]^=1
            x=(x+sx)%L
        for _ in range(ny):
            if species=='Z':result[(y-(sy<0))%L,x,1]^=1
            else:result[(y+(sy>0))%L,x,0]^=1
            y=(y+sy)%L
    if parity!=np.bitwise_xor.reduce(result[:,0,winding_dir]):
        result[0,:,winding_dir]^=1
    return result.reshape(-1)
