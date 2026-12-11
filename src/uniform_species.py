"""Full single-edge quantum dynamics with one uniform noise species."""
import numpy as np
from scipy import sparse

from .dynamics import Basis, ball, disturbance, parity, uniformize, vector_sign
from .oracle import table


class UniformSpeciesModel:
    """Restrict each offset to its single Fourier character on the uniform axis.

    Store v_h(w) = n rho_h(u=0,w), with rho_h(u,w) = chi_h(u) v_h(w)/n.
    Here w is the remaining species label and n=2^m.
    """
    def __init__(self, lat, px, pz, edge, radius=None):
        self.lat, self.edge, self.radius = lat, edge, radius
        self.m, self.n = lat.m, 1 << lat.m
        self.i = np.arange(self.n)
        if px == .5:
            self.uniform, self.other, p = "X","Z",pz
        elif pz == .5:
            self.uniform, self.other, p = "Z","X",px
        else:
            raise ValueError("one exactly uniform noise species is required")
        b = Basis(lat)
        self.basis = b
        self.terms = {a:b.pauli(edge,a) for a in ("I","X","Y","Z")}
        self.characters = {h:self.split(mask)[0] for h,mask,_ in self.terms.values()}
        self.shifts = [self.terms[a][0] for a in ("I","X","Z","Y")]
        self.q = table(lat,self.other,p)
        self.cond = []
        for e,shift in enumerate(lat.columns[self.other]):
            weight = self.q if radius is None else table(lat,self.other,p,ball(lat,e,radius))
            self.cond.append(weight/(weight+weight[self.i ^ shift]))
        self._matrices = {}

    def split(self, s):
        x,z = s % self.n, s // self.n
        return (x,z) if self.uniform == "X" else (z,x)

    def initial(self, name):
        rho = {}
        for kraus in disturbance(name):
            for p,ap in kraus.items():
                for r,ar in kraus.items():
                    a,sa,ca = self.terms[p]
                    b,sb,cb = self.terms[r]
                    h = a ^ b
                    u,w = self.split(a)
                    su,sw = self.split(sa ^ sb)
                    assert su == self.characters[h]
                    amp = (ap*ca)*np.conj(ar*cb) * (-1)**parity(su & u)
                    term = amp * vector_sign(self.i ^ w,sw)*self.q[self.i ^ w]
                    rho[h] = rho.get(h,0.) + term
        return {h:np.real_if_close(v) for h,v in rho.items()}

    def jump(self, h):
        if h not in self._matrices:
            _,hw = self.split(h)
            J = sparse.csr_matrix((self.n,self.n))
            diag = np.zeros(self.n)
            for e,cond in enumerate(self.cond):
                su = self.basis.pauli(e,self.uniform)[1]
                shift = self.lat.columns[self.uniform][e]
                if parity((su & h)) != parity(self.characters[h] & shift):
                    continue
                sw = self.basis.pauli(e,self.other)[1]
                w = self.lat.columns[self.other][e]
                f = np.sqrt(cond*cond[self.i ^ hw])/self.lat.N
                diag += f
                J += sparse.csr_matrix(((-1)**parity(sw & h)*f,(self.i,self.i ^ w)),
                                       shape=J.shape)
            self._matrices[h] = (J+sparse.diags(diag)).tocsr()
        return self._matrices[h].dot

    def evolution(self, rho, times):
        v = {h:a.copy() for h,a in rho.items()}
        if self.radius is None:
            v[0] -= self.q
        prev=0
        for t in times:
            v = {h:uniformize(self.jump(h),a,(t-prev)*self.lat.N) for h,a in v.items()}
            prev=t
            out=dict(v)
            if self.radius is None:
                out[0] = out[0]+self.q
            yield out

    def metrics(self, rho):
        d=dict(rho)
        d[0] = d[0]-self.q
        pop=np.sum(abs(d[0])**2/self.q)
        coh=sum(np.sum(abs(v)**2/np.sqrt(self.q*self.q[self.i ^ self.split(h)[1]]))
                for h,v in d.items() if h)
        wshift=self.lat.columns[self.other][self.edge]
        w0=self.i[self.i < (self.i ^ wshift)]
        blocks=np.zeros((len(w0),4,4),dtype=np.result_type(*d.values()))
        for i,a in enumerate(self.shifts):
            u,w=self.split(a)
            for j,b in enumerate(self.shifts):
                h=a ^ b
                if h in d:
                    blocks[:,i,j]=(-1)**parity(self.characters[h]&u)*d[h][w0 ^ w]
        return dict(D=abs(np.linalg.eigvalsh(blocks)).sum()/4, E2=np.sqrt(pop+coh),
                    E2_pop=np.sqrt(pop),E2_coh=np.sqrt(coh))
