"""Independent scalar Pfaffian checks of low-rank orbit odds on each new radius."""
import csv
import time

import numpy as np
from scipy.special import expit
from src.dynamics import ball
from src.large_kl import AllEdgeTarget,StaticPatch
from src.oracle import Lattice
from src.pfaffian import log_probability


def main():
    seed=183661
    rng=np.random.default_rng(seed)
    p=.02
    with open('data/large_kl_validation.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow("L p radius species sample edge seed full_keep_error patch_keep_error full_logq_error seconds".split())
        for L in (20,32):
            target=AllEdgeTarget(L,p)
            lat=Lattice(L)
            for r in ((5,) if L==20 else (5,6,7,8)):
                for sp in ('X','Z'):
                    local=StaticPatch(L,r,p,sp)
                    for i in range(4):
                        tic=time.perf_counter()
                        b=rng.random(lat.N)<p
                        e=rng.integers(lat.N) if i%2 else (0 if i==0 else lat.N-1)
                        mate=b.copy();mate[e]^=1
                        patch_rates=np.full(lat.N,.5);patch_rates[list(ball(lat,e,r))]=p
                        q=log_probability(L,sp,b,p)
                        fkeep=expit(q-log_probability(L,sp,mate,p))
                        pkeep=expit(log_probability(L,sp,b,patch_rates)-log_probability(L,sp,mate,patch_rates))
                        errors=np.abs([target.keep(b,sp)[e]-fkeep,local.all_keeps(b)[e]-pkeep,target.logq(b,sp)-q])
                        if max(errors)>1e-8:raise ArithmeticError((L,r,sp,errors))
                        w.writerow([L,p,r,sp,i,e,seed,*errors,time.perf_counter()-tic])
                    f.flush()


if __name__=="__main__":main()
