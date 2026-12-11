"""Sample the matched diagonal histories. Raw files are optional, regenerated exactly from seeds."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from src.oracle import Lattice
from src.coupling import initial_pairs, sample, upper_confidence


def case_name(L,p,r):
    return f"L{L}_p{p:g}_r{r}"


def group(job):
    cfg, L, p, raw = job
    n=cfg["samples"]
    lat=Lattice(L)
    seed=cfg["seed"]+L*100000+round(p*1000)*100
    t0=perf_counter()
    start=initial_pairs(lat,p,n,seed)
    setup=perf_counter()-t0
    total=len(cfg["radii"])*len(cfg["sizes"])*len(cfg["rates"])*len(cfg["times"])
    rows=[]
    for r in cfg["radii"]:
        begin=perf_counter()
        v=sample(lat,p,r,n,cfg["times"],seed+r,initial=start)
        elapsed=perf_counter()-begin
        if raw:
            path=Path(raw)/(case_name(L,p,r)+".npz")
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f,**v)
            path.with_suffix(".tmp").replace(path)
        for t,k in zip(cfg["times"],v["alive"].sum(axis=0)):
            q=cfg["mixture"]
            rows.append((L,p,r,t,n,int(k),q*k/n,q*upper_confidence(k,n,cfg["alpha"]),
                         q*upper_confidence(k,n,cfg["alpha"]/total),setup,elapsed,seed,seed+r))
        print(case_name(L,p,r),round(elapsed,2),v["alive"].sum(axis=0).tolist(),flush=True)
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="configs/coupling.json")
    ap.add_argument("--out",default="data/coupling.csv")
    ap.add_argument("--raw",help="directory for optional paired-state NPZ arrays")
    a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    if a.raw: Path(a.raw).mkdir(parents=True,exist_ok=True)
    jobs=[(cfg,L,p,a.raw) for L in cfg["sizes"] for p in cfg["rates"]]
    with ProcessPoolExecutor(cfg["workers"]) as pool,open(a.out,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow("L p radius time n unmerged upper_est upper_pointwise95 upper_simultaneous95 init_seconds radius_seconds initial_seed path_seed".split())
        for rows in pool.map(group,jobs):
            w.writerows(rows)
            f.flush()


if __name__=="__main__":
    main()
