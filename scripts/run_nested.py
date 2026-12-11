"""Measure upward bias of nested orbit-block trace norms vs inner sample count."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.dynamics import SectorModel
from src.oracle import Lattice
from src.sampling import Bath, LocalChannel, nested_trace


def run(config):
    cfg = json.loads(Path(config).read_text())
    rows = []
    start = time.monotonic()
    for plan,seed in zip(cfg["plans"],np.random.SeedSequence(cfg["seed"]).spawn(len(cfg["plans"]))):
        lat = Lattice(plan["L"])
        px,pz = plan["noise"]
        r,t,n,counts,ch = [plan[k] for k in ("radius","t","n","inner","channel")]
        model = Bath(lat,px,pz,r)
        source = LocalChannel.on_edge(model,0,ch)
        obs,v = nested_trace(model,source,0,seed,n,counts,t)
        ref = None
        if lat.L<=2:
            ref = SectorModel(lat,px,pz,r)
            ref = float(ref.metrics(ref.evolve(ref.initial(0,ch),t),0)["D"])
        for k in counts:
            mean,se = obs[k].mean(),obs[k].std(ddof=1)/np.sqrt(n)
            diff = obs[k]-obs[max(counts)]
            # Half the trace norm is bounded by sqrt(b)/2 times the
            # Frobenius norm. Here b=4. E||entry noise||_F^2 is estimated
            # by the sum of within-orbit entry variances, including mirrors.
            rows.append(dict(L=lat.L,px=px,pz=pz,radius=r if r is not None else "exact",
                             channel=ch,t=t,n_outer=n,n_inner=k,mean=mean,se=se,
                             lo95=mean-1.96*se,hi95=mean+1.96*se,
                             deterministic=ref, observed_bias=(mean-ref) if ref is not None else "",
                             paired_diff_to_largest=diff.mean(),
                             paired_diff_se=diff.std(ddof=1)/np.sqrt(n),
                             mean_conditional_frobenius_variance=v[k].mean(),
                             conditional_frobenius_variance_se=v[k].std(ddof=1)/np.sqrt(n)))
        print(lat.L,r,ch,t,[(k,round(obs[k].mean(),4)) for k in counts],flush=True)
    with open("data/nested_trace.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    Path("data/nested_trace.json").write_text(json.dumps(dict(seed=cfg["seed"],config=config,
        elapsed_seconds=time.monotonic()-start,python=platform.python_version(),numpy=np.__version__),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    run(p.parse_args().config)
