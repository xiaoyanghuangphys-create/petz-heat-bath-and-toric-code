"""Direct MC of the exact full t=0 trace distance for the bit-flip experiment."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from src.pfaffian import log_probability


def run(config, output):
    cfg=json.loads(Path(config).read_text())
    rng=np.random.default_rng(cfg["seed"])
    rows=[]
    for L in cfg["sizes"]:
        for p in cfg["rates"]:
            vals=[]
            for _ in range(cfg["initial_samples"]):
                e=rng.random(2*L*L)<p
                a=log_probability(L,"X",e,p)
                e[0]^=1
                b=log_probability(L,"X",e,p)
                vals.append(cfg["bitflip"]*np.tanh(abs(a-b)/2))
            se=np.std(vals,ddof=1)/np.sqrt(len(vals))
            rows.append(dict(L=L,p=p,n=len(vals),D=np.mean(vals),se=se))
            print(rows[-1],flush=True)
            with open(output,"w",newline="") as f:
                w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/observed.json")
    parser.add_argument("--output",default="data/observed_initial.csv")
    args=parser.parse_args()
    run(args.config,args.output)
