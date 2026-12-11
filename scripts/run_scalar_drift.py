"""Held-out reverse history witnesses and upper distances for the same global drift."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from src.buffer_oracle import BufferOracle
from src.scalar_drift import native, scores, intervals
from src.oracle import Lattice


def job(args):
    L,p,r,n,k,t,seed=args
    rng=np.random.default_rng(seed)
    start=perf_counter()
    lat=Lattice(L)
    x,z=[BufferOracle(lat,s,p,r) for s in ("X","Z")]
    fn=native()
    logs=np.empty(k)
    levels=[4,k//2,k]
    samples=np.empty((n,len(levels),2))
    failed=0
    for i in range(n):
        if fn(x.ptr,z.ptr,L,p,t,k,int(rng.integers(2**63)),logs):
            samples[i]=[-1.,1.]
            failed+=1
        else:
            samples[i]=[scores(logs[:level]) for level in levels]
    summary=[[L,p,r,t,n,level,seed,*intervals(samples[:,j,:]),failed,perf_counter()-start]
             for j,level in enumerate(levels)]
    raw=[[L,p,r,t,i,level,*samples[i,j]] for i in range(n) for j,level in enumerate(levels)]
    return summary,raw


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/scalar_drift.json")
    parser.add_argument("--out",default="data/scalar_drift")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    jobs=[]
    expected={}
    for i,(L,p,r,n,k) in enumerate(cfg["jobs"]):
        for t in cfg["times"]:
            base=cfg["seed"]+10000*i+int(t)
            chunk=cfg.get("chunk_size",n)
            expected[L,p,r,t]=n
            for start in range(0,n,chunk):
                jobs.append((L,p,r,min(chunk,n-start),k,t,base+10000000*start))
    parts={}
    summaries={}
    with ProcessPoolExecutor(cfg["workers"]) as pool,open(args.out+".csv","w") as f,gzip.open(args.out+"_raw.csv.gz","wt") as g:
        sw,rw=csv.writer(f),csv.writer(g)
        sw.writerow("L p radius time n histories seed lower_mean upper_mean lower_se upper_se finite_lower95 finite_upper95 failures seconds".split())
        row_fields="L p radius time sample histories lower upper".split()
        if "chunk_size" in cfg:
            row_fields+=["chunk_seed","chunk_sample"]
        rw.writerow(row_fields)
        for task in as_completed([pool.submit(job,j) for j in jobs]):
            summary,raw=task.result()
            L,p,r,t=summary[-1][:4]
            key=L,p,r,t
            prev=parts.setdefault(key,[])
            prev_n=sum(z[-1][4] for z in summaries.get(key,[]))
            # Each chunk carries an independent deterministic seed.
            for row in raw: row[4]+=prev_n
            if "chunk_size" in cfg:
                rw.writerows([*row,summary[-1][6],row[4]-prev_n] for row in raw)
            else:
                rw.writerows(raw)
            g.flush()
            prev.extend(raw)
            summaries.setdefault(key,[]).append(summary)
            if prev_n+summary[-1][4]==expected[key]:
                for j,template in enumerate(summary):
                    v=np.array([row[-2:] for row in prev if row[5]==template[5]])
                    merged=list(template)
                    merged[4]=len(v)
                    merged[6]=min(x[j][6] for x in summaries[key])
                    merged[7:13]=intervals(v)
                    merged[13]=sum(x[j][13] for x in summaries[key])
                    merged[14]=sum(x[j][14] for x in summaries[key])
                    sw.writerow(merged)
                f.flush()
                print("completed",merged,flush=True)


if __name__=="__main__":main()
