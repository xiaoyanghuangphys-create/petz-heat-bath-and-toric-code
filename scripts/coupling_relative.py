"""Relative global disturbance upper envelopes from initially unmatched paired paths."""
import csv
from math import exp, sqrt
from pathlib import Path
from src.coupling import upper_confidence


def main():
    output=[]
    for ch,file in (("bitflip","coupling"),("rotation","coupling_rotation")):
        with Path("data",file+".csv").open() as f:
            rows=list(csv.DictReader(f))
        zeros={}
        for v in rows:
            key=(v['L'],v['p'],v['radius'])
            if float(v['time'])==0:
                zeros[key]=int(v['unmerged'] if ch=="bitflip" else v['initial_unmerged'])
        for v in rows:
            k0=zeros[v['L'],v['p'],v['radius']]
            k=int(v['unmerged'] if ch=="bitflip" else v['unmerged_xy'])
            t=float(v["time"])
            def convert(value):
                if t==0: return 1.
                return value if ch=="bitflip" else min(1.,(value+exp(-t))/sqrt(2))
            p=k/k0 if k0 else 1.
            u=upper_confidence(k,k0,.05/len(rows)) if k0 else 1.
            output.append([ch,v['L'],v['p'],v['radius'],t,k,k0,convert(p),convert(u)])
    with open("data/coupling_relative.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow("channel L p radius time survivors initially_distinct relative_upper_est relative_upper_simultaneous95".split())
        w.writerows(output)


if __name__=="__main__":
    main()
