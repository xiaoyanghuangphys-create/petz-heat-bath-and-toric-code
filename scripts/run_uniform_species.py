"""Full coherent-sector validation above the dense label-space size limit."""
import argparse
import csv
import json
from pathlib import Path
import time
from src.oracle import Lattice
from src.uniform_species import UniformSpeciesModel


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('config')
    cfg=json.loads(Path(ap.parse_args().config).read_text())
    path=Path(cfg['output'])
    lat=Lattice(cfg['L'])
    with path.open('w') as f, path.with_suffix('.timings.csv').open('w') as tf:
        wr=csv.writer(f)
        wr.writerow(['L','px','pz','edge','channel','radius','t','D','E2','E2_pop','E2_coh',
                     'D_rel','E2_rel','D_to_exact'] + (['trace_speed'] if cfg.get('record_speed') else []))
        tw=csv.writer(tf)
        tw.writerow(['px','pz','edge','channel','seconds','initialization_seconds'])
        for px,pz in cfg['rates']:
            for edge in cfg['edges']:
                start=time.perf_counter()
                models=[UniformSpeciesModel(lat,px,pz,edge,r) for r in cfg['radii']]
                init_seconds=time.perf_counter()-start
                for ch in cfg['channels']:
                    start=time.perf_counter()
                    rho=models[0].initial(ch)
                    init=models[0].metrics(rho)
                    paths=[m.evolution(rho,cfg['times']) for m in models]
                    for t,states in zip(cfg['times'],zip(*paths)):
                        for m,v in zip(models,states):
                            mts=m.metrics(v)
                            diff={h:a-states[0][h] for h,a in v.items()}
                            diff[0] += m.q
                            dcomp = m.metrics(diff)['D'] if m.radius is not None else 0.
                            norm=[mts[key]/init[key] if init[key]>1e-13 else '' for key in ('D','E2')]
                            speed = []
                            if cfg.get('record_speed'):
                                deriv={h:lat.N*(m.jump(h)(a)-a) for h,a in v.items()}
                                deriv[0] += m.q
                                speed=[m.metrics(deriv)['D']]
                            wr.writerow([lat.L,px,pz,edge,ch,'exact' if m.radius is None else m.radius,
                                         t,*[mts[k] for k in ('D','E2','E2_pop','E2_coh')],*norm,dcomp,*speed])
                    tw.writerow([px,pz,edge,ch,time.perf_counter()-start,init_seconds])
                    f.flush()
                    tf.flush()


if __name__=='__main__':
    main()
