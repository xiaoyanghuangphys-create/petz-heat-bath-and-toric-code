"""Run independent forward trajectories and paired backward replicas, writing signed estimates."""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from src.oracle import Lattice
from src.sampling import Bath, LocalChannel, multi_replica
from src.sampling_large import PathBath


def probes(model, edge):
    """Adjacent and distant plaquette, incident star, Z_e, and rotated plaquette.

    The tag 'rotation_witness' is -i Y_e B_0. At theta=pi/2 its initial
    mean for the chosen unitary equals the target B_0 polarization.
    """
    m = model.m
    ell = model.lat.L
    b0 = 1
    far_id = (ell//2)*ell + ell//2
    bfar = (1 << far_id) if far_id < m-1 else (1 << (m-1)) - 1
    d, mask, phase = model.basis.pauli(edge, "Y")
    return {
        "plaquette_near": (0, b0, 1.),
        "plaquette_far": (0, bfar, 1.),
        "star_near": (0, 1 << m, 1.),
        "edge_Z": model.basis.pauli(edge, "Z"),
        "rotation_witness": (d, mask ^ b0, -1j*phase),
    }


def stats(values):
    n = len(values)
    mean = values.mean()
    se = values.std(ddof=1)/np.sqrt(n)
    absolute = np.abs(values)
    return dict(n=n, mean=float(mean), se=float(se),
                lo95=float(mean-1.96*se), hi95=float(mean+1.96*se),
                max_abs=float(absolute.max()), n_nonzero=int(np.count_nonzero(values)),
                top_abs_fraction=float(absolute.max()/absolute.sum()) if absolute.any() else 0.)


def run(config, stem):
    path = Path("data") / stem
    cfg = json.loads(Path(config).read_text())
    rows = []
    start = time.monotonic()
    plans = cfg["plans"]
    streams = np.random.SeedSequence(cfg["seed"]).spawn(len(plans))
    for plan, stream in zip(plans, streams):
        for radius, bathseed in zip(plan["radii"], stream.spawn(len(plan["radii"]))):
            tick = time.monotonic()
            L, px, pz = plan["L"], *plan["noise"]
            factory = PathBath if plan.get("backend") == "path" else Bath
            model = factory(Lattice(L), px, pz, radius)
            print(f"L={L}, p=({px},{pz}), r={radius}, cache {time.monotonic()-tick:.2f}s", flush=True)
            for job, seed in zip(plan["jobs"], bathseed.spawn(len(plan["jobs"]))):
                for channel, case_seed in zip(job["channels"], seed.spawn(len(job["channels"]))):
                    source = LocalChannel.on_edge(model, 0, channel)
                    n, times = job["n"], job["times"]
                    case_start = time.monotonic()
                    header = dict(L=L, px=px, pz=pz, radius="exact" if radius is None else radius,
                                  edge=0, channel=channel, method=job["method"])
                    if job["method"] == "forward":
                        samples = model.forward(np.random.default_rng(case_seed),source,n,times,probes(model,0),
                                                mean_checks=job.get("mean_checks",False))
                        for t, sample in zip(times, samples):
                            for metric, v in sample.items():
                                rows.append(dict(**header, t=t, metric=metric, **stats(v), weight_ess_min=""))
                    elif job["method"] == "backward":
                        for t, time_seed in zip(times, case_seed.spawn(len(times))):
                            if "copies" in job:
                                pop,coh,ess = multi_replica(model,time_seed,source,n,job["copies"],t)
                            else:
                                pop,coh,ess = model.replicate(time_seed,source,n,t)
                            for metric,v in [("E2_squared",pop+coh),("population_squared",pop),("coherence_squared",coh)]:
                                rows.append(dict(**header, t=t, metric=metric, **stats(v), weight_ess_min=ess))
                    else:
                        raise ValueError(job["method"])
                    print(f'{job["method"]} {channel}, n={n} in {time.monotonic()-case_start:.2f}s', flush=True)
            with path.with_suffix(".csv").open("w", newline="") as f:
                w = csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
    meta = dict(elapsed_seconds=time.monotonic()-start, machine=platform.machine(),
                os=platform.system(), python=sys.version.split()[0], numpy=np.__version__,
                scipy=scipy.__version__, config=str(config), seed=cfg["seed"])
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--stem", default="sampling")
    args = p.parse_args()
    run(args.config, args.stem)
