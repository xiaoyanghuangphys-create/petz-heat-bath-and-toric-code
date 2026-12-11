"""Profile positive contraction on independently sampled one-species labels."""
import csv
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from src.oracle import Lattice, ProbabilityOracle, fourier_table, table


def run(config):
    cfg = json.loads(Path(config).read_text())
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for L in cfg["sizes"]:
        lat = Lattice(L)
        p = cfg["rate"]
        oracle = ProbabilityOracle(lat, p, p, cache_size=0)
        def sampled_query():
            error = sum(1 << i for i, bit in enumerate(rng.random(lat.N) < p) if bit)
            return oracle.logq("X", lat.label("X", error))

        def measure(name, op, repeats):
            start = time.perf_counter()
            for _ in range(repeats):
                result = op()
            seconds = (time.perf_counter() - start) / repeats
            tracemalloc.start()
            op()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append(dict(L=L, method=name, repeats=repeats, seconds_per_call=seconds,
                             traced_peak_bytes=peak, entries=np.size(result)))
        measure("positive strip, one label", sampled_query, cfg["queries"])
        if L <= 4:
            measure("positive table, all labels", lambda: table(lat,"X",p), cfg["queries"])
            measure("FWHT, all labels", lambda: fourier_table(lat,"X",p), cfg["queries"])
    output = Path(cfg["output"])
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(dict(
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        machine=platform.machine(), config=cfg,
        memory="Python tracemalloc peak during separate call; excludes process baseline and untraced native allocations."
    ), indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
