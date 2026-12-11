import csv
import json
import sys
import time
from pathlib import Path

from src.logical import logical_witness, phase_sector_eigenvalue
from src.oracle import Lattice


def run(config):
    cfg = json.loads(Path(config).read_text())
    rows = []
    for L in cfg["sizes"]:
        lat = Lattice(L)
        for shifted in cfg["shifted"]:
            phase_results = {}
            for ps, pp in cfg["pairs_shift_phase"]:
                start = time.perf_counter()
                row = logical_witness(lat, shifted, ps, pp)
                if pp not in phase_results:
                    phase_results[pp] = phase_sector_eigenvalue(lat, shifted, pp, cfg["seed"])
                g, resid = phase_results[pp]
                row.update(L=L, shifted=shifted, p_shift=ps, p_phase=pp,
                           sector_min=g if ps == .5 else None,
                           phase_min=g, eigen_residual=resid,
                           seconds=time.perf_counter()-start)
                rows.append(row)
    with Path(cfg["output"]).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1])
