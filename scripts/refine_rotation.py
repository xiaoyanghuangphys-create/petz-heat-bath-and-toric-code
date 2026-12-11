"""Endpoint likelihood brackets for the populations after a single-edge Y rotation."""
import argparse
import csv
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.buffer_oracle import BufferOracle
from src.oracle import Lattice
from src.path_distances import log_pair, native


METRICS = ("recovery", "drift", "disturbance")


def one(L, p, k, t, oracles, rng):
    """Draw an endpoint and its histories under the equal three-state mixture."""
    num_edges = 2 * L * L
    source = rng.integers(3)  # 0 target, 1 evolved target, 2 evolved rotation
    initial = (rng.random((2, num_edges)) < p).astype(np.uint8)
    if source == 2 and rng.random() < .5:
        initial[:, 0] ^= 1

    def log_masses(x, z):
        # Second entry is the joint Y translate, i.e. both species shifted.
        return log_pair(L, "X", x, p) + log_pair(L, "Z", z, p)

    def walk(x, z, log_ratios):
        native().diagonal_walk(oracles[0].ptr, oracles[1].ptr, num_edges, len(x),
                               t, int(rng.integers(2**63)), x, z, log_ratios)

    endpoint = initial.copy()
    if source:
        forward_ratio = np.zeros(1)
        walk(endpoint[:1], endpoint[1:], forward_ratio)
    target_log_mass = log_masses(*endpoint)[0]
    x, z = [np.tile(species, (k, 1)) for species in endpoint]
    log_ratios = np.zeros(k)
    walk(x, z, log_ratios)
    if source:
        # The proposal uses reverse histories. Reverse the sign for the planted path.
        x[0], z[0], log_ratios[0] = initial[0], initial[1], -forward_ratio[0]

    terminal = np.array([log_masses(a, b) for a, b in zip(x, z)])
    rotation_log_mass = np.logaddexp(terminal[:, 0], terminal[:, 1]) - np.log(2)
    log_weights = np.stack((np.zeros(k), terminal[:, 0] - target_log_mass + log_ratios,
                            rotation_log_mass - target_log_mass + log_ratios))
    weights = np.exp(log_weights - log_weights.max())
    scores = []
    for count in (k // 4, k):
        prefix = weights[:, :count]
        normalization = prefix.sum()
        for a, b in ((2, 0), (1, 0), (2, 1)):
            difference = prefix[a] - prefix[b]
            # Separate prefix and suffix sums avoid subtracting a dominant weight.
            left = np.r_[0., np.cumsum(difference[:-1])]
            right = np.r_[np.cumsum(difference[:0:-1])[::-1], 0.]
            lower = np.dot(np.sign(left + right), difference)
            upper = np.abs(difference.sum())
            scores.append((1.5 * lower / normalization, 1.5 * upper / normalization))
    return np.array(scores)


def job(args):
    L, p, r, n, k, t, seed = args
    start = time.perf_counter()
    lattice = Lattice(L)
    oracles = [BufferOracle(lattice, species, p, r) for species in ("X", "Z")]
    rng = np.random.default_rng(seed)
    scores = np.empty((n, 6, 2))
    failures = 0
    for i in range(n):
        try:
            scores[i] = one(L, p, k, t, oracles, rng)
            if not np.all(np.isfinite(scores[i])):
                raise ArithmeticError("nonfinite history score")
        except ArithmeticError:
            failures += 1
            scores[i] = [-1.5, 1.5]
    elapsed = time.perf_counter() - start
    print(args, round(elapsed, 2), failures, flush=True)
    return args, scores, failures, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rotation_refine.json")
    parser.add_argument("--out", default="data/rotation_refine")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    jobs = [(L, p, r, n, k, t, config["seed"] + i * 1000 + int(t))
            for i, (L, p, r, n, k) in enumerate(config["jobs"]) for t in config["times"]]
    with open(args.out + ".csv", "w", newline="") as summary, \
            gzip.open(args.out + "_raw.csv.gz", "wt", newline="") as raw, \
            ProcessPoolExecutor(config["workers"]) as pool:
        writer, raw_writer = csv.writer(summary), csv.writer(raw)
        writer.writerow("L p radius t n histories metric lower upper se_lower se_upper failures seconds seed".split())
        raw_writer.writerow("L p radius t n histories metric sample lower upper".split())
        for parameters, scores, failures, seconds in pool.map(job, jobs):
            L, p, r, n, k, t, seed = parameters
            levels = [(level, metric) for level in (k // 4, k) for metric in METRICS]
            for j, (histories, metric) in enumerate(levels):
                values = scores[:, j, :]
                key = [L, p, r, t, n, histories, metric]
                errors = values.std(axis=0, ddof=1) / np.sqrt(n)
                writer.writerow([*key, *values.mean(axis=0), *errors, failures, seconds, seed])
                raw_writer.writerows([*key, i, *value] for i, value in enumerate(values))
            summary.flush()
            raw.flush()


if __name__ == "__main__":
    main()
