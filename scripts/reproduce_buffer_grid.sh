#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
py="${PYTHON:-python3}"
run() { "$py" -m "scripts.$1" "${@:2}"; }
plots() {
    run scalar_drift_confidence
    run scalar_drift_confidence data/scalar_radius_three --family-size 22 --out data/scalar_radius_three_confidence.csv
    run summarize_buffer_grid
    run plot_buffer_times
    run plot_observed
}
case "${1:-plots}" in
    plots) plots ;;
    full)
        raw="${BUFFER_RAW_DIR:-$(mktemp -d)}"
        echo "Paired trajectories are saved in $raw"
        "$py" -m pytest -q
        run benchmark_buffer_oracle
        run check_global_paths
        run run_coupling
        run run_coupling_rotation
        run coupling_relative
        run run_coupling --config configs/observed_paths.json --raw "$raw" --out data/observed_paths.csv
        run run_observed --raw-dir "$raw"
        run run_observed_rotation --raw-dir "$raw"
        run run_observed_confirm --raw-dir "$raw"
        run run_observed_initial
        run run_path_kl
        run run_global_paths
        run run_global_paths --config configs/global_paths_extended.json --out data/global_paths_extended
        run run_scalar_drift
        run run_scalar_drift --config configs/scalar_drift_refine.json --out data/scalar_drift_refine
        run run_scalar_drift --config configs/scalar_radius_three.json --out data/scalar_radius_three
        run refine_rotation
        run refine_rotation --config configs/rotation_holding.json --out data/rotation_holding
        plots ;;
    *) echo 'Usage: bash scripts/reproduce_buffer_grid.sh {plots|full}' >&2; exit 2 ;;
esac
