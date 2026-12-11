#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
py="${PYTHON:-python3}"
run() { "$py" -m "scripts.$1" "${@:2}"; }

case "${1:-plots}" in
    plots)
        run summarize_ll_study
        ;;
    full)
        snapshot_root="${LL_RAW_DIR:-${TMPDIR:-/tmp}}"
        mkdir -p "$snapshot_root"
        snapshots=$(mktemp -d "$snapshot_root/petz-ll-snapshots.XXXXXXXX")
        echo "Packed stationary trajectories will be saved in $snapshots"
        "$py" -m pytest -q tests/test_large_kl.py tests/test_ll_contour.py tests/test_ll_endpoint.py tests/test_ll_planted.py
        run ll_contour
        run validate_large_kl
        run run_large_kl --config configs/large_kl.json --stem data/large_kl
        run run_large_kl_reversal --config configs/large_kl_reversal.json --stem data/large_kl_reversal
        run run_ll_stationary --config configs/ll_stationary.json --snapshots "$snapshots" --out data/ll_stationary
        run validate_ll_endpoints --snapshots "$snapshots"
        run ll_contour_witness --raw-dir "$snapshots"
        run ll_contour_geometry --raw-dir "$snapshots"
        run ll_stationary_long_pairs --raw-dir "$snapshots"
        run ll_stationary_score_witness --raw-dir "$snapshots"
        run run_ll_endpoint --config configs/ll_holding.json --out data/ll_holding
        run run_ll_endpoint --config configs/ll_endpoint.json --out data/ll_endpoint
        run run_ll_endpoint --config configs/ll_guided_endpoint.json --out data/ll_guided_endpoint
        run run_ll_planted --config configs/ll_planted.json --out data/ll_planted
        run summarize_ll_study
        ;;
    *)
        echo 'Usage: bash scripts/reproduce_ll_study.sh {plots|full}' >&2
        exit 2
        ;;
esac
