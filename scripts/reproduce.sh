#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg
py="${PYTHON:-python3}"

plots() {
    for module in plot_dynamics plot_logical analyze_cmi plot_stratified_cmi plot_sampling; do
        "$py" -m "scripts.$module"
    done
}

case "${1:-smoke}" in
    smoke)
        "$py" -m pytest -q
        "$py" -m scripts.run_dynamics configs/dynamics_smoke.json
        "$py" -m scripts.run_sampling configs/sampling_smoke.json --stem sampling_smoke
        "$py" -m scripts.run_cmi --config configs/cmi_smoke.json --out data/smoke
        ;;
    plots) plots ;;
    full)
        "$py" -m pytest -q
        "$py" -m scripts.benchmark_oracle configs/oracle_benchmark.json
        "$py" -m scripts.check_pfaffian_accuracy configs/pf_crosscheck.json
        "$py" -m scripts.run_logical configs/logical.json
        for config in dynamics_l2 dynamics_l3 dynamics_l3_extra dynamics_pop; do
            "$py" -m scripts.run_dynamics "configs/$config.json"
        done
        for file in configs/dynamics_uniform.json configs/asymmetric_reset_L*.json configs/holding_l4.json; do
            "$py" -m scripts.run_uniform_species "$file"
        done
        "$py" -m scripts.run_buffer_marginals configs/buffer_marginals.json
        for stem in sampling sampling_smoke sampling_large sampling_drift sampling_replicas sampling_reverse; do
            "$py" -m scripts.run_sampling "configs/$stem.json" --stem "$stem"
        done
        "$py" -m scripts.run_nested configs/nested.json
        "$py" -m scripts.check_reverse_reset
        "$py" -m scripts.check_sampling
        "$py" -m scripts.run_multiple_edges
        "$py" -m scripts.run_cmi
        "$py" -m scripts.run_stratified_cmi configs/cmi_stratified.json
        "$py" -m scripts.fit_stratified_cmi
        plots
        ;;
    *) echo "Usage: bash scripts/reproduce.sh {smoke|plots|full}" >&2; exit 2 ;;
esac
