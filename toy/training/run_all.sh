#!/usr/bin/env bash
# Full toy experiment suite. Run from the pkg/ directory. Adjust seeds/iters.
# Toy runs are fast on GPU (minutes each); the whole suite is well under an hour.
set -e
OUT=results
mkdir -p $OUT

echo "=== 0. selfcheck ==="
python selfcheck.py

echo "=== 1. advantage-support sweep (outcome depends on rho_A) ==="
# dilemma / pairwise / block show interior optimum at coupling radius;
# local_congestion is the boundary case (optimum at 0).
python run_experiment.py --exp advantage_sweep --env directed_dilemma --n 20 --rho 2 --iters 500 --seeds 5 --out $OUT
python run_experiment.py --exp advantage_sweep --env dense_pairwise   --n 24 --rho 2 --iters 500 --seeds 5 --out $OUT
python run_experiment.py --exp advantage_sweep --env block_community  --n 20 --iters 500 --seeds 5 --out $OUT
python run_experiment.py --exp advantage_sweep --env local_congestion --n 20 --rho 2 --iters 500 --seeds 5 --out $OUT

echo "=== 2. ratio-support sweep (redundancy; clip fraction) ==="
python run_experiment.py --exp ratio_sweep --env directed_dilemma --n 20 --rho 2 --iters 500 --seeds 5 --out $OUT
python run_experiment.py --exp ratio_sweep --env dense_pairwise   --n 24 --rho 2 --iters 500 --seeds 5 --out $OUT

echo "=== 3. scaling in n (per-agent vs joint ratio; fan-out) ==="
python run_experiment.py --exp scaling --env directed_dilemma --ns 10,20,40,80,160,320 --rho 2 --iters 400 --seeds 4 --out $OUT
python run_experiment.py --exp scaling --env dense_pairwise   --ns 10,20,40,80,160     --rho 2 --iters 400 --seeds 4 --out $OUT

echo "=== 4. plot ==="
python plot_results.py --results $OUT --out figs

echo "ALL DONE. Send back the '$OUT/' directory (*.npz) and 'figs/'."
