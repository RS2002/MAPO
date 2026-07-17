#!/usr/bin/env bash
# Advantage-support sweep, 3 seeds each. Four conditions:
#   advR0    = IPPO           (independent advantage + per-agent ratio, S^A=S^R=I)
#   advR1    = 1-hop neighborhood advantage
#   advR2    = 2-hop neighborhood advantage
#   advJoint = standard MAPPO (team advantage + per-agent ratio)
# 12 runs total. Each writes results/traffic_adv_<tag>_s<seed>.npz.
# SUMO is CPU-heavy; run in parallel across cores if possible.
set -e
ITERS=200
for SEED in 0 1 2; do
  python run_traffic.py --exp adv --adv_spec 0     --ratio_spec indep --tag advR0     --iters $ITERS --seed $SEED
  python run_traffic.py --exp adv --adv_spec 1     --ratio_spec indep --tag advR1     --iters $ITERS --seed $SEED
  python run_traffic.py --exp adv --adv_spec 2     --ratio_spec indep --tag advR2     --iters $ITERS --seed $SEED
  python run_traffic.py --exp adv --adv_spec joint --ratio_spec indep --tag advJoint  --iters $ITERS --seed $SEED
done
echo "DONE. Send back all results/traffic_adv_*_s*.npz (12 files)."
