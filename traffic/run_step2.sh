#!/usr/bin/env bash
set -e
for SEED in 0 1 2; do
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec indep --tag ratIndep --iters 200 --seed $SEED
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec 1     --tag ratNbr   --iters 200 --seed $SEED
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec joint --tag ratJoint --iters 200 --seed $SEED
done
echo "DONE Step 2. Send back results/traffic_ratio_rat*_s*.npz (9 files)."
