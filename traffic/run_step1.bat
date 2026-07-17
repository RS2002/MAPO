@echo off
REM Step 1: advantage-support sweep, 3 seeds. 4 conditions x 3 seeds = 12 runs.
REM advR0 = IPPO ; advJoint = standard MAPPO ; advR1/advR2 = neighborhood.
set ITERS=200
for %%S in (0 1 2) do (
  python run_traffic.py --exp adv --adv_spec 0     --ratio_spec indep --tag advR0    --iters %ITERS% --seed %%S
  python run_traffic.py --exp adv --adv_spec 1     --ratio_spec indep --tag advR1    --iters %ITERS% --seed %%S
  python run_traffic.py --exp adv --adv_spec 2     --ratio_spec indep --tag advR2    --iters %ITERS% --seed %%S
  python run_traffic.py --exp adv --adv_spec joint --ratio_spec indep --tag advJoint --iters %ITERS% --seed %%S
)
echo DONE Step 1. Send back results\traffic_adv_*_s*.npz (12 files).
