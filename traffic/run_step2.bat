@echo off
REM Step 2: ratio-support redundancy, 3 seeds. Fix TEAM advantage, vary ratio radius.
REM 3 conditions x 3 seeds = 9 runs. Expect near-coincident curves (redundancy).
set ITERS=200
for %%S in (0 1 2) do (
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec indep --tag ratIndep --iters %ITERS% --seed %%S
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec 1     --tag ratNbr   --iters %ITERS% --seed %%S
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec joint --tag ratJoint --iters %ITERS% --seed %%S
)
echo DONE Step 2. Send back results\traffic_ratio_rat*_s*.npz (9 files).
