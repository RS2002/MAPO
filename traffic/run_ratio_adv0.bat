@echo off
REM Ratio-support study with INDEPENDENT advantage (adv_spec=0) as the baseline,
REM to show the ratio conclusion is robust to the advantage choice. Standard config only.
REM Vary ratio radius: per-agent / neighborhood / joint. 3 conditions x 3 seeds = 9 runs.
REM Tags carry the _A0 suffix so the plotting script auto-detects this second baseline.
set ITERS=200
for %%S in (0 1 2) do (
  python run_traffic.py --exp ratio --adv_spec 0 --ratio_spec indep --tag ratIndep_A0 --iters %ITERS% --seed %%S
  python run_traffic.py --exp ratio --adv_spec 0 --ratio_spec 1     --tag ratNbr_A0   --iters %ITERS% --seed %%S
  python run_traffic.py --exp ratio --adv_spec 0 --ratio_spec joint --tag ratJoint_A0 --iters %ITERS% --seed %%S
)
echo DONE. Send back results\traffic_ratio_rat*_A0_s*.npz (9 files).
