"""
Fast self-check to run FIRST on the server: confirms torch + env + learner work
end-to-end on tiny settings (~seconds on CPU). If this passes, the full runs
are safe.
  python selfcheck.py
"""
import numpy as np, torch
from environments import REGISTRY
from supports import support_from_spec
from learner import SupportPPO

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch", torch.__version__, "device", dev)
    for name, cls in REGISTRY.items():
        env = cls()
        n = env.n
        SA = support_from_spec(env.coupling_adj, env.coupling_radius, n)
        SR = support_from_spec(env.coupling_adj, "indep", n)
        L = SupportPPO(env, SA, SR, device=dev, epochs=3, seed=0)
        h = L.train(iters=15, batch=16, horizon=env.H, log_every=7)
        assert np.isfinite(h["ret"]).all(), name
        print(f"{name:18s} n={n} ret {h['ret'][0]:.2f} -> {h['ret'][-1]:.2f} OK")
    print("SELFCHECK PASSED")

if __name__ == "__main__":
    main()
