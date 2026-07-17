"""
Config-driven experiment runner for the credit-support study.

Usage:
  python run_experiment.py --exp advantage_sweep --env directed_dilemma \
        --n 20 --iters 400 --seeds 5 --batch 64 --out results/

Experiments:
  advantage_sweep : fix per-agent ratio, sweep advantage radius rho_A in
                    {0,1,...,n//2}. Records final team return per condition.
                    -> shows the outcome depends on rho_A (interior optimum at
                       the coupling radius for dilemma/pairwise/block; boundary
                       at 0 for local_congestion).
  ratio_sweep     : fix TEAM advantage, sweep ratio support {indep, r, joint}.
                    -> curves coincide at small n, fan out at large n; records
                       clip fraction.
  scaling         : per-agent vs joint ratio (team advantage) vs n. Records
                    final return per agent + clip fraction.

Outputs: one .npz per (experiment, env) with all curves + a summary .csv.
Everything is seeded and logged; safe to run many in parallel.
"""
import argparse, os, json, numpy as np, torch
from environments import REGISTRY
from supports import support_from_spec
from learner import SupportPPO


def make_env(name, n, **kw):
    cls = REGISTRY[name]
    if name == "block_community":
        return cls(n=n, block=kw.get("block", 5), sigma=kw.get("sigma", 0.3),
                   horizon=kw.get("horizon", 16))
    if name == "directed_dilemma":
        return cls(n=n, rho=kw.get("rho", 2), c=kw.get("c", 3.0),
                   sigma=kw.get("sigma", 0.1), horizon=kw.get("horizon", 16))
    return cls(n=n, rho=kw.get("rho", 3), sigma=kw.get("sigma", 0.3),
               horizon=kw.get("horizon", 16))


def train_one(env, SA, SR, args, seed):
    L = SupportPPO(env, SA, SR, device=args.device, lr=args.lr, clip=args.clip,
                   epochs=args.epochs, match_step=args.match_step, seed=seed)
    h = L.train(args.iters, args.batch, env.H, log_every=args.log_every)
    return np.array(h["it"]), np.array(h["ret"]), np.array(h["clipfrac"])


def advantage_sweep(args):
    env0 = make_env(args.env, args.n, rho=args.rho, c=args.c)
    n = env0.n; radii = list(range(0, n // 2 + 1))
    out = {}
    for r in radii:
        SA = support_from_spec(env0.coupling_adj, r, n)
        SR = support_from_spec(env0.coupling_adj, "indep", n)
        curves = []
        for s in range(args.seeds):
            env = make_env(args.env, args.n, rho=args.rho, c=args.c)
            it, ret, _ = train_one(env, SA, SR, args, seed=100 + s)
            curves.append(ret)
        C = np.array(curves)
        out[f"rho_{r}"] = C
        print(f"[adv_sweep {args.env}] rho_A={r} final={C.mean(0)[-1]:.3f}"
              f"+-{C.std(0)[-1]:.3f} (coupling={env0.coupling_radius})")
    np.savez(os.path.join(args.out, f"advsweep_{args.env}_n{n}{args.tag}.npz"),
             it=it, radii=radii, coupling=env0.coupling_radius,
             **{k: v for k, v in out.items()})


def ratio_sweep(args):
    env0 = make_env(args.env, args.n, rho=args.rho, c=args.c)
    n = env0.n
    specs = [("indep", "indep"), ("nbr", args.rho), ("joint", "joint")]
    SA_team = np.ones((n, n))              # team advantage
    out = {}
    for tag, spec in specs:
        SR = support_from_spec(env0.coupling_adj, spec, n)
        curves, clips = [], []
        for s in range(args.seeds):
            env = make_env(args.env, args.n, rho=args.rho, c=args.c)
            it, ret, cf = train_one(env, SA_team, SR, args, seed=200 + s)
            curves.append(ret); clips.append(cf)
        out[f"ret_{tag}"] = np.array(curves)
        out[f"clip_{tag}"] = np.array(clips)
        print(f"[ratio_sweep {args.env}] {tag} final={np.array(curves).mean(0)[-1]:.3f}"
              f" clipfrac={np.array(clips).mean(0)[-1]:.3f}")
    np.savez(os.path.join(args.out, f"ratiosweep_{args.env}_n{n}{args.tag}.npz"),
             it=it, n=n, **out)


def scaling(args):
    ns = [int(x) for x in args.ns.split(",")]
    rows = []
    for n in ns:
        env0 = make_env(args.env, n, rho=args.rho, c=args.c)
        SA_team = np.ones((n, n))
        res = {}
        for tag, spec in [("per", "indep"), ("joint", "joint")]:
            SR = support_from_spec(env0.coupling_adj, spec, n)
            fin, cf = [], []
            for s in range(args.seeds):
                env = make_env(args.env, n, rho=args.rho, c=args.c)
                it, ret, c = train_one(env, SA_team, SR, args, seed=300 + s)
                fin.append(ret[-1] / n); cf.append(c[-1])
            res[tag] = (np.mean(fin), np.std(fin), np.mean(cf))
        rows.append((n, *res["per"], *res["joint"]))
        print(f"[scaling {args.env}] n={n} per={res['per'][0]:.3f} "
              f"joint={res['joint'][0]:.3f} joint_clip={res['joint'][2]:.3f}")
    rows = np.array(rows)
    np.savez(os.path.join(args.out, f"scaling_{args.env}{args.tag}.npz"),
             ns=rows[:,0], per_f=rows[:,1], per_s=rows[:,2], per_cf=rows[:,3],
             joint_f=rows[:,4], joint_s=rows[:,5], joint_cf=rows[:,6])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True,
                    choices=["advantage_sweep", "ratio_sweep", "scaling"])
    ap.add_argument("--env", default="directed_dilemma",
                    choices=list(REGISTRY.keys()))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ns", default="10,20,40,80,160")   # for scaling
    ap.add_argument("--rho", type=int, default=2)
    ap.add_argument("--c", type=float, default=3.0)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--match_step", action="store_true", default=True)
    ap.add_argument("--no_match_step", dest="match_step", action="store_false")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="suffix appended to output filenames")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config_last.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"device={args.device}  exp={args.exp}  env={args.env}")
    {"advantage_sweep": advantage_sweep, "ratio_sweep": ratio_sweep,
     "scaling": scaling}[args.exp](args)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
