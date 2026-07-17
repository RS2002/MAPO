"""
Traffic experiment runner (configurable-support MAPPO on sumo_rl).

ONE condition per invocation (SUMO is slow; parallelize across GPUs/processes).
Saves results/traffic_<exp>_<cond>.npz incrementally.

Examples:
  # advantage-support sweep: fix per-agent ratio, vary advantage radius
  python run_traffic.py --exp adv --adv_spec 0     --ratio_spec indep --tag r0
  python run_traffic.py --exp adv --adv_spec 1     --ratio_spec indep --tag r1
  python run_traffic.py --exp adv --adv_spec joint --ratio_spec indep --tag rjoint

  # ratio-support sweep: fix team (joint) advantage, vary ratio radius
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec indep --tag indep
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec 1     --tag nbr1
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec joint --tag joint

  # standard vs stress (large lr) for the joint ratio, to test variance domination
  python run_traffic.py --exp ratio --adv_spec joint --ratio_spec joint --lr 0.15 --epochs 15 --tag joint_stress

Coupling graph: pass --coupling coupling_adj.npy (from probe_env.py). If absent,
falls back to an identity graph (independent) and warns.
"""
import os, json, argparse, numpy as np, torch
os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import sumo_rl
from reward_fns import local_reward, component_cache
from support_mappo import SupportMAPPO

NET = "../data/raw_data/manhattan_28x7/manhattan_28x7.net.xml"
ROU = "../data/raw_data/manhattan_28x7/manhattan_28x7.rou.xml"


def make_env(max_step, delta=10, scale=2.0):
    return sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=max_step * delta, delta_time=delta, yellow_time=2,
        min_green=5, max_green=50, reward_fn=local_reward,
        additional_sumo_cmd=f"--scale {scale} --no-warnings")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["adv", "ratio"])
    ap.add_argument("--adv_spec", default="joint")     # 'indep'|'joint'|int
    ap.add_argument("--ratio_spec", default="indep")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--coupling", default="coupling_adj.npy")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--max_step", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env = make_env(args.max_step, scale=args.scale)
    obs, _ = env.reset()
    ids = sorted(env.possible_agents if hasattr(env, "possible_agents") else env.agents)
    n = len(ids)

    def spec_cast(s):
        return s if s in ("indep", "joint") else int(s)

    if os.path.exists(args.coupling):
        C = np.load(args.coupling)
        assert C.shape == (n, n), f"coupling {C.shape} != ({n},{n})"
        print(f"loaded coupling graph: edges={int(C.sum()//2)}, mean deg={C.sum(1).mean():.2f}")
    else:
        print("WARNING: no coupling graph; using identity (independent). "
              "Run probe_env.py first for meaningful advantage-support results.")
        C = np.eye(n)

    learner = SupportMAPPO(
        env, ids, C, adv_spec=spec_cast(args.adv_spec),
        ratio_spec=spec_cast(args.ratio_spec), device=args.device, lr=args.lr,
        clip=args.clip, gamma=args.gamma, epochs=args.epochs,
        horizon=args.max_step, seed=args.seed)

    rets, clips, queues, waits = [], [], [], []
    def logger(t, info):
        # aggregate traffic stats from component_cache
        if component_cache:
            q = np.mean([c["queue"] for c in component_cache.values()])
            w = np.mean([c["waiting"] for c in component_cache.values()])
        else:
            q = w = float("nan")
        queues.append(q); waits.append(w)
        print(f"[{args.exp}/{args.tag}] it {t:3d} ret {info['team_ret']:8.2f} "
              f"clip {info['clipfrac']:.3f} queue {q:.1f} wait {w:.1f}", flush=True)
        # incremental save every 10 iters
        if t % 10 == 0:
            np.savez(os.path.join(args.out, f"traffic_{args.exp}_{args.tag}_s{args.seed}.npz"),
                     it=np.array(learner_hist["it"]), ret=np.array(learner_hist["ret"]),
                     clip=np.array(learner_hist["clipfrac"]),
                     queue=np.array(queues), wait=np.array(waits),
                     adv_spec=str(args.adv_spec), ratio_spec=str(args.ratio_spec),
                     n=n, lr=args.lr, epochs=args.epochs)

    learner_hist = {"it": [], "ret": [], "clipfrac": []}
    # wrap train to expose hist to logger
    orig = learner.train
    def train_with_hist(iters):
        for t in range(iters):
            info = learner.update()
            learner_hist["it"].append(t); learner_hist["ret"].append(info["team_ret"])
            learner_hist["clipfrac"].append(info["clipfrac"])
            logger(t, info)
        return learner_hist
    train_with_hist(args.iters)

    np.savez(os.path.join(args.out, f"traffic_{args.exp}_{args.tag}_s{args.seed}.npz"),
             it=np.array(learner_hist["it"]), ret=np.array(learner_hist["ret"]),
             clip=np.array(learner_hist["clipfrac"]),
             queue=np.array(queues), wait=np.array(waits),
             adv_spec=str(args.adv_spec), ratio_spec=str(args.ratio_spec),
             n=n, lr=args.lr, epochs=args.epochs)
    print(f"saved results/traffic_{args.exp}_{args.tag}.npz")
    env.close()


if __name__ == "__main__":
    main()
