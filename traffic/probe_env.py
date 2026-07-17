"""
PROBE the sumo_rl traffic environment: dump everything the adapter needs.
Run this ONCE on the server (where SUMO + sumo_rl + the net files live):

    python probe_env.py

It prints:
  * the list of controllable traffic-signal agent IDs (sorted)
  * per-agent observation dim and action dim
  * whether per-agent rewards are returned by env.step (they are, via reward_fn)
  * the inferred ROAD-NETWORK ADJACENCY (coupling graph): which intersections
    are directly connected by a road. It tries three strategies in order:
      (1) parse grid coordinates from the agent IDs (e.g. 'A0','B3' or 'x_y');
      (2) use SUMO topology via traci: for each TLS, the edges it controls and
          their from/to junctions, linking TLS that share an edge;
      (3) fall back to printing raw neighbor info for manual construction.
  * saves coupling_adj.npy (n x n 0/1) and agent_order.json for the adapter.

If (1)/(2) don't produce a clean grid, paste the printed "TLS -> neighbors"
block back and I'll build the adjacency by hand.
"""
import os, json, numpy as np
os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
import sumo_rl

NET = "../data/raw_data/manhattan_28x7/manhattan_28x7.net.xml"
ROU = "../data/raw_data/manhattan_28x7/manhattan_28x7.rou.xml"
DELTA = 10


def make_env():
    return sumo_rl.parallel_env(
        net_file=NET, route_file=ROU, use_gui=False,
        num_seconds=DELTA * 5, delta_time=DELTA, yellow_time=2,
        min_green=5, max_green=50,
        additional_sumo_cmd="--no-warnings")


def infer_grid_from_ids(ids):
    """Strategy 1: parse (col,row) from IDs and build 4-neighbor grid adjacency."""
    import re
    coords = {}
    for a in ids:
        m = re.match(r"^([A-Za-z]+)[_\-]?(\d+)$", str(a))       # 'A0','B12'
        if m:
            col = sum((ord(c.lower()) - 96) for c in m.group(1))
            coords[a] = (col, int(m.group(2))); continue
        m = re.match(r"^(\d+)[_\-](\d+)$", str(a))               # '3_5'
        if m:
            coords[a] = (int(m.group(1)), int(m.group(2))); continue
        return None
    n = len(ids); idx = {a: i for i, a in enumerate(ids)}
    A = np.zeros((n, n))
    for a, (x, y) in coords.items():
        for b, (x2, y2) in coords.items():
            if a != b and abs(x - x2) + abs(y - y2) == 1:
                A[idx[a], idx[b]] = 1
    return A if A.sum() > 0 else None


def infer_topology_via_traci(env, ids):
    """Strategy 2: link TLS that share a road edge, using traci net topology."""
    try:
        import traci
        conn = getattr(env.unwrapped, "sumo", None) or traci
        # map each edge to the junctions it touches; map TLS to controlled edges
        tls_edges = {}
        for t in ids:
            lanes = conn.trafficlight.getControlledLanes(t)
            edges = set(l.rsplit("_", 1)[0] for l in lanes)
            tls_edges[t] = edges
        # two TLS are neighbors if an out-edge of one is an in-edge of the other;
        # approximate by shared edge endpoints
        n = len(ids); idx = {a: i for i, a in enumerate(ids)}
        A = np.zeros((n, n))
        # build edge -> from/to junction
        edge_junc = {}
        for e in conn.edge.getIDList():
            try:
                edge_junc[e] = (conn.edge.getFromJunction(e) if hasattr(conn.edge,'getFromJunction') else None,
                                conn.edge.getToJunction(e) if hasattr(conn.edge,'getToJunction') else None)
            except Exception:
                pass
        # fallback: link TLS sharing any controlled edge prefix
        for a in ids:
            for b in ids:
                if a != b and (tls_edges[a] & tls_edges[b]):
                    A[idx[a], idx[b]] = 1
        return A if A.sum() > 0 else None
    except Exception as e:
        print("  [traci topology strategy failed]:", e)
        return None


def main():
    env = make_env()
    obs, _ = env.reset()
    ids = sorted(env.possible_agents if hasattr(env, "possible_agents") else env.agents)
    n = len(ids)
    a0 = ids[0]
    odim = env.observation_spaces[a0].shape[0]
    adim = env.action_spaces[a0].n
    print(f"n_agents = {n}")
    print(f"obs_dim = {odim}, action_dim = {adim}")
    print(f"first 10 agent IDs: {ids[:10]}")
    # per-agent reward check
    acts = {t: env.action_spaces[t].sample() for t in ids}
    _, rewards, _, _, _ = env.step(acts)
    print(f"per-agent reward returned? {isinstance(rewards, dict) and len(rewards)==n} "
          f"(sample values: {list(rewards.items())[:3]})")

    A = infer_grid_from_ids(ids)
    strat = "grid-from-IDs"
    if A is None:
        A = infer_topology_via_traci(env, ids); strat = "traci-topology"
    if A is None:
        print("\n!!! Could not auto-infer adjacency. Printing controlled lanes per TLS:")
        try:
            import traci
            conn = getattr(env.unwrapped, "sumo", None) or traci
            for t in ids[:min(n, 20)]:
                print(f"  {t}: {conn.trafficlight.getControlledLanes(t)[:6]}")
        except Exception as e:
            print("  (traci unavailable):", e)
    else:
        deg = A.sum(1)
        print(f"\nadjacency inferred via [{strat}]: "
              f"edges={int(A.sum()//2)}, mean degree={deg.mean():.2f}, "
              f"degree range=[{int(deg.min())},{int(deg.max())}]")
        np.save("coupling_adj.npy", A)
        json.dump(ids, open("agent_order.json", "w"))
        print("saved coupling_adj.npy (n x n) and agent_order.json")
    env.close()


if __name__ == "__main__":
    main()
