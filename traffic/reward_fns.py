"""
Per-agent reward for the credit-support traffic study.

This is the user's my_reward with the GLOBAL FAIRNESS term REMOVED (w_fair=0),
so that each intersection's reward depends only on its own local traffic state
plus the physical spillover to/from adjacent intersections. With fairness off,
the coupling graph is exactly the road-network adjacency (an intersection's
action affects its neighbors' queues via spillover), which is what the
advantage-support theory needs.

Drop-in: pass `local_reward` as reward_fn to sumo_rl.parallel_env, and keep the
component_cache dict for logging queue/wait/pressure/speed stats.
"""
component_cache = {}


def local_reward(ts):
    """Local, fairness-free per-intersection reward."""
    lanes_count = len(ts.lanes)
    max_queue_per_lane = 50
    max_wait_per_lane = 1000
    max_pressure_per_lane = 20
    max_speed = 15.0

    queue = ts.get_total_queued()
    queue_norm = queue / (lanes_count * max_queue_per_lane)

    waiting = sum(ts.sumo.lane.getWaitingTime(l) for l in ts.lanes)
    wait_norm = waiting / (lanes_count * max_wait_per_lane)

    current_in = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in ts.lanes)
    out_lanes = getattr(ts, "out_lanes", [])
    current_out = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in out_lanes)
    if not hasattr(ts, "_prev_in"):
        ts._prev_in, ts._prev_out = current_in, current_out
    inflow = max(0, current_in - ts._prev_in)
    outflow = max(0, current_out - ts._prev_out)
    ts._prev_in, ts._prev_out = current_in, current_out
    pressure = abs(inflow - outflow)
    pressure_norm = pressure / (lanes_count * max_pressure_per_lane)

    if hasattr(ts, "get_average_speed"):
        speed = ts.get_average_speed()
    else:
        tot, cnt = 0.0, 0
        for lane in ts.lanes:
            veh = ts.sumo.lane.getLastStepVehicleNumber(lane)
            if veh > 0:
                tot += ts.sumo.lane.getLastStepMeanSpeed(lane) * veh; cnt += veh
        speed = tot / cnt if cnt > 0 else 0.0
    speed_norm = speed / max_speed

    # weights (fairness term removed)
    w_queue, w_wait, w_pressure, w_speed = 1.0, 0.3, 1.5, 3.0
    reward = (- w_queue * queue_norm - w_wait * wait_norm
              - w_pressure * pressure_norm + w_speed * speed_norm)

    component_cache[ts.id] = {"queue": queue, "waiting": waiting,
                              "pressure": pressure, "speed": speed}
    return reward
