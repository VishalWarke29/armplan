"""Measures inverse kinematics, planning and execution. Usage: python -m armplan.run_bench out [scenes]"""
import sys, json, time, os, numpy as np
from .scene import Scene, HOME, random_scene
from . import ik, planner, control

out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
os.makedirs(out, exist_ok=True)
s = Scene(); rep = {"scenes": N, "clearance_m": s.clearance}
med = lambda x: float(np.median(x)) if len(x) else None
p95 = lambda x: float(np.percentile(x, 95)) if len(x) else None

# A. Inverse kinematics on 1,000 reachable poses (taken from random joint settings), no obstacles.
rng = np.random.default_rng(1)
s.set_obstacles(np.tile([0, 0, -5.0], (6, 1)), np.full((6, 3), 0.05))
one = 0; five = 0; its = []; ms = []; perr = []
for _ in range(1000):
    p, R = s.fk(rng.uniform(s.lo, s.hi))
    t = time.perf_counter(); q, ok, it = ik.solve(s, p, R, HOME); ms.append(1000 * (time.perf_counter() - t))
    one += ok
    if ok:
        its.append(it); perr.append(np.linalg.norm(s.fk(q)[0] - p))
    else:
        q, ok, _, _ = ik.solve_with_restarts(s, p, R, HOME, rng, restarts=5)
    five += ok
rep["ik"] = {"targets": 1000, "success_one_start": one / 1000, "success_up_to_5_restarts": five / 1000, "median_iterations": med(its),
             "median_ms_one_start": med(ms), "mean_position_error_mm": float(np.mean(perr) * 1000), "tolerance": "1 mm and 0.01 rad"}
print("ik", rep["ik"], flush=True)

# B + C. Planning and execution in random cluttered scenes.
rows = []
for k in range(N):
    rng = np.random.default_rng(1000 + k)
    centers, halves = random_scene(s, rng)
    while True:   # goal: a pose reached by a collision-free arm setting, found by inverse kinematics
        p, R = s.fk(rng.uniform(s.lo, s.hi))
        if p[2] < 0.05:
            continue
        goal, ok, tries, _ = ik.solve_with_restarts(s, p, R, HOME, rng, restarts=10, collision_free=True)
        if ok:
            break
    row = {"scene": k, "ik_tries": tries, "direct_line_free": bool(s.edge_free(HOME, goal))}
    for name, fn in (("rrt_connect", planner.rrt_connect), ("rrt", planner.rrt)):
        c0 = s.checks
        path, info = fn(s, HOME, goal, np.random.default_rng(5000 + k), time_limit=5.0)
        row[name] = {"solved": path is not None, "seconds": info["seconds"], "iters": info["iters"], "collision_checks": s.checks - c0,
                     "length_rad": planner.length(path) if path else None}
        if name == "rrt_connect":
            best = path
    if best is not None:
        t = time.perf_counter(); short = planner.shortcut(s, best, np.random.default_rng(9000 + k)); row["shortcut_seconds"] = time.perf_counter() - t
        row["length_after_shortcut_rad"] = planner.length(short); row["waypoints"] = len(short)
        row["verified_free_at_0.005rad"] = all(s.edge_free(a, b, step=0.005) for a, b in zip(short[:-1], short[1:]))
        row["exec"] = control.execute(s, short)
        for payload in (2.0,):
            for ctl in ("computed_torque", "computed_torque_integral", "pd_gravity"):
                r = control.execute(s, short, controller=ctl, payload_kg=payload)
                row[f"exec_{ctl}_{payload:g}kg"] = {x: r[x] for x in ("rms_joint_error_rad", "peak_joint_error_rad", "final_joint_error_rad", "touched", "steps_at_torque_limit")}
        row["exec_pd_gravity_0kg"] = {x: v for x, v in control.execute(s, short, controller="pd_gravity").items() if x in ("rms_joint_error_rad", "peak_joint_error_rad", "final_joint_error_rad", "touched")}
    rows.append(row)
    if k % 25 == 24:
        print("scene", k + 1, flush=True)

hard = [r for r in rows if not r["direct_line_free"]]
def plan_stats(name, rs):
    ok = [r[name] for r in rs if r[name]["solved"]]
    return {"solved": len(ok), "of": len(rs), "median_seconds": med([o["seconds"] for o in ok]), "p95_seconds": p95([o["seconds"] for o in ok]),
            "median_collision_checks": med([o["collision_checks"] for o in ok]), "median_length_rad": med([o["length_rad"] for o in ok])}
done = [r for r in rows if "exec" in r]
both = [r for r in hard if r["rrt_connect"]["solved"] and r["rrt"]["solved"]]
def ex(key):
    v = [r[key] for r in done]
    return {"runs": len(v), "median_rms_joint_error_mrad": 1000 * med([x["rms_joint_error_rad"] for x in v]),
            "worst_peak_joint_error_mrad": 1000 * max(x["peak_joint_error_rad"] for x in v),
            "worst_final_joint_error_mrad": 1000 * max(x["final_joint_error_rad"] for x in v), "runs_that_touched_something": int(sum(x["touched"] for x in v))}
rep.update({
    "scenes_where_straight_line_is_blocked": len(hard),
    "planning_all_scenes": {n: plan_stats(n, rows) for n in ("rrt_connect", "rrt")},
    "planning_blocked_scenes": {n: plan_stats(n, hard) for n in ("rrt_connect", "rrt")},
    "blocked_scenes_solved_by_both": {"count": len(both), "median_seconds_rrt_connect": med([r["rrt_connect"]["seconds"] for r in both]), "median_seconds_rrt": med([r["rrt"]["seconds"] for r in both])},
    "shortcut": {"median_length_before_rad": med([r["rrt_connect"]["length_rad"] for r in hard if "exec" in r]),
                 "median_length_after_rad": med([r["length_after_shortcut_rad"] for r in hard if "exec" in r]),
                 "median_seconds": med([r["shortcut_seconds"] for r in done]), "paths_verified_free_at_0.005rad": int(sum(r["verified_free_at_0.005rad"] for r in done)), "paths": len(done)},
    "execution": {"computed_torque_no_payload": ex("exec"), "pd_gravity_no_payload": ex("exec_pd_gravity_0kg"),
                  "computed_torque_2kg_unknown_payload": ex("exec_computed_torque_2kg"), "pd_gravity_2kg_unknown_payload": ex("exec_pd_gravity_2kg"), "computed_torque_integral_2kg_unknown_payload": ex("exec_computed_torque_integral_2kg"),
                  "median_duration_s": med([r["exec"]["duration_s"] for r in done]), "max_torque_share_of_limit": max(r["exec"]["torque_peak_share_of_limit"] for r in done),
                  "sim_steps_total": int(sum(r["exec"]["steps"] for r in done)) * 5},
})
json.dump(rep, open(f"{out}/report.json", "w"), indent=1); json.dump(rows, open(f"{out}/scenes.json", "w"))
print(json.dumps({k: v for k, v in rep.items() if k != "ik"}, indent=1))
