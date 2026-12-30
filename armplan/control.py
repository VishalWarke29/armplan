"""Time-scale a joint path and track it in the simulator with a computed-torque controller."""
import numpy as np, mujoco
from .scene import TORQUE_LIMIT

PD_KP = np.array([600.0, 600, 600, 600, 250, 150, 50])
PD_KD = np.array([50.0, 50, 50, 50, 30, 25, 15])


def quintic(s):
    """Smooth 0..1 profile with zero speed and acceleration at both ends. Returns (pos, vel, acc) in units of s."""
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4, 60 * s - 180 * s**2 + 120 * s**3


def trajectory(path, v_max=1.0, a_max=2.5):
    """Each straight segment is run with a quintic profile, stopping at every waypoint, so the arm stays on the checked path."""
    segs = []
    for a, b in zip(path[:-1], path[1:]):
        dist = np.abs(b - a).max()
        T = max(1.875 * dist / v_max, np.sqrt(5.7735 * dist / a_max), 0.05)   # quintic peak speed 1.875/T, peak acc 5.7735/T^2
        segs.append((a, b, T))
    ends = np.cumsum([T for _, _, T in segs])

    def at(t):
        k = min(int(np.searchsorted(ends, t, side="right")), len(segs) - 1)
        a, b, T = segs[k]
        s = np.clip((t - (ends[k] - T)) / T, 0, 1)
        p, v, acc = quintic(s)
        return a + (b - a) * p, (b - a) * v / T, (b - a) * acc / T**2

    return at, float(ends[-1])


def execute(scene, path, kp=400.0, kd=40.0, ki=2000.0, settle=1.0, controller="computed_torque", payload_kg=0.0, **kw):
    """Runs the path in the simulator. Returns tracking errors, torque use and whether the arm touched anything.

    payload_kg adds a mass at the hand that the controller does not know about: the simulated arm carries it,
    the controller's model does not. controller is "computed_torque", "computed_torque_integral" (adds an
    integral of the joint error, which removes the steady error an unknown load causes) or "pd_gravity"
    (joint PD plus gravity and Coriolis terms from the model).
    """
    m, d = scene.model, scene.data
    nominal = scene.nominal_data
    hand = m.site_bodyid[scene.site]
    mass0, inertia0 = m.body_mass[hand], m.body_inertia[hand].copy()
    if payload_kg:
        m.body_mass[hand] = mass0 + payload_kg
        m.body_inertia[hand] = inertia0 + payload_kg * 2e-3      # a compact payload
        mujoco.mj_setConst(m, d)
    at, T = trajectory(path, **kw)
    mujoco.mj_resetData(m, d)
    mocap = d.mocap_pos.copy()
    d.mocap_pos[:] = mocap
    d.qpos[:7] = path[0]; d.qvel[:] = 0
    steps = int((T + settle) / m.opt.timestep)
    integral = np.zeros(7)
    err2 = 0.0; peak = 0.0; tau_peak = np.zeros(7); touched = False; min_dist = np.inf; saturated = 0
    for k in range(steps):
        t = k * m.opt.timestep
        q_des, v_des, a_des = at(min(t, T))
        if t > T:
            v_des = a_des = np.zeros(7)
        mujoco.mj_forward(m, d)
        e, ed = q_des - d.qpos[:7], v_des - d.qvel[:7]
        # The controller only sees joint positions and speeds, and uses the nominal model (no payload).
        nominal.qpos[:7] = d.qpos[:7]; nominal.qvel[:7] = d.qvel[:7]
        if controller.startswith("computed_torque"):
            nominal.qacc[:7] = a_des + kp * e + kd * ed       # torque that gives this acceleration on the nominal model
            if controller.endswith("integral"):
                integral += e * m.opt.timestep
                nominal.qacc[:7] += ki * integral
        else:
            nominal.qacc[:7] = 0                              # gravity and Coriolis only; PD added below
        mujoco.mj_inverse(scene.nominal_model, nominal)
        tau = nominal.qfrc_inverse[:7].copy()
        if not controller.startswith("computed_torque"):
            tau += PD_KP * e + PD_KD * ed
        if np.any(np.abs(tau) > TORQUE_LIMIT):
            saturated += 1
        tau = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        d.qfrc_applied[:7] = tau
        for i in range(d.ncon):
            min_dist = min(min_dist, d.contact[i].dist)
            if d.contact[i].dist < 0:
                touched = True
        err2 += float(e @ e); peak = max(peak, float(np.abs(e).max())); tau_peak = np.maximum(tau_peak, np.abs(tau))
        mujoco.mj_step(m, d)
    final = float(np.abs(path[-1] - d.qpos[:7]).max())
    d.qfrc_applied[:] = 0
    if payload_kg:
        m.body_mass[hand] = mass0; m.body_inertia[hand] = inertia0
        mujoco.mj_setConst(m, d)
    return {"duration_s": T, "rms_joint_error_rad": float(np.sqrt(err2 / steps / 7)), "peak_joint_error_rad": peak,
            "final_joint_error_rad": final, "touched": touched, "closest_m": float(min_dist),
            "torque_peak_share_of_limit": float((tau_peak / TORQUE_LIMIT).max()), "steps_at_torque_limit": saturated, "steps": steps}
