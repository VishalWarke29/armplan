"""Inverse kinematics by damped least squares on the 6-D pose error, with joint limits and restarts."""
import numpy as np, mujoco


def pose_error(p, R, p_des, R_des):
    """Position error and rotation error (axis * angle, in the world frame)."""
    Re = R_des @ R.T
    ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
    if ang < 1e-9:
        w = np.zeros(3)
    else:
        w = ang / (2 * np.sin(ang)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return p_des - p, w


def solve(scene, p_des, R_des, q0, max_iters=200, damping=0.05, pos_tol=1e-3, rot_tol=1e-2, step_limit=0.3):
    """Returns (q, ok, iterations)."""
    m, d = scene.model, scene.data
    q = np.array(q0, dtype=float)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for it in range(max_iters):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep, er = pose_error(d.site_xpos[scene.site], d.site_xmat[scene.site].reshape(3, 3), p_des, R_des)
        if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
            return q, True, it
        mujoco.mj_jacSite(m, d, jp, jr, scene.site)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        e = np.concatenate([ep, er])
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        n = np.abs(dq).max()
        if n > step_limit:
            dq *= step_limit / n
        q = np.clip(q + dq, scene.lo, scene.hi)
    return q, False, max_iters


def solve_with_restarts(scene, p_des, R_des, q0, rng, restarts=5, collision_free=False, **kw):
    """First try from q0, then from random joint settings. Returns (q, ok, tries, iterations)."""
    total = 0
    for k in range(restarts + 1):
        start = q0 if k == 0 else rng.uniform(scene.lo, scene.hi)
        q, ok, it = solve(scene, p_des, R_des, start, **kw)
        total += it
        if ok and not (collision_free and scene.in_collision(q)):
            return q, True, k + 1, total
    return q, False, restarts + 1, total
