import os, sys, numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from armplan.scene import Scene, HOME, random_scene, N_OBS, TORQUE_LIMIT
from armplan import ik, planner, control

FAR = np.tile([0, 0, -5.0], (N_OBS, 1)); SMALL = np.full((N_OBS, 3), 0.05)


@pytest.fixture(scope="module")
def scene():
    return Scene()


def clear(s):
    s.set_obstacles(FAR, SMALL)


def wall(s):
    """A box right in front of the hand at HOME, a little further out."""
    p, _ = s.fk(HOME)
    c = FAR.copy(); c[0] = p + np.array([0.0, 0.25, 0.0])
    h = SMALL.copy(); h[0] = [0.3, 0.03, 0.3]
    s.set_obstacles(c, h)


def test_home_is_free_without_boxes(scene):
    clear(scene); assert not scene.in_collision(HOME)


def test_box_at_the_hand_is_a_collision(scene):
    c = FAR.copy(); c[0] = scene.fk(HOME)[0]; scene.set_obstacles(c, SMALL)
    assert scene.in_collision(HOME)


def test_clearance_counts_as_collision(scene):
    p, _ = scene.fk(HOME); c = FAR.copy(); h = SMALL.copy()
    # box whose face is 1 cm from the hand site: inside the 2 cm clearance
    c[0] = p + np.array([0.0, 0.0, 0.05 + 0.01 + 0.107]); scene.set_obstacles(c, h)
    near = scene.min_distance(HOME)
    c[0] = p + np.array([0.0, 0.0, 1.0]); scene.set_obstacles(c, h)
    assert scene.min_distance(HOME) == np.inf and near <= scene.clearance


def test_joint_limits_are_collisions(scene):
    clear(scene); q = HOME.copy(); q[0] = scene.hi[0] + 0.01
    assert scene.in_collision(q)


def test_self_collision_is_found(scene):
    clear(scene); rng = np.random.default_rng(0)
    assert any(scene.in_collision(rng.uniform(scene.lo, scene.hi)) for _ in range(500))


def test_edge_through_a_wall_is_blocked(scene):
    wall(scene); goal = HOME.copy(); goal[0] = 1.2
    assert not scene.in_collision(goal) and not scene.edge_free(HOME, goal)
    clear(scene); assert scene.edge_free(HOME, goal)


def test_pose_error_zero_and_known_angle():
    R = np.eye(3); ep, er = ik.pose_error(np.zeros(3), R, np.array([0.1, 0, 0]), R)
    assert np.allclose(ep, [0.1, 0, 0]) and np.allclose(er, 0)
    a = 0.3; Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(ik.pose_error(np.zeros(3), R, np.zeros(3), Rz)[1], [0, 0, a])


def test_ik_reaches_a_reachable_pose(scene):
    clear(scene); q_true = HOME + np.array([0.3, 0.2, -0.2, 0.3, 0.1, -0.3, 0.2]); p, R = scene.fk(q_true)
    q, ok, it = ik.solve(scene, p, R, HOME)
    p2, R2 = scene.fk(q)
    assert ok and np.linalg.norm(p2 - p) < 1e-3 and np.all(q >= scene.lo) and np.all(q <= scene.hi)


def test_ik_reports_failure_for_unreachable_pose(scene):
    clear(scene); q, ok, it = ik.solve(scene, np.array([3.0, 0, 0]), np.eye(3), HOME, max_iters=50)
    assert not ok


@pytest.mark.parametrize("fn", [planner.rrt_connect, planner.rrt])
def test_planner_goes_around_the_wall(scene, fn):
    wall(scene); goal = HOME.copy(); goal[0] = 1.2
    path, info = fn(scene, HOME, goal, np.random.default_rng(3))
    assert path is not None and not info["direct"]
    assert np.allclose(path[0], HOME) and np.allclose(path[-1], goal)
    assert all(scene.edge_free(a, b, step=0.01) for a, b in zip(path[:-1], path[1:]))


def test_planner_takes_the_straight_line_when_free(scene):
    clear(scene); goal = HOME.copy(); goal[0] = 1.0
    path, info = planner.rrt_connect(scene, HOME, goal, np.random.default_rng(0))
    assert info["direct"] and len(path) == 2


def test_shortcut_is_not_longer_and_stays_free(scene):
    wall(scene); goal = HOME.copy(); goal[0] = 1.2; rng = np.random.default_rng(4)
    path, _ = planner.rrt_connect(scene, HOME, goal, rng); short = planner.shortcut(scene, path, rng)
    assert planner.length(short) <= planner.length(path) + 1e-9
    assert np.allclose(short[0], HOME) and np.allclose(short[-1], goal)
    assert all(scene.edge_free(a, b, step=0.01) for a, b in zip(short[:-1], short[1:]))


def test_quintic_profile_ends():
    for s, want in ((0.0, (0, 0, 0)), (1.0, (1, 0, 0))):
        assert np.allclose(control.quintic(s), want)


def test_trajectory_stays_on_the_path_and_under_the_speed_limit():
    path = [np.zeros(7), np.full(7, 0.5), np.array([0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5])]
    at, T = control.trajectory(path, v_max=1.0, a_max=2.5)
    ts = np.linspace(0, T, 400); vmax = amax = 0
    for t in ts:
        q, v, a = at(t); vmax = max(vmax, np.abs(v).max()); amax = max(amax, np.abs(a).max())
        d = min(np.linalg.norm(np.cross((q - p0)[:3], (p1 - p0)[:3])) for p0, p1 in zip(path[:-1], path[1:]))
        assert d < 1e-9
    assert vmax <= 1.0 + 1e-6 and amax <= 2.5 + 1e-3
    assert np.allclose(at(0)[0], path[0]) and np.allclose(at(T)[0], path[-1])


def test_execution_tracks_and_touches_nothing(scene):
    wall(scene); goal = HOME.copy(); goal[0] = 1.2; rng = np.random.default_rng(5)
    path, _ = planner.rrt_connect(scene, HOME, goal, rng); short = planner.shortcut(scene, path, rng)
    r = control.execute(scene, short)
    assert not r["touched"] and r["final_joint_error_rad"] < 1e-3 and r["rms_joint_error_rad"] < 1e-3
    assert r["torque_peak_share_of_limit"] <= 1.0


def test_unknown_payload_makes_tracking_worse_and_model_is_restored(scene):
    clear(scene); goal = HOME.copy(); goal[1] = 0.6; path = [HOME, goal]
    hand = scene.model.site_bodyid[scene.site]; before = float(scene.model.body_mass[hand])
    a = control.execute(scene, path); b = control.execute(scene, path, payload_kg=2.0)
    assert b["rms_joint_error_rad"] > a["rms_joint_error_rad"]
    assert float(scene.model.body_mass[hand]) == before
    c = control.execute(scene, path)
    assert abs(c["rms_joint_error_rad"] - a["rms_joint_error_rad"]) < 1e-9


def test_random_scene_keeps_home_free(scene):
    for k in range(5):
        random_scene(scene, np.random.default_rng(k)); assert not scene.in_collision(HOME)
