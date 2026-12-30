"""Franka Panda arm in MuJoCo with movable box obstacles and a collision checker."""
import os, numpy as np, mujoco

N_OBS = 6
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
TORQUE_LIMIT = np.array([87.0, 87, 87, 87, 12, 12, 12])


def model_dir():
    d = os.environ.get("PANDA_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "franka_emika_panda")
    if not os.path.exists(os.path.join(d, "panda_nohand.xml")):
        raise FileNotFoundError("Panda model not found. Run ./fetch_model.sh or set PANDA_DIR.")
    return d


class Scene:
    """One arm, N_OBS boxes. Boxes are placed per scene by size and position."""

    def __init__(self, clearance=0.02):
        d = model_dir()
        boxes = "".join(
            f'<body name="obs{i}" mocap="true" pos="0 0 -5"><geom name="obs{i}" type="box" size="0.05 0.05 0.05" rgba="0.8 0.3 0.2 1"/></body>'
            for i in range(N_OBS))
        xml = f'<mujoco><include file="panda_nohand.xml"/><worldbody>{boxes}</worldbody></mujoco>'
        path = os.path.join(d, "_armplan_scene.xml")
        with open(path, "w") as f:
            f.write(xml)
        self.model = mujoco.MjModel.from_xml_path(path)
        self.nominal_model = mujoco.MjModel.from_xml_path(os.path.join(d, "panda_nohand.xml"))   # what the controller knows
        self.nominal_data = mujoco.MjData(self.nominal_model)
        os.remove(path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.obs_geom = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs{i}") for i in range(N_OBS)])
        self.obs_mocap = np.array([m.body_mocapid[m.geom_bodyid[g]] for g in self.obs_geom])
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.lo, self.hi = m.jnt_range[:7, 0].copy(), m.jnt_range[:7, 1].copy()
        self.clearance = clearance
        m.geom_margin[self.obs_geom] = clearance      # contacts are reported when closer than this
        # The built-in position actuators are switched off: torques are applied directly.
        m.actuator_gainprm[:] = 0
        m.actuator_biasprm[:] = 0
        self.checks = 0

    def set_obstacles(self, centers, half_sizes):
        for k in range(N_OBS):
            self.model.geom_size[self.obs_geom[k]] = half_sizes[k]
            self.data.mocap_pos[self.obs_mocap[k]] = centers[k]
        self.model.geom_rbound[self.obs_geom] = np.linalg.norm(self.model.geom_size[self.obs_geom], axis=1)
        self.model.geom_aabb[self.obs_geom, 3:] = self.model.geom_size[self.obs_geom]

    def min_distance(self, q):
        """Signed distance of the closest reported contact (inf when nothing is within the clearance)."""
        d = self.data
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_collision(self.model, d)
        self.checks += 1
        return min((d.contact[i].dist for i in range(d.ncon)), default=np.inf)

    def in_collision(self, q):
        """True when the arm is within `clearance` of a box or of itself, or outside its joint limits."""
        if np.any(q < self.lo) or np.any(q > self.hi):
            return True
        return self.min_distance(q) < np.inf

    def edge_free(self, a, b, step=0.02):
        n = max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1)
        return not any(self.in_collision(a + (b - a) * t) for t in np.linspace(0, 1, n)[1:])

    def fk(self, q):
        d = self.data
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()


def random_scene(scene, rng):
    """Boxes in the space in front of the arm; none may touch the arm at HOME."""
    while True:
        c = np.column_stack([rng.uniform(0.25, 0.75, N_OBS), rng.uniform(-0.5, 0.5, N_OBS), rng.uniform(0.1, 0.9, N_OBS)])
        h = rng.uniform(0.04, 0.12, (N_OBS, 3))
        scene.set_obstacles(c, h)
        if not scene.in_collision(HOME):
            return c, h
