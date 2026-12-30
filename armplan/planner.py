"""Joint-space planners: RRT-Connect (two trees) and plain RRT (one tree, goal bias), plus shortcut smoothing."""
import time, numpy as np


class Tree:
    def __init__(self, root):
        self.q = [np.array(root)]; self.parent = [-1]

    def nearest(self, x):
        return int(np.argmin(((np.asarray(self.q) - x) ** 2).sum(1)))

    def add(self, x, parent):
        self.q.append(x); self.parent.append(parent); return len(self.q) - 1

    def path_to(self, i):
        out = []
        while i >= 0:
            out.append(self.q[i]); i = self.parent[i]
        return out[::-1]


def _steer(a, b, step):
    d = b - a; n = np.linalg.norm(d)
    return b.copy() if n <= step else a + d * (step / n)


def _extend(scene, tree, target, step, greedy):
    """Grows the tree toward target. Returns (index of the last node added or None, reached target?)."""
    i = tree.nearest(target); last = None
    while True:
        new = _steer(tree.q[i], target, step)
        if not scene.edge_free(tree.q[i], new):
            return last, False
        i = last = tree.add(new, i)
        if np.allclose(new, target):
            return last, True
        if not greedy:
            return last, False


def rrt_connect(scene, start, goal, rng, step=0.3, max_iters=4000, time_limit=10.0):
    t0 = time.perf_counter()
    if scene.edge_free(start, goal):
        return [np.array(start), np.array(goal)], {"iters": 0, "direct": True, "seconds": time.perf_counter() - t0}
    a, b = Tree(start), Tree(goal); a_is_start = True
    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_limit:
            break
        x = rng.uniform(scene.lo, scene.hi)
        ia, _ = _extend(scene, a, x, step, greedy=False)
        if ia is not None:
            ib, reached = _extend(scene, b, a.q[ia], step, greedy=True)
            if reached:
                pa, pb = a.path_to(ia), b.path_to(ib)
                path = pa + pb[::-1][1:] if a_is_start else pb + pa[::-1][1:]
                return path, {"iters": it, "direct": False, "seconds": time.perf_counter() - t0}
        a, b = b, a; a_is_start = not a_is_start
    return None, {"iters": it, "direct": False, "seconds": time.perf_counter() - t0}


def rrt(scene, start, goal, rng, step=0.3, max_iters=4000, time_limit=10.0, goal_bias=0.1):
    t0 = time.perf_counter()
    if scene.edge_free(start, goal):
        return [np.array(start), np.array(goal)], {"iters": 0, "direct": True, "seconds": time.perf_counter() - t0}
    t = Tree(start)
    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_limit:
            break
        x = np.array(goal) if rng.random() < goal_bias else rng.uniform(scene.lo, scene.hi)
        i, _ = _extend(scene, t, x, step, greedy=False)
        if i is not None and np.linalg.norm(t.q[i] - goal) <= step and scene.edge_free(t.q[i], goal):
            return t.path_to(i) + [np.array(goal)], {"iters": it, "direct": False, "seconds": time.perf_counter() - t0}
    return None, {"iters": it, "direct": False, "seconds": time.perf_counter() - t0}


def length(path):
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


def shortcut(scene, path, rng, tries=150):
    """Replaces stretches of the path by straight lines when the line is collision-free."""
    path = [np.array(p) for p in path]
    for _ in range(tries):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if scene.edge_free(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    return path
