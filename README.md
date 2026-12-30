# ArmPlan: collision-free motion planning and control for a 7-joint robot arm

A Franka Panda arm in the MuJoCo simulator has to move its hand to a target pose through a space
with six random boxes, without touching anything. This repo does the whole chain and measures it:
inverse kinematics, path planning, path shortening, and a torque controller that follows the path.

Everything here runs in simulation. No real robot was used.

## What is in it

| Part | File | What it does |
|---|---|---|
| Scene and collision check | `armplan/scene.py` | Panda model from MuJoCo Menagerie, six movable boxes, a check that treats anything closer than 2 cm (to a box or to the arm itself) as a collision |
| Inverse kinematics | `armplan/ik.py` | Damped least squares on the 6-D pose error with joint limits and random restarts |
| Planning | `armplan/planner.py` | RRT-Connect (two trees) and plain RRT (one tree) in the 7 joint angles, and shortcut smoothing |
| Control | `armplan/control.py` | Quintic timing along each straight piece, then torque control at 500 Hz: computed torque, computed torque with an integral term, and joint PD with gravity terms |
| Benchmark | `armplan/run_bench.py` | 1,000 pose targets and 200 random scenes, fixed seeds |

## Results (`out/report.json`)

**Inverse kinematics**, 1,000 reachable poses, tolerance 1 mm and 0.01 rad:

| | |
|---|---|
| Solved from one start | 79.2% |
| Solved with up to 5 random restarts | 96.9% |
| Median iterations / time | 13 / 0.6 ms |

**Planning**, 200 random scenes. In 93 of them the straight line to the goal is blocked:

| On the 93 blocked scenes | RRT-Connect | Plain RRT |
|---|---|---|
| Solved within 5 s | 93 of 93 | 79 of 93 |
| Median time | 6.8 ms | 34 ms |
| Median collision checks | 309 | 1,392 |

On the 79 scenes both solved, RRT-Connect was about 5 times faster (6.5 ms against 34 ms).
Shortcutting cut the median path length from 5.00 to 4.08 rad (18%). All 200 final paths were
re-checked at 0.005 rad steps and were free.

**Execution**, all 200 paths run in the simulator (about 3 million simulation steps in total):

| Controller | Load the controller does not know about | Median tracking error (RMS, per joint) | Worst error at the end | Runs that touched anything |
|---|---|---|---|---|
| Computed torque | none | 0.03 mrad | 0.00 mrad | 0 of 200 |
| Joint PD + gravity terms | none | 0.85 mrad | 0.07 mrad | 0 of 200 |
| Computed torque | 2 kg at the hand | 21 mrad | 86 mrad | 0 of 200 |
| Joint PD + gravity terms | 2 kg at the hand | 10 mrad | 30 mrad | 0 of 200 |
| Computed torque + integral | 2 kg at the hand | 3.0 mrad | 2.1 mrad | 0 of 200 |

Peak torque stayed under 60% of the Panda's joint limits.

## What the numbers do and do not say

- Computed torque is near perfect without a payload because the controller uses the same model as
  the simulator. That row shows the code is right, not that a real arm would track this well.
- The 2 kg rows are the honest test: the simulated arm carries a mass the controller's model does
  not have. Plain computed torque then ends 86 mrad off; the integral term brings that to 2 mrad.
- Boxes do not move while the arm moves, and the arm knows where they are exactly. No camera, no
  sensing noise.
- The path stops at every waypoint (median 4.8 s per move). It is safe, not fast.
- The first version checked paths at 0.05 rad steps; 7 of 200 paths then dipped
  inside the 2 cm clearance when re-checked finely (none touched a box). The check now runs at
  0.02 rad steps and all 200 pass.
- Plain RRT's failures are time-outs at 5 s, not proofs that no path exists.

## Run it

```
pip install mujoco numpy pytest
./fetch_model.sh                       # Panda model (Apache-2.0) from MuJoCo Menagerie
python -m armplan.run_bench out 200    # about 3 minutes on a laptop CPU
python -m pytest -q tests              # 18 tests
```
