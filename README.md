# Team07 — RoboGoalKeeper: Predictive Ball Interception on a 6-DoF Arm

ROB7103/8103, Autumn 2026. Roman Voronov · Artem Voronov · Konstantin Smirnov · Muhammad Abdullah Sohail

A 6-DoF robot arm that blocks a ball rolled toward it down a table. A fixed camera tracks the ball,
the arm predicts where it will cross an intercept line, and moves its open gripper there so the ball
rolls into the jaw.

The project runs both in **MuJoCo simulation** and on the **real hardware**: a Seeed Studio
[reBot Arm B601-RS](https://github.com/Seeed-Projects/reBot-DevArm) (RobStride motors over CAN) and an
Intel RealSense D435i.

<p align="center">
  <img src="docs/media/sim_demo_forward.gif" alt="Simulated arm intercepting a rolling ball" width="720">
  <br><sub>Simulation: overview, close-up at the intercept line, top view (<a href="docs/media/sim_demo_forward.mp4">mp4</a>)</sub>
</p>

<p align="center">
  <img src="docs/media/real_catch.gif" alt="The real arm blocking and pushing back four rolled balls, seen by the overhead camera" width="480">
  <br><sub>Real arm, 28 Nov 2026 (session 17:43): four rolls in a row at 0.6-0.8 m/s, as the tracking camera sees them. The jaw meets the ball at the line, pushes it back and returns to the middle. Real time.</sub>
</p>

## Status

| part | state |
|---|---|
| Simulation: scripted interception from ground truth | ✅ 100/100 balls caught |
| Simulation: vision in the loop (camera model + classic CV tracker) | ✅ 100/100, 2-3 mm error, robust to 30 fps / 100 ms latency |
| Real arm: CAN link, joint readout, model match | ✅ |
| Real camera: 60 fps stream, located from table markers mapped in the arm's frame | ✅ 0.6 px, touches 1.7 mm |
| Real tracking in shadow mode (arm unpowered) | ✅ tested on the rig |
| Powered: jaw along the intercept line (all joints, motor position mode) | ✅ tested on the rig |
| Actuator system identification (chirps on the real arm, CMA-ES fit of the sim's joint parameters) | ✅ two clean runs and a fit, 28 Nov 2026: joint error on held-out motion 0.40° → 0.22°; the fitted model drives the controller's feed-forward torque |
| Powered: interception of a rolled ball (MIT mode: smooth reference + model feed-forward; optional push back) | ✅ 28 Nov 2026: the jaw within its ±28 mm catch width for 210 of 236 rolls inside its reach over the last seven sessions (best 24 of 25); rolls faster than 1.2 m/s are still mostly missed. [The story](docs/project_story.md) |

## What this repository is, and what it is not

It holds everything that ran: the simulation, the camera-to-arm calibration, the ball tracker, the
real-time planner, the motor control and the actuator identification. It does not hold the recordings
(logs, videos, camera frames): they are written to `outputs/`, which is not in git because camera
frames show people. The two results below can be checked without the arm; everything marked POWERED
needs the hardware listed under *Tested environment*.

Nothing here is learned from data except the 25 actuator parameters in `config/arm_dynamics.json`,
which were fitted to motion recorded on our arm. No pretrained model or dataset is needed.

## Reproduce the results

Setup (Python 3.12, about 2 minutes, no hardware):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**1. Simulation: 100 of 100 balls intercepted** (about 10 s):

```bash
.venv/bin/python scripts/sim/eval_scripted.py --n 100
```

Expected last lines:

```
[forward] ball in gripper (stopped at palm) 100/100, lowest fingertip point 11.4 mm
[forward] passed between fingers 100/100, clean (no fingertip contact) 100/100, trials with arm hitting table/rails 0/100
```

`scripts/sim/eval_tracked.py --n 100` repeats it with the camera model and the tracker in the loop.

**2. Real arm: the jaw at the ball for 210 of 236 rolls** (a few seconds). This needs the recorded
catch logs (`catch_<time>.npz`, 38 MB for all sessions). They are not in the project's own git
repository; in the course submission they are next to the code, in `results/records/hardware/`:

```bash
.venv/bin/python scripts/results/catch_sessions.py ../results/records/hardware
```

Expected last lines:

```
B  baseline: 20 of 31 (65 %)
F  final seven sessions: 210 of 236 (89 %)
```

Above them is one line per session of 28 Nov 2026. The score is the program's own: the middle of the
jaw within 28 mm of where the tracked ball crossed the line. See *Known limits*.

**3. Actuator identification: 0.40° → 0.22°** (a few seconds). Replays the two recorded
identification runs of 28 Nov in the simulator, with the default and with the fitted parameters:

```bash
./rig sysid-fit ../results/records/sysid/20261128_143534 ../results/records/sysid/20261128_144040 \
      --eval config/arm_dynamics.json --out /tmp/sysid_eval
```

Expected: a table of joint errors per motion. The two held-out motions (`multisine_A ... (val)`) read
0.398 and 0.412 in the `mean` column for `nominal`, 0.238 and 0.206 for `fitted`: 0.40° → 0.22° on
average. Without `--eval` the same command repeats the fit itself (about 17 minutes on 15 threads).
[docs/sysid.md](docs/sysid.md)

**4. Unit tests**, no hardware: `./rig test`.

## Tested environment

| | |
|---|---|
| Computer | Apple-silicon Mac, macOS 27.2, Python 3.12.14 |
| Packages | pinned in `requirements.txt` (MuJoCo 4.0.1, NumPy 2.5.5, OpenCV 5.1.0, SciPy 1.18.1, python-can 4.6.1) |
| Arm | Seeed Studio reBot Arm B601-RS, RobStride motors, PEAK PCAN-USB adapter with the PCBUSB library |
| Camera | Intel RealSense D435i on USB 3, colour stream 640×480 at 60 fps |
| Tested | simulation, unit tests and every `./rig` task on this Mac |
| Not tested | Linux and Windows (the simulation scripts have no macOS-specific code; the camera server and CAN setup do); any other arm or camera |

Hardware setup: [docs/real_rig.md](docs/real_rig.md).

In the course submission the same facts, with what was and was not tested, are in
`../environment/README.md`, and the recorded evidence is described in `../results/README.md`.

## Known limits

- **The score is not a count of caught balls.** It is computed from the tracked ball and the measured
  joints. Nobody counted by eye how many balls were stopped or pushed back.
- **No single change is measured alone.** Between the baseline (65 %) and the final sessions (89 %)
  the controller, the wait rule, the detection range, the speed limit, the reach and the ball colour
  all changed. Only the joint tracking error (10.7° → 2.2-3.2° RMS while moving) isolates the controller.
- **One day.** All scored sessions are from 28 Nov 2026, with rolls thrown by hand at whatever speed
  and place they happened to be; the baseline has 31 rolls. Nothing was repeated on a second day.
- **What the total leaves out.** Rolls that crossed beyond the jaw's range along the line (±30 cm,
  ±40 cm from 17:18), one log entry at 10.8 m/s that was not a roll, and a 23-second session with
  4 rolls (17:04, 3 of 4). The script lists all of them.
- **Fast balls.** Above about 1.2 m/s the jaw is still mostly late (2 of 5).
- **Untested on the arm.** The last two commits to the planner and the catch log (the jaw may move
  along the line at 1.0 m/s instead of 0.6; the camera pose in the log) were made after the last
  session. `--face forward` exists and was never compared.
- **Calibration.** The table height beyond ±26 cm on the line is extrapolated.
- The simulation result uses the ball's true state or a modelled camera, and a ball launched by the
  program; it is not evidence for the real arm.

The full account, with what failed: [docs/project_story.md](docs/project_story.md).

## Repository layout

```
eaiproject/                     Python package
  ball_intercept_env.py         MuJoCo env, scripted InterceptPolicy, IK
  ball_tracker.py               camera calibration model + HSV/Kalman ball tracker
  tracked_intercept.py          sim camera model + tracker-driven policy
  real_intercept.py             real rig: camera pose from the table map, tracker setup, real-time planner
  rig_calib.py                  table map: markers and table plane in the arm's frame; camera relocalisation
  rig_report.py, rig_draw.py    calibration report and drawing helpers
  arm.py                        real arm: wrist zero, rest / initial poses, joint limits, position- and MIT-mode control
  robstride.py                  RobStride CAN protocol over PEAK PCAN-USB (with a motor allow-list)
  realsense_client.py           client for the RealSense frame server
  kinematics.py, markers.py     FK from joint readings, ArUco table markers
  sysid/                        actuator system identification (PACE): excitation, logging, CMA-ES fit
scripts/
  sysid/                        collect.py (real arm or --sim), fit.py -> sim_params.json, fake_can_test.py (README.md)
  sim/                          render_demo, eval_scripted, eval_tracked, live_tracking
  real/                         the ./rig tasks (calibrate, check, track, move, catch, ...), camera server
  results/                      catch_sessions.py: the score of every recorded catch session
config/rig_map.json             the table map (written by ./rig calibrate)
rig                             launcher for the real rig: ./rig help
assets/rebot_b601_rs/           arm model (MJCF/URDF/meshes) from Seeed + our scene XML
docs/
  simulation.md                 sim details, env API, results
  real_rig.md                   hardware setup, calibration, powered runs, troubleshooting
  sysid.md                      actuator identification: collecting runs and fitting
  project_story.md              what was done, in order, with numbers and failures
```

## More of the simulation

```bash
.venv/bin/python scripts/sim/render_demo.py --mode forward         # -> outputs/demo_ball_intercept_forward.mp4
.venv/bin/python scripts/sim/live_tracking.py --window             # camera + tracker in the loop, live
```

On a headless Linux machine, prefix rendering commands with `MUJOCO_GL=egl`. More in
[docs/simulation.md](docs/simulation.md).

## Real rig

Everything runs through `./rig`. The full guide, including the macOS-specific camera and CAN setup,
is in [docs/real_rig.md](docs/real_rig.md).

```bash
./rig status             # camera server, CAN adapter, table map, arm poses, ball colour: run it first
./rig arm                # joint states, read only
./rig view               # the camera with the table markers, for aiming it
./rig calibrate          # the table map once (markers + fingertip touches + sweep); daily: wrist zero, ball colour
./rig check              # live check of the calibration
./rig track              # ball tracking and the planned motion, arm NOT powered
./rig move               # POWERED: the jaw along the intercept line at 60 / 35 / 20 mm
./rig catch              # POWERED: the jaw follows the ball
./rig sysid              # POWERED: system identification run (docs/sysid.md); ./rig sysid-fit <run> fits it
```

The table map is committed (`config/rig_map.json`). Daily values, logs and camera frames are
written to `outputs/`, which is git-ignored.

### A new day with a new marker layout

About 40 minutes from bare table to catching. Before you start: arm power on (the motors stay
off), the PCAN-USB adapter plugged in, the camera on a USB 3 port of the Mac, the gripper mounted.
Quit browsers and call apps: one that has the camera open leaves the server without frames
(`./rig status` names it). The arm base may stand turned on the table (ours is turned 90° to the
right): the map works out the turn from where the markers lie, nothing to set.

1. **Markers.** Tape the 4 ArUco markers flat on the table: at least 2 within the arm's reach (they
   get touched), at least 1 more than 0.5 m from the arm base, not in a line, spread out. Keep a
   white margin of 1 cm or more and no tape on the black border.
2. **Camera.** `./rig camera start` (macOS asks for your password), then `./rig view`: every marker
   should be outlined. Close the window with `q`.
3. **Table map**, `./rig calibrate --new` (about 20 min, one window, everything is saved as you go):
   - *1 Views:* arm and hands off the markers, camera still, SPACE. Repeat from 6-8 camera positions:
     left, right, front, low and high, near and far. Then put the camera where it will stay. ENTER.
   - *2 Touch:* support the unpowered arm, rest the **closed** fingertips on the corner circled in
     yellow, SPACE. All 4 corners of every marker you can reach (`n` next marker). ENTER.
   - *3 Sweep:* hold SPACE and slide the closed fingertips slowly over the table until the yellow
     box is 70 % covered. ENTER solves.
   - *Result:* accept reprojection < 1.5 px, touches < 5 mm, sweep < 1.5 mm and no warnings; each
     warning says what to redo (`1`-`3` jump back). ENTER.
4. **Arm and ball** (same window, steps 4 and 5, 2 min):
   - *4 Arm:* open the jaw about 3 cm by hand, both fingertips on the table, fingers tilted forward,
     SPACE, then again at another spot (this is the wrist zero). `n` → **rest**: fold the arm onto
     itself, let go, SPACE. `n` → **initial**: hold the arm above the table, clear of the markers,
     SPACE. ENTER.
   - *5 Ball:* the ball alone on the table, hands away; drag a box around it with the mouse (or
     `a`). Roll it: the ring must follow it and the mask must show only the ball. ENTER saves and
     closes.
5. **Commit the map:** `git add config/rig_map.json && git commit -m "Table map: new marker layout"`.
6. **Simple tests**, arm unpowered:
   - `./rig check`: hands off the markers for the first second. Rest the closed fingertips on a
     marker corner (error < 5 mm), then `b` and the ball on a marker centre (< 5 mm). `q`.
   - `./rig track`: roll the ball a few times. The predicted crossing should land where the ball
     crosses the line; `q` prints the prediction error over the rolls (the open jaw catches within
     ±28 mm).
7. **Powered tests:** `./rig move --heights 60`, ENTER powers the arm, and the jaw passes along the
   intercept line 60 mm above the table: check the printed height with a ruler. Then `./rig move`
   for 60 / 35 / 20 mm.
8. **Catch:** `./rig catch`. Wait for `camera located: OK`, press ENTER in the terminal: the arm goes
   from rest to the initial pose, opens the gripper and waits at the intercept line. Roll the ball.
   `q` in the window brings the arm back to rest and releases it.

**Next days, same markers:** `./rig status` (it marks a wrist zero or ball colour that is not
today's), then `./rig calibrate`, which opens at step 4. Redo the wrist level (the gripper is
remounted daily), press ENTER through the rest, then `./rig catch`. If the camera was moved, there
is nothing to redo: every task locates it from the markers when it starts.

Ctrl+C in the terminal stops any task, like `q`. Details and troubleshooting:
[docs/real_rig.md](docs/real_rig.md).

### Safety

The calibration and check tools open the CAN bus read-only: the wrapper refuses enable, command and
parameter writes to any motor not allowed. The powered tasks ask for ENTER before powering and rely
on limits kept in the motors: `move` uses their position mode with a speed limit and current cap,
`catch` their MIT mode with a torque cap (`--control position` for the position mode). Ctrl+C holds
the arm where it is; ENTER then takes it back to its rest pose and releases it there, and a second
Ctrl+C releases it at once. Joints 2 and 3 carry the arm's weight and drop when released. See
[docs/real_rig.md#powered-runs](docs/real_rig.md#powered-runs).

## How it works

1. **Tracking.** The ball is found by an HSV colour threshold inside the calibrated table area. Its
   centroid is projected onto the plane of the ball centre and filtered by a constant-velocity Kalman
   filter with real frame timestamps. No learned detector; about 1-2 ms per frame.
2. **Prediction.** A straight-line extrapolation gives where the ball crosses the intercept line
   (0.40 m down the table from the arm base); the arrival time counts the slowdown of a rolling
   ball (0.20 m/s², measured on the rig).
3. **Planning.** The open jaw (fingertips 20 mm above the table, tilted 30° down, turned to face the
   ball) is moved along the line with rate limits. Damped least-squares IK in the MuJoCo model gives
   the joint targets. On the real arm a step along the line is shortened when a joint would have to
   turn faster than its limit, so every target stays a pose on the line at the planned height.
4. **Calibration (real rig).** A one-time table map holds the ArUco markers and the table plane in
   the arm's frame, fitted to camera views, fingertip touches on marker corners and a fingertip sweep
   of the table. Heights measured with the arm's own readings cancel its model's height bias. The
   camera is then located from the markers wherever it stands.

## Contributing

- Branch from `main`, keep pull requests focused, and describe how you tested the change (sim run,
  hardware run, or both).
- Don't commit anything from `outputs/`: camera frames can show people in the lab.
- Hardware changes: check with `./rig arm` (read only) first, and never bypass the motor allow-list
  in `RobStrideBus`.

## Credits and licenses

- Who did what: Abdullah Sohail, the MuJoCo environment, scripted policy, ball tracker and first
  real-rig scripts; Artem Voronov, the actuator identification (excitation, 200 Hz logging, replay,
  CMA-ES fit) and the poster; Roman Voronov, calibration, motor control, planner and the sessions on
  the rig; Konstantin Smirnov, worksheets and table markers. Roman's part was written with an AI
  coding assistant (Claude Code); those commits carry a `Co-Authored-By` line.
- Code in this repository: [MIT](LICENSE).
- The identification follows the first part of PACE ([arXiv:2509.06342](https://arxiv.org/abs/2509.06342): excite, replay in the simulator, fit actuator
  parameters with CMA-ES); the fit uses the `cmaes` package. Simulation: MuJoCo. Markers: OpenCV ArUco.
- Arm model (MJCF, URDF, meshes): [Seeed-Projects/reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)
  and the RS digital-twin repositories listed in `assets/rebot_b601_rs/source.json`, under
  CERN-OHL-W-2.0 (`assets/rebot_b601_rs/LICENSE_reBot-DevArm`). Wrist-camera assets keep their own
  licences in `assets/rebot_b601_rs/mjcf/licenses/`.
- Motor protocol details follow Seeed's `reBotArm_control_py` and RobStride's documentation.
- PCAN on macOS: [PCBUSB library](https://www.mac-can.com) (separate download, non-commercial use).
