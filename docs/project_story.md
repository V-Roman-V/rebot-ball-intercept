# The project story: a robot arm that blocks a rolling ball

This is the development record of the project: what was built, which problems appeared on the way, and
what was changed to solve each of them. The numbers come from the logs recorded on the rig on 25, 27 and
28 November 2026. Where a fact was not recorded, the text says "unknown".

## 1. The project in one paragraph

A six-joint reBot B601-RS arm (RobStride motors on a CAN bus) stands at the end of a table. A RealSense
D435i camera looks down on the table. Someone rolls a ball towards the arm by hand. The program finds the
ball in each camera picture, predicts where it will cross an **intercept line** 40 cm in front of the arm's
base, and moves the open gripper ("the jaw") to that point before the ball arrives. In the last version the
jaw then pushes the ball back up the table towards the centre and returns to the middle of the line. The
same task runs in a MuJoCo simulation.

**Headline numbers:**

| | |
|---|---|
| First scored real session (27 Nov) | jaw at the ball for 23 of 26 rolls inside the reach; every roll faster than 0.6 m/s missed |
| Baseline of 28 Nov (same controller) | 20 of 31 (65 %) |
| Final seven sessions of 28 Nov | 210 of 236 (89 %) at a median ball speed of 0.7-0.8 m/s |
| Best single sessions | 24 of 25 and 59 of 65 |
| Rolls at 0.9-1.2 m/s | 0 of 2 before, 18 of 23 after |
| How far the motors trail what they are sent, while moving | 10.7 deg RMS before feed-forward, 2.2-3.2 deg after |
| Simulated against real joint angle on held-out motion | 0.40 deg with the default model, 0.22 deg with the fitted one |
| Camera calibration (three days) | markers 0.33-0.64 px, fingertip touches 1.1-3.0 mm in the table plane |

"Jaw at the ball" means: when the ball crossed the line, the middle of the jaw was within 28 mm of it (half
the open jaw). It is the score the program computes from the tracked ball and the measured joints.

Paths under `outputs/` name the recorded data, which is not part of the code repository. In the course
submission the same files are under `results/`: `outputs/hardware`, `outputs/sysid` and
`outputs/rig_calib` are `results/records/hardware`, `sysid` and `rig_calib`, and `outputs/poster` is
`results/derived`.

## 2. The team

| Person | Part |
|---|---|
| Abdullah Sohail | The MuJoCo environment, the scripted interception policy, the ball tracker and the first real-rig scripts |
| Artem Voronov | Actuator system identification: excitation motions, logging at 200 Hz, the simulator replay and the CMA-ES fit; the poster |
| Konstantin Smirnov | Filling in the project worksheets, preparing the ArUco markers, helping with the experiments on the rig |
| Roman Voronov | The real arm: camera-to-arm calibration, control of the motors, the real-time planner, the sessions on the rig |

## 3. The starting point: a working simulation

The project began in simulation: the arm and the table in MuJoCo, a scripted policy that intercepts from
the true ball state, and a version with a simulated camera and a classic tracker (colour threshold and a
Kalman filter). Both intercept 100 of 100 balls, with 2-3 mm error when vision is in the loop
(`docs/simulation.md`). The first tools for the real motors and the camera were written alongside.

The second building block was the identification pipeline (`docs/sysid.md`), which follows the first part
of PACE: drive the real joints through chirps and multisines, replay the same commands in the simulator,
and let CMA-ES search the actuator parameters until the simulated joints move like the real ones.

Everything after this point is about making the same task work on the real arm.

## 4. Problem: where is the camera, seen from the arm?

The planner works in the arm's frame; the camera sees pixels. The camera stands on a tripod that gets
bumped and is set up anew each day, so the calibration had to survive camera moves.

**The solution** (`eaiproject/rig_calib.py`, guide in `docs/real_rig.md`). Four printed ArUco markers are
taped to the table. Once per table layout, `./rig calibrate` collects three kinds of data with the motors
off:

1. pictures of the table from six or seven camera positions;
2. the fingertip placed by hand on marker corners (the arm is moved by hand; its joint angles give the
   fingertip's position);
3. the fingertip slid over the table, which gives the table's plane.

One robust least-squares solve then finds the marker positions, the table plane and every camera pose
together, all in the frame of the arm's own kinematic model. After that the camera is located from the
markers alone at every start, and a watchdog notices if it is moved.

Two details mattered. Marker corners are refined by fitting lines to the marker's edges, because OpenCV's
corner refinement pulls corners inward; and markers the detector misses are searched where the map says
they must be.

| Day | Markers in the pictures | Corner touches (in the table plane) | Table sweep |
|---|---|---|---|
| 25 Nov | 0.64 px | 1.7 mm | 1.4 mm |
| 27 Nov | 0.35 px | 1.1 mm | 1.0 mm |
| 28 Nov | 0.33 px | 3.0 mm | 1.0 mm |

**What was tried and dropped.**

- *Prescribed wrist angles.* The first version told the operator to hold the gripper at a set tilt and
  roll, and checked it. It reported "off by 118 degrees" for a correctly held gripper, because the real
  wrist's zero is rotated by 13-15 deg against the model. The setup now assumes nothing about joint
  angles; the wrist zero is measured in a ten-second daily step, since the gripper is remounted every day.
- *A tip offset.* To explain a few millimetres of height disagreement, a constant offset of the contact
  point was added to the solve. On the real data it fitted the heights but bent the marker layout (touch
  error in the plane 1.74 -> 2.36 mm), so it was removed. The disagreement depends on the arm's pose: it
  is in the joints, about 1-2 mm at the blocking pose.
- *Software safety checks* (contact detection by motor current, route clearance checks, a command leash).
  They worked for the first powered motion but slowed every start. They were replaced by a minimal rule:
  the motors' own limits, ENTER before powering, and Ctrl+C holds the arm.

The first powered motion on the real arm was a single pass of the jaw along the intercept line 60 mm above
the table.

## 5. The first day of catching (27 Nov)

The table and arm were set up in a new place, with the arm's base turned 90 degrees to the right of the
table. Much of the first hour went into problems nobody had planned for:

| Problem | Fix |
|---|---|
| The camera server would not start while a browser held the camera | The status check names the program that holds it |
| Switching the camera's picture size froze the Mac | Everything stays at 640x480; the calibration still solved at 0.35 px |
| Every tool assumed the table lay straight ahead of the base | The base turn is read from the marker map |
| A test move swung the base joint 357 degrees the long way round | Angles are taken to the nearest equivalent inside the joint's limits |
| There was no quick way to set the ball's colour at the rig | The colour is picked with a mouse click on the ball |

**Problem: the arm shakes.** In the first three sessions the motors ran in their own position mode. The
arm caught balls, but it shook, overshot, and at times hit the table through inertia.

**Fix: MIT control.** The position mode was replaced by the motor's "MIT" mode, in which the motor computes

    torque = kp (q_target - q) + kd (qdot_target - qdot) + torque_feedforward

with the simulation's gains (kp 80/100/100/35/25/18, kd 8/10/10/4/3/2.5) and the model's gravity torque as
feed-forward. In the next session the arm moved visibly more smoothly, without shaking. Scored afterwards
from the log: the jaw within 28 mm for 23 of 26 rolls inside the reach. The misses were all balls faster
than 0.6 m/s, missed by 61-77 mm: the arm trailed its target by 11-14 deg and a speed limit clipped the
rest. Speed became the next problem (section 8).

## 6. Problem: an identification that fitted a logging fault

The identification code ran on the real arm for the first time on 27 Nov. Its data check said "DATA OK"
and the first fit finished during the session.

Put into the simulator and compared with a real catch log, the fitted model was *worse* than the default
one (3-5 deg against about 1 deg). A second fit on both runs was worse still, with a "command delay" of
49-74 ms and rotor inertias at the edge of the search box. Accepting such a model because it made the
simulated arm look slower, like the real one, would have missed the point: the goal is a simulator that
behaves like the real robot.

A short series of tests followed. The gap looked like a delay; the delay was too long to be real; then it
turned out to **grow during a run**, about 1.2 ms per second, the same for every joint. The cause was in
the logging: each cycle read six replies and never emptied the adapter's receive queue, so the log paired
each command with ever older feedback, up to 190 ms old at the end of a run
(`outputs/poster/fig_sysid_logging_lag.png`). The fits had explained a logging fault with physics.

**Fix.** With the lag taken out of the time stamps, a refit gave sane values (delay 5.9 ms) and beat the
default model on the real catch, which confirmed the cause. The proper fix was to empty the queue before
each command and to record new data.

The same evening the planner was simplified: joint limits are enforced by construction instead of a
route check; a five-state ball model that added nothing was replaced by one constant (the ball slows by
about 0.2 m/s^2, used for the arrival time); markers that flicker at 640x480 are searched at twice the
size; a catch-like excitation motion (`steps_A`) was added to the identification; and each roll is scored
at the line.

## 7. Problem: the fix dropped the arm (28 Nov)

The first identification run with the new queue handling stopped after 20 seconds with "no feedback from
joint 2 for 50 ms", switched the motors off, and the raised arm dropped onto the table. Yesterday's fix
was the cause: on this Mac the CAN adapter delivers replies in 1 ms steps, 3-4 ms after the send; replies
that arrived just after the 4 ms wait were emptied from the queue as "old" before the next command, so a
healthy joint looked silent.

**Fix.** Two requirements were set: no failure may suddenly drop the arm, and the logging must be
verified on the real arm without commanding it. Late replies are now used in the next cycle; on any
failure the motors keep holding the last command and only the operator releases them; and a listen-only
mode runs the exchange with the motors off. The listening test and a short powered run showed 0.00 %
missing feedback. The rule "a failure never drops the arm" holds for every powered script.

**Clean data and the fit.** The arm had been moved, so the table map, wrist zero and poses were made
again. Two full identification runs followed, one at normal speed and one 1.5 times faster with a higher
torque cap, both clean: the logged lag no longer grows. CMA-ES on both runs, with the multisine of each
held out, took about 17 minutes (`config/arm_dynamics.json`):

| Joint | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| rotor inertia, kg m^2 | 0.054 | 0.168 | 0.117 | 0.009 | 0.006 | 0.005 |
| damping, N m s/rad | 0.20 | 0.18 | 0.22 | 0.07 | 0.00 | 0.13 |
| dry friction, N m | 0.13 | 0.20 | 0.37 | 0.20 | 0.22 | 0.13 |

Command delay 0.6 ms (the faulty logs had said 49-74 ms). Simulated against real joint angle on the
held-out motion: 0.40 deg -> 0.22 deg (`outputs/poster/fig_sysid_fit_error.png`).

A fitted simulator does not by itself make the real arm better. The identification had to earn its place
on the arm, and it did so in the next step, as the model behind the controller's feed-forward torque.

## 8. Problem: the arm is too slow

**Baseline.** The first long session of 28 Nov: 33 rolls, 20 of the 31 inside the reach with the jaw at
the ball. While moving, the joints trailed their targets by 10.7 deg RMS (17 deg at the 95th percentile).
With only a position error to act on, a motor must fall behind before it pushes.

**Fix 1: send the target's speed.** The MIT law has a speed term; it had been fed zero. Sending the
target's speed cut the lag to 3.3 deg, and the next session caught 11 of 13.

**New problem: the jaw jerks** from side to side near the crossing point. The speed was the raw difference
between two camera ticks of a noisy target. Smoothing it over 60 ms removed the jerk.

**Fix 2: model feed-forward.** The planner's target now passes through a smooth **reference** (a
critically damped second-order filter with an acceleration limit per joint). The arm is sent the
reference's angle, its speed, and the torque the fitted model says that motion needs:

    torque_ff = M(q) a + Coriolis and gravity + J_rotor a + damping v + friction sign(v)

The same parameters also give each joint's natural frequency sqrt(kp/J) and damping ratio. The wrist
joints came out heavily over-damped; the gains were left alone.

**A wrong test.** The first study in simulation showed feed-forward as *worse*. The study itself was at
fault: it paired the reference of one tick with the acceleration of another. A direct check, that the
model torque makes the simulated arm follow a smooth motion exactly, exposed the error.

**A session that went wrong.** The first session with model feed-forward was worse than before: more
jerk, slower, 12 of 17. The log showed that after 33 seconds the control loop fell from 57 to about 10 Hz,
and the code capped the reference's time step at 40 ms, so the reference ran at 40 % of real speed. The
cap was replaced by the real elapsed time. The loop slowed because macOS throttles a program whose
window is not in front on the screen; the catch window has to stay on top during a session.

**Result.** From the next session on the controller followed its reference within 2.2-3.2 deg in every
session (`outputs/poster/fig_tracking_error.png`, `fig_one_move_before_after.png`).

## 9. Problem: with the arm following, the misses move to the camera

In the next two sessions (16 of 19, 15 of 21) the misses had other causes:

- **The detector lost the ball at times.** The colour range was set again (a first attempt was too wide
  and was narrowed), and the tracked area was extended to 1.2 m up the table and 0.5 m to each side.
- **At the moment of release the first prediction pointed the wrong way**, and the arm set off towards
  it. The simplest possible rule was chosen, with no assumed speeds: if the ball starts far up the table,
  the planner waits a moment (0.3 s at first, 0.2 s in the final code) for the real roll before following.

Result: 25 of 29, including a few deliberately bounced balls at the end.

## 10. Problem: smooth, but late

The smooth reference trailed long moves by about 2.5 cm. The first idea, smoothing only near the target,
was tried in simulation and did not work. What worked was to feed the reference the target's own smoothed
speed, so it does not fall behind a moving target, and zero when the target stands. The joint speed limit
went from 3 to about 4 rad/s. Result: 28 of 32 at a median ball speed of 0.76 m/s, with 23 of 26 for
balls of 0.6 m/s and faster.

One more observation on the rig: when the target itself jumps, the arm follows it fast. The predicted
crossing point is now smoothed over 0.4 of the ball's remaining time to the line, which is steady early
and quick at the end. A ball that lies at the line after a catch is no longer taken for a new roll.

## 11. Pushing the ball back

A new mode, `--push`: when the ball reaches the line the jaw strokes 10 cm up the table and the ball
rolls back to the thrower. From here on the program also records its window as a video. The push went
through four versions in half an hour, each after one session on the arm:

| Version | What the arm showed | Change |
|---|---|---|
| Stroke straight up the table | Good in the middle. At the sides the turned jaw caught the ball on a finger. The pushed ball's old track also blinded the tracker for 0.6 s, and the next roll was missed | Stroke along the jaw's heading; the blind time cut to 0.2 s |
| Stroke along the heading, with a lift over the ball on the way back | Works; the lift proved unnecessary | Lift removed; the jaw returns through the same poses |
| No lift | 15 of 16 | |
| The jaw first turns to face a point 60 cm up the table's centre line, then strokes | Balls go back towards the middle of the table | Kept |

## 12. A wider line and the return to centre

The line was widened from +-30 to +-40 cm and the tracked area to +-60 cm. At the edge of the reach the
arm is close to a singular pose: the planner stalled at 29.6 cm until the jaw's heading rule was moved
inward. Moving the line to 35 cm from the base was tried and set back to 40.

In the next session (37 of 45) the misses were wide, fast balls that the jaw reached late from wherever
the last catch had left it. **Fix:** the jaw returns to the middle of the line half a second after each
catch. The ball colour was also narrowed so that hands are not detected.

The last two sessions: **24 of 25** and **59 of 65** (3.5 minutes, most balls at 0.5-1.0 m/s).

Afterwards `./rig replay` was written. It puts a recorded session into the simulation's scene: the
simulated arm takes the joint angles the real arm measured, the ball is drawn where the tracker had it,
and the view is the real camera's. It is a replay of measurements, not a physics simulation of the
session.

## 13. Results

By session: `outputs/poster/fig_results_by_session.png`. By ball speed
(`outputs/poster/fig_success_by_speed.png`):

| Ball speed, m/s | Baseline (angle + gravity torque) | Final seven sessions |
|---|---|---|
| under 0.5 | 7 of 8 | 23 of 25 |
| 0.5-0.7 | 9 of 12 | 78 of 82 |
| 0.7-0.9 | 4 of 7 | 89 of 101 |
| 0.9-1.2 | 0 of 2 | 18 of 23 |
| over 1.2 | 0 of 2 | 2 of 5 |

Between the two columns several things changed together: feed-forward, the wait rule, the detection
range and colour, the speed limit, the wider line and the return to centre. The tracking error
(10.7 -> 3.3 -> about 2.5 deg) is the one number that isolates the controller. The balls were rolled by
hand at whatever speed and place they happened to be, and the score is the tracker's, not a count by eye.

## 14. What was learned

1. **A check that says "DATA OK" is not the truth.** The first identification logs passed every check and
   were wrong by up to 190 ms. The fit explained the fault with a delay and heavy rotors. Parameters at
   the edge of the search box and an implausible delay were the signs.
2. **A fix can be worse than the fault.** Emptying the queue fixed the lag and dropped the arm. Since
   then failures hold and never release, and changes to communication are tried with the motors off first.
3. **Fitted parameters do not improve the arm by themselves.** They changed the simulator. The gain on the
   real arm came from using the model in the controller.
4. **Noise in, jerk out.** Each time a derivative of a noisy signal was sent to the motors (speed from two
   ticks, a jumping crossing point) the arm showed it at once. Each fix was a smoothing with one constant.
5. **Tests of ideas can be wrong too.** The first feed-forward study said it was worse because of a timing
   error in the study.
6. **Simple rules survived; clever ones did not.** A five-state ball model, software stop checks,
   prescribed wrist angles, a tip-offset model, a lift after the push, smoothing by distance: all written,
   all removed. What stayed is one slowdown constant, a 0.2 s wait, a turn towards a fixed point.
7. **Once the arm followed, the camera was the limit.** After the controller was fixed, most misses were
   detection gaps, wrong first predictions, or a stale track.

## 15. Still open

- Balls faster than about 1.2 m/s are still mostly missed (2 of 5): the motors' limits do not let the arm
  cross the line in time.
- How much each change contributed on its own was not measured.
- The option that keeps the jaw facing straight up the table (`--face forward`) was never compared with
  the default on the rig, and the last increase of the jaw's speed along the line (0.6 to 1.0 m/s) was
  made after the final session.

## 16. Where things are

| For | Look in |
|---|---|
| The score of every catch session, from the logs | `scripts/results/catch_sessions.py` |
| Every recording, session by session | `outputs/hardware/README.md` |
| Identification runs and fits | `outputs/sysid/README.md` |
| Calibration sessions | `outputs/rig_calib/README.md` |
| Session table, figures and their numbers | `outputs/poster/` |
| How to run the rig | `docs/real_rig.md` |
| The simulation and the identification method | `docs/simulation.md`, `docs/sysid.md` |
