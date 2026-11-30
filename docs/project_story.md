# The project story: a robot arm that blocks a rolling ball

Written on 30 Nov 2026 for the team's poster and video. It tells what was built, in what order, what went
wrong, what was measured, and where each number comes from. It covers the real-arm work in detail (25, 27
and 28 Nov); the simulation and the first version of the identification code are described from the git
history only, because their authors' working notes are not in this archive.

Where a fact was not recorded, the text says "unknown" instead of guessing.

## 1. The project in one paragraph

A six-joint reBot B601-RS arm (RobStride motors on a CAN bus) stands at the end of a table. A RealSense
D435i camera looks down on the table. Someone rolls a ball towards the arm by hand. The program finds the
ball in each camera picture, predicts where it will cross an **intercept line** 40 cm in front of the arm's
base, and moves the open gripper ("the jaw") to that point before the ball arrives. In the last version the
jaw then pushes the ball back up the table towards the centre and returns to the middle of the line. The
same task runs in a MuJoCo simulation.

**Headline numbers** (all from `outputs/poster/sessions.csv`, made by `outputs/poster/session_metrics.py`):

| | |
|---|---|
| First scored real session (27 Nov, MIT control) | jaw at the ball for 23 of 26 rolls inside the reach; every roll faster than 0.6 m/s missed |
| Baseline of 28 Nov (same controller) | 20 of 31 (65 %) |
| Seven sessions of 28 Nov after 16:11 | 210 of 236 (89 %) at a median ball speed of 0.7-0.8 m/s |
| Best single sessions | 24 of 25 (17:34) and 59 of 65 (17:43) |
| Rolls at 0.9-1.2 m/s | 0 of 2 before, 18 of 23 after |
| How far the motors trail what they are sent, while moving | 10.7 deg RMS before feed-forward, 2.2-3.2 deg after |
| Simulated against real joint angle on held-out motion | 0.40 deg with the default model, 0.22 deg with the fitted one |
| Camera calibration (three days) | markers 0.33-0.64 px, fingertip touches 1.1-3.0 mm in the table plane |

"Jaw at the ball" means: when the ball crossed the line, the middle of the jaw was within 28 mm of it (half
the open jaw). It is the score the program prints. It does not say the ball stayed in the gripper.

Paths under `outputs/` name the recorded data. That folder is not in git (camera frames show people); in
the course submission the same files are under `results/`.

## 2. Who did what

Taken from the commit authors and from what Roman said during the work.

| Person | Part | In the history |
|---|---|---|
| Abdullah Sohail | The MuJoCo environment, the scripted interception policy, the ball tracker and the first real-rig scripts | The initial commit `8e59fc7` (22 Nov, 125 files), which is also branch `main` |
| Artem Voronov | Actuator system identification: excitation motions, logging at 200 Hz, the simulator replay and the CMA-ES fit | Commits `f3fc9be`, `bd272bf`, `5810b61` (25 Nov), branch `sysid`, pull request #1 |
| Konstantin Smirnov | The course worksheets and the table markers | No commits |
| Roman Voronov | The real arm: camera-to-arm calibration, the launcher, control of the motors, the real-time planner, the sessions on the rig | Everything else on branch `real-rig` (78 of its 82 commits) |

Roman worked with an AI coding assistant (Claude Code) throughout: he ran the rig, said what he saw and
decided what to do; the assistant wrote the code and analysed the logs. The whole conversation is in
`outputs/conversation/`. Commits made this way end with a `Co-Authored-By: Claude` line.

`real-rig` is the project's working branch. It has not been pushed; `main` still holds only the initial
commit.

## 3. How the history is laid out (read this before reading `git log`)

| When | Commits | What they are |
|---|---|---|
| 22 Nov | `8e59fc7` | Initial commit by Abdullah: simulation and first real-rig tools |
| 25 Nov 03:04-12:29 | `f3fc9be`..`5810b61` | Artem's identification code (reached `real-rig` through the merge of 27 Nov) |
| 25 Nov 18:16-18:45 | `cb1f57d`..`562b6e2` (13 commits) | **A clean rewrite, not the original work.** See below |
| 27 Nov 01:39-02:36 | `92fce11`..`7d1f35e` | Preparation the night before the session |
| 27 Nov 09:45-10:51 | `028a416`..`b9e1701` | Fixes made at the rig during the session |
| 27 Nov 11:49-14:03 | `e8c1ccb`..`a285f6e` | Clean-up after the session, the merge of `sysid`, the logging study |
| 28 Nov 14:14-17:49 | `0f1a6bc`..`96abe6e` | The second session, fix by fix |
| 28 Nov 18:54-18:58 | `378d016`, `a6ae743` | The replay tool |

**The 13 commits of the evening of 25 Nov are a cleaned-up rewrite of a day's work that lives on the local
branch `calibration-v2`.** That branch (35 commits, 25 Nov 05:19 to 15:41) is the real record of the first
day: the calibration built step by step, the first camera-server troubles, the first real calibration at
11:40, the first powered motion at 11:47, a tip-offset model that was tried and dropped, software safety
checks that were written and then removed. In the evening Roman asked for "a new clean branch from the main,
where we will apply our changes with clean steps", with no need to keep the old launch scripts, and the same
end state was committed again as 13 tidy steps on a new branch, `real-rig`. So the commit times 18:16-18:45
say when the rewrite was committed, not when the work was done. Both branches are in the archive's `.git`:

    git log --date=iso calibration-v2      the first day as it happened
    git log --date=iso real-rig            the project's history

## 4. Before the real arm: 22-25 Nov (from the history only)

The initial commit holds a working simulation: the arm and table in MuJoCo, a scripted policy that
intercepts from the true ball state, and a version with a simulated camera and a classic tracker (colour
threshold, Kalman filter). The README of that commit states 100 of 100 balls caught in both, with 2-3 mm
error with vision in the loop (`docs/simulation.md`, `docs/media/sim_demo_forward.mp4`). It also holds the
CAN protocol for the motors and first scripts for the real arm and camera.

Artem's three commits add the identification pipeline and a walkthrough video made on a simulated run
(`docs/sysid.md`, `docs/media/sysid_demo.mp4`). The idea (he names it PACE-style): drive the real joints
through chirps and multisines, replay the same commands in the simulator, and let CMA-ES search the
actuator parameters until the simulated joints move like the real ones.

## 5. 25 Nov: finding the camera from the arm's point of view

**The problem.** The planner works in the arm's frame; the camera sees pixels. The camera stands on a tripod
that gets bumped and is set up anew each day. The task Roman brought was "camera-to-arm calibration that
survives camera moves".

**The method** (`eaiproject/rig_calib.py`, guide in `docs/real_rig.md`). Four printed ArUco markers
(71.5 mm) are taped to the table. Once per table layout, `./rig calibrate` collects three kinds of data
with the motors off:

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

**Results of the three calibration days** (`outputs/rig_calib/README.md`, reports in each session folder):

| Day | Markers in the pictures | Corner touches (in the table plane) | Table sweep |
|---|---|---|---|
| 25 Nov | 0.64 px | 1.7 mm | 1.4 mm |
| 27 Nov | 0.35 px | 1.1 mm | 1.0 mm |
| 28 Nov | 0.33 px | 3.0 mm | 1.0 mm |

**What was tried and dropped that day.**

- *Prescribed wrist angles.* The first sweep step told the user to hold the gripper at a set tilt and roll.
  It showed "off by 118 degrees" for a correctly held gripper, because the real wrist's zero is rotated by
  13-15 deg. Roman's ruling: no assumptions about joint angles in the setup. The checks were removed; the
  wrist zero became a ten-second daily step (the gripper is remounted every day).
- *A tip offset.* To explain a few millimetres of height disagreement, a constant offset of the contact
  point was added to the solve. On the real data it fitted the heights but bent the marker layout (touch
  error in the plane 1.74 -> 2.36 mm), so it was refused and then removed. The disagreement depends on the
  arm's pose: it is in the joints, about 1-2 mm at the blocking pose.
- *Software safety checks* (contact detection by motor current, route clearance checks, a command leash).
  They were written for the first powered motion and worked, but they slowed every start. With the rewrite
  Roman chose minimal safety: the motors' own limits, ENTER before powering, Ctrl+C holds the arm.

The first powered motion on the real arm was a single pass of the jaw along the intercept line 60 mm above
the table (`outputs/hardware/catch_sweep_20261125_114745.csv`).

## 6. 27 Nov: the first catches

The table and arm were set up in a new place, with the arm's base turned 90 degrees to the right of the
table. Much of the first hour went into things nobody had planned for (all fixed at the rig, commits
`028a416`..`9474428`):

- the camera server would not start while a browser held the camera;
- switching the camera's picture size crashed a macOS camera service and froze the Mac, so everything
  stayed at 640x480 (the calibration still solved at 0.35 px);
- every tool assumed the table lay straight ahead of the base: the sweep display, the tracker's search
  area, the planner's line. The base turn is now read from the marker map;
- a first test move swung the base joint 357 degrees the long way round; angles are now taken to the
  nearest equivalent inside the joint's limits;
- the ball's colour is picked with a mouse click.

**First catches (10:10-10:25, three sessions).** The motors ran in their own position mode. The arm caught
balls, but it shook and overshot, and at times hit the table through inertia. These logs hold no measured
joint angles, so they cannot be scored.

**First identification run (10:30, 10:42).** Artem's code ran on the real arm for the first time, with the
joint offsets for the turned base typed by hand. The data check said "DATA OK" and the first fit finished
during the session.

**MIT control (10:51).** The motor's position mode was replaced by its "MIT" mode, in which the motor
computes

    torque = kp (q_target - q) + kd (qdot_target - qdot) + torque_feedforward

with the simulation's gains (kp 80/100/100/35/25/18, kd 8/10/10/4/3/2.5) and the model's gravity torque as
feed-forward. The next session (10:56, `catch_20261127_105631`) was, in Roman's words, "a lot smoother
without shaking". Scored afterwards from the log: the jaw within 28 mm for 23 of 26 rolls inside the reach.
The misses were all balls faster than 0.6 m/s, missed by 61-77 mm: the arm trailed its target by 11-14 deg
and a speed limit clipped the rest.

**After the session: a wrong conclusion, then the real cause.** The fit of that morning was put into the
simulator and compared with the real catch log. It was *worse* than the default model (3-5 deg against
about 1 deg), and a second fit on both runs was worse still, with a "command delay" of 49-74 ms and rotor
inertias at the edge of the search box. Roman objected to the first reading of this: the goal is a
simulator that behaves like the real robot, not one that catches more balls. A small research loop followed
(scripts `h0`..`h3` in `outputs/sysid/analysis/`): the gap looked like a delay; the delay was too long to
be real; then it turned out to **grow during a run**, about 1.2 ms per second, the same for every joint.
The cause was in the logging: each cycle read six replies and never emptied the adapter's receive queue, so
the log paired each command with ever older feedback (`outputs/poster/fig_sysid_logging_lag.png`). The
fits had explained a logging fault with physics. With the lag taken out of the time stamps, a refit gave
sane values (delay 5.9 ms) and beat the default model on the real catch. The clean fix was to empty the
queue before each command (`75a89a1`) and to record new data.

Other clean-up that evening: joint limits enforced by construction instead of a route check ("that test is
useless, we could guarantee that just by the limits"); a simpler ball model after a five-state one was
thrown away ("do not overcomplicate the ball model"): the ball slows by about 0.2 m/s^2 and that one
constant is used for the arrival time; markers that flicker at 640x480 are searched at twice the size;
`sysid` was merged into `real-rig` and wired to the rig's calibration (`./rig sysid`); a catch-like
excitation segment (`steps_A`) was added; each roll is scored at the line.

None of this had run on the arm when the day ended.

## 7. 28 Nov: the long session

The order below is the order of the day. Session names are files in `outputs/hardware/`; the table in
`outputs/hardware/README.md` lists every one.

### 14:11 The arm falls

The first identification run with the new queue handling stopped after 20 seconds with "no feedback from
joint 2 for 50 ms", switched the motors off, and the raised arm dropped onto the table
(`outputs/sysid/20261128_141148`). Yesterday's fix was the cause: on this Mac the CAN adapter delivers
replies in 1 ms steps, 3-4 ms after the send; replies that arrived just after the 4 ms wait were emptied
from the queue as "old" before the next command, so a healthy joint looked silent.

Roman's instruction: first, no failure may suddenly drop the arm; second, verify the logging on the real
arm without sending it any command. Three changes followed (`0f1a6bc`, `99cccd0`, `d40bfa2`): late replies
are used in the next cycle; on any failure the motors keep holding the last command and only the user
releases them; and `./rig sysid --listen` runs the exchange with the motors off. The listening test and a
short powered run showed 0.00 % missing feedback. The rule "a failure never drops the arm" now holds for
every powered script.

### 14:30-14:45 Recalibration and clean data

The arm had been moved, so the table map, wrist zero and poses were made again (14:30). Then two full
identification runs: normal speed (`20261128_143534`) and 1.5 times faster with a higher torque cap
(`20261128_144040`), both with the new `steps_A` segment, both clean. The logged lag no longer grows.

### The fit

CMA-ES on both runs, the multisine of each held out (about 17 minutes). Result (`config/arm_dynamics.json`):

| Joint | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| rotor inertia, kg m^2 | 0.054 | 0.168 | 0.117 | 0.009 | 0.006 | 0.005 |
| damping, N m s/rad | 0.20 | 0.18 | 0.22 | 0.07 | 0.00 | 0.13 |
| dry friction, N m | 0.13 | 0.20 | 0.37 | 0.20 | 0.22 | 0.13 |

Command delay 0.6 ms (yesterday's faulty logs had said 49-74 ms). Simulated against real joint angle on the
held-out motion: 0.40 deg -> 0.22 deg (`outputs/poster/fig_sysid_fit_error.png`).

An honest limit: replaying the real catch log of 27 Nov, the fitted simulator is no better than the default
one (0.4-0.8 deg for both). That log is sampled at the camera's rate and its measured angles can be one
tick old, so it cannot tell the two apart. And the fitted parameters change the simulator, not the arm:
Roman asked "for what reason are we calibrating the arm?", and the answer became the next step, using the
model in the controller.

### 14:51 Baseline: the arm is too slow

`catch_20261128_145143`: 33 rolls, 20 of the 31 inside the reach with the jaw at the ball. While moving,
the joints trail their targets by 10.7 deg RMS (17 deg at the 95th percentile). With only a position error
to act on, a motor must fall behind before it pushes.

### 15:08 Send the target's speed

The MIT law has a speed term; it had been fed zero. Sending the target's speed (`2320fbc`) cut the lag to
3.3 deg and caught 11 of 13. But Roman saw the jaw jerk from side to side near the crossing point and named
the cause himself: the desired velocity. The speed was the raw difference between two camera ticks of a
noisy target. Smoothing it over 60 ms fixed the jerk (`1125cd6`).

### 15:36 Model feed-forward, and a session that went wrong

The next step used the fitted model. The planner's target passes through a smooth **reference** (a
critically damped second-order filter with an acceleration limit per joint); the arm is sent the
reference's angle, its speed, and the torque the model says that motion needs:

    torque_ff = M(q) a + Coriolis and gravity + J_rotor a + damping v + friction sign(v)

Before writing it, Roman asked for the formulas and whether kp and kd could be tuned from the same
parameters (they give each joint's natural frequency sqrt(kp/J) and damping ratio; the wrist joints came
out heavily over-damped; the gains were left alone).

The first study in simulation had shown feed-forward as *worse*: the test paired the reference of one tick
with the acceleration of another. A check that the model torque makes the simulated arm follow a smooth
motion exactly (`ff_check.py`) exposed the test's error.

The first session on the arm (`153650`) was worse than before: more jerk, slower, 12 of 17. The log showed
that after 33 seconds the control loop fell from 57 to about 10 Hz, and the code capped the time step of
the reference at 40 ms, so the reference ran at 40 % of real speed. The cap was replaced by the real elapsed
time (`e5d3587`). Why the loop slowed was never found (a covered window or a slow camera are guesses); it
did not happen again.

From 15:44 the controller followed its reference within 2.2-3.2 deg in every session
(`outputs/poster/fig_tracking_error.png`, `fig_one_move_before_after.png`). Roman: "overall the controller
is good".

### 15:44-16:11 The misses move to the camera

With the arm following, the misses had other causes (`154455`: 16 of 19; `154857`: 15 of 21):

- the detector lost the ball at times; Roman reset the colour range twice (a first range was too wide),
  and the tracked area was extended to 1.2 m up the table and 0.5 m to each side;
- at the moment of release the first prediction pointed the wrong way, and the arm set off towards it.
  Roman asked for the simplest possible rule, with no assumed speeds: if the ball is still far, wait a
  moment for the real roll. The planner now waits a moment (0.3 s at first, 0.2 s in the final code) before following a
  ball that starts far up the table (`206c535`).

Result at 16:11 (`161128`): 25 of 29, including some bounced balls Roman threw for fun at the end.

### 16:22-16:37 Smooth without being late

The smooth reference trailed long moves by about 2.5 cm. Roman's idea was to smooth only near the target.
That was tried in simulation and did not work; what worked was to feed the reference the target's own
smoothed speed, so it does not fall behind a moving target, and zero when the target stands
(`87223c4`). The joint speed limit went from 3 to about 4 rad/s. At 16:32 (`163251`): 28 of 32 at a median
ball speed of 0.76 m/s, with 23 of 26 for balls of 0.6 m/s and faster.

One more remark from Roman ("if the target itself is jerky, the arm moves fast too") led to smoothing the
predicted crossing point over 0.4 of the ball's remaining time to the line: steady early, quick at the end
(`0adc420`). A ball that lies at the line after a catch is no longer taken for a new roll (`8bd3c4c`).

### 16:42-17:10 Pushing the ball back

A new mode, `--push`: when the ball reaches the line the jaw strokes 10 cm up the table and the ball rolls
back to the thrower. From this session on the program records its window as a video. The push went through
four versions in half an hour, each after one session on the arm:

| Session | Version | What the arm showed |
|---|---|---|
| 16:42 | stroke straight up the table | Good in the middle. At the sides the jaw is turned towards the ball and caught it on a finger. Also: the pushed ball's old track blinded the tracker for 0.6 s and the next roll was missed (the time was cut to 0.2 s) |
| 17:04 | stroke along the jaw's heading, with a lift over the ball on the way back | Works; Roman: the lift "is completely not needed" |
| 17:08 | no lift; back through the same poses | 15 of 16 |
| 17:22 | the jaw first turns to face a point 60 cm up the table's centre line, then strokes | Balls go back towards the middle of the table |

### 17:18-17:43 A wider line and the return to centre

The line was widened from +-30 to +-40 cm and the tracked area to +-60 cm. At the edge of the reach the arm
is close to a singular pose; the planner stalled at 29.6 cm until the jaw's heading rule was moved inward.
The line was tried 35 cm from the base and set back to 40.

At 17:22 (`172205`): 37 of 45; the misses were wide, fast balls that the jaw reached late from wherever the
last catch had left it. Roman agreed to send the jaw back to the middle of the line half a second after
each catch (`06a6fd3`), and narrowed the ball colour so that hands are not detected.

The last two sessions: **24 of 25** (17:34) and **59 of 65** (17:43, 3.5 minutes, most balls at 0.5-1.0 m/s).
The last one also has the camera's own picture, for clean demo shots.

### 18:00-19:00 The replay

`./rig replay` puts a recorded session into the simulation's scene: the simulated arm takes the joint angles
the real arm measured, the ball is drawn where the tracker had it, and the view is the real camera's. It
makes side-by-side clips of the real video and the simulation (`outputs/poster/clips/`). It is a replay of
measurements, not a physics simulation of the session.

## 8. Results at a glance

By session: `outputs/poster/fig_results_by_session.png`. By ball speed:
`outputs/poster/fig_success_by_speed.png`:

| Ball speed, m/s | 14:51 (angle + gravity torque) | 16:11-17:43 (seven sessions) |
|---|---|---|
| under 0.5 | 7 of 8 | 23 of 25 |
| 0.5-0.7 | 9 of 12 | 78 of 82 |
| 0.7-0.9 | 4 of 7 | 89 of 101 |
| 0.9-1.2 | 0 of 2 | 18 of 23 |
| over 1.2 | 0 of 2 | 2 of 5 |

How to read these numbers fairly:

- Between the two columns everything changed, not only the controller: feed-forward, the wait rule,
  detection range and colour, the speed limit, the wider line, the return to centre. The data cannot say
  how much each one gave. Only the tracking error (10.7 -> 3.3 -> about 2.5 deg) isolates the controller.
- The balls were rolled by hand, by people who could see how the arm did. Speeds and directions are whatever
  they happened to be; the baseline column has 31 rolls.
- "Jaw at the ball" is computed from the tracker's ball and the measured joints. Nobody counted by eye how
  many balls were really stopped or pushed back; the videos of the last six sessions allow it.
- The 28 Nov sessions were never repeated on another day.

## 9. What did not work, and what was learned

1. **A check that says "DATA OK" is not the truth.** The first identification logs passed every check and
   were wrong by up to 190 ms. The fit happily explained the fault with a delay and heavy rotors.
   Parameters at the edge of the search box and a delay nobody could believe were the signs.
2. **A fix can be worse than the fault.** Emptying the queue fixed the lag and dropped the arm. After that:
   failures hold, never release; and changes to communication are tried with the motors off first.
3. **Fitted parameters do not improve the arm by themselves.** They changed the simulator. The gain on the
   real arm came from using the model in the controller.
4. **Noise in, jerk out.** Each time a derivative of a noisy signal was sent to the motors (speed from two
   ticks, a jumping crossing point) the arm showed it at once. Each fix was a smoothing with one constant.
5. **Tests of ideas can be wrong too.** The first feed-forward study said it was worse because of a timing
   error in the study.
6. **Simple rules survived; clever ones did not.** A five-state ball model, software stop checks, prescribed
   wrist angles, a tip-offset model, a lift after the push, smoothing by distance: all written, all
   removed. What stayed is one slowdown constant, a 0.2 s wait, a turn towards a fixed point.
7. **Once the arm followed, the camera was the limit.** After 15:44 most misses were detection gaps, wrong
   first predictions, or a stale track.

## 10. Open and untested

- The last change of 28 Nov (`96abe6e`: the jaw may move along the line at 1.0 m/s instead of 0.6) and the
  camera pose in the catch log (`a6ae743`) were made after the last session and **have not run on the arm**.
- Why the loop fell to 10 Hz once (15:36) is unknown.
- `--face forward` (jaw always facing up the table) exists and was never compared on the rig.
- The table height beyond +-26 cm on the line is extrapolated; the sweep did not reach there.
- Whether joint 1's real stop comes before 160 degrees is unknown.
- No session measures how much each change gave on its own, and none repeats a result on a second day.
- Balls faster than about 1.2 m/s are still mostly missed (2 of 5).

## 11. Where things are

| For | Look in |
|---|---|
| The score of every catch session, from the logs | `scripts/results/catch_sessions.py` |
| Every recording, session by session | `outputs/hardware/README.md` |
| Identification runs, fits and studies | `outputs/sysid/README.md` |
| Calibration sessions | `outputs/rig_calib/README.md`, `outputs/calibration/README.md` |
| Figures, clips, stills and their numbers | `outputs/poster/README.md` |
| The working conversation, day by day | `outputs/conversation/README.md` |
| How to run the rig | `docs/real_rig.md` |
| The simulation and the identification method | `docs/simulation.md`, `docs/sysid.md` |
