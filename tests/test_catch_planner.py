"""The planner's ball prediction and speed limiting, and the arm's backstop limiter (no hardware).

    .venv/bin/python -m unittest tests.test_catch_planner
"""
from __future__ import annotations

import sys
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaiproject import arm as arm_mod  # noqa: E402
from eaiproject import rig_calib as rc  # noqa: E402
from eaiproject.kinematics import Fingertip  # noqa: E402
from eaiproject.real_intercept import BALL_DECEL, InterceptPlanner, crossing  # noqa: E402

FPS = 60.0
PLANE = np.zeros(3)
FRAME = rc.TableFrame(-90.0)       # as on the real rig: the base turned 90 deg to the right


class CrossingTest(unittest.TestCase):
    def test_point_is_the_straight_line_and_time_counts_the_slowdown(self):
        pos, vel = np.array([0.95, -0.10]), np.array([-0.6, 0.08])
        y, t = crossing(pos, vel, 0.40)
        y0, t0 = crossing(pos, vel, 0.40, decel=0.0)
        self.assertAlmostEqual(y, -0.10 + 0.08 * 0.55 / 0.6, places=9)
        self.assertEqual(y, y0)                                # the slowdown does not move the crossing point
        self.assertAlmostEqual(t0, 0.55 / 0.6, places=9)
        # check the time by stepping the roll: the speed falls by BALL_DECEL per second along the path
        e, p, v, tt, h = vel / np.linalg.norm(vel), pos.copy(), float(np.linalg.norm(vel)), 0.0, 1e-4
        while p[0] > 0.40:
            p, v, tt = p + e * v * h, v - BALL_DECEL * h, tt + h
        self.assertAlmostEqual(t, tt, places=2)
        self.assertGreater(t, t0 + 0.05)                       # ~90 ms later than a constant speed says

    def test_a_ball_too_slow_to_arrive_has_no_time_but_keeps_its_point(self):
        y, t = crossing([0.95, 0.05], [-0.25, 0.0], 0.40)      # 0.25^2 / (2 * 0.2) = 0.16 m of travel
        self.assertIsNone(t)
        self.assertAlmostEqual(y, 0.05)

    def test_a_ball_at_or_past_the_line(self):
        self.assertEqual(crossing([0.40, 0.1], [-0.5, 0.0], 0.40), (0.1, 0.0))
        self.assertEqual(crossing([0.38, 0.1], [-0.5, 0.0], 0.40)[1], 0.0)


class Tracker:
    """What the planner reads from a BallTracker: `ready` and state_at(now) -> pos, vel (ARM frame).
    Here: a ball rolling from p0 with v0 (table axes) from t = 0, slowing down; none before / after."""

    def __init__(self, p0=None, v0=None, t0: float = 0.0):
        self.p0, self.t0 = (None if p0 is None else np.array(p0, float)), t0
        self.v0 = None if v0 is None else np.array(v0, float)
        self.ready = False

    def state_at(self, now: float):
        tau = now - self.t0
        speed = float(np.linalg.norm(self.v0))
        e = self.v0 / speed if speed > 0 else np.zeros(2)
        tau = min(tau, speed / BALL_DECEL) if speed > 0 else tau
        p = self.p0 + self.v0 * tau - 0.5 * BALL_DECEL * e * tau**2
        v = self.v0 - BALL_DECEL * e * tau
        return SimpleNamespace(pos=FRAME.arm_xy([p])[0], vel=FRAME.arm_xy([v])[0])

    def at(self, now: float) -> "Tracker":
        self.ready = self.p0 is not None and now >= self.t0
        return self


class PlannerSpeedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tip = Fingertip()

    def height(self, q) -> float:
        p = self.tip(q)
        return float(p[2] - rc.plane_z(PLANE, p[0], p[1]))

    def run_roll(self, planner, trk: Tracker, T: float):
        out, t = [], trk.t0 - 2 / FPS
        while t < trk.t0 + T:
            out.append((t, planner.plan(trk.at(t), t)))
            t += 1 / FPS
        return out

    def test_fast_roll_keeps_the_joint_speed_and_the_height(self):
        for limit in (1.5, 3.0):
            pl = InterceptPlanner(PLANE, FRAME, max_joint_speed=limit)
            plans = self.run_roll(pl, Tracker([0.95, 0.0], [-1.0, 0.33]), 1.0)     # fast, far to the side: more than the arm can do
            q = np.array([p.q for _, p in plans])
            speed = np.abs(np.diff(q, axis=0)).max() * FPS
            self.assertLessEqual(speed, limit * 1.03, f"limit {limit}")
            self.assertGreater(speed, limit * 0.8, f"limit {limit}: the roll should push the planner to its limit")
            h = np.array([self.height(x) for x in q])
            # every target is a point on the line at the planned height: catch height .. catch height + hover
            self.assertGreater(h.min(), pl.jaw_height - 0.002, f"limit {limit}")
            self.assertLess(h.max(), pl.jaw_height + pl.hover + 0.002, f"limit {limit}")
            self.assertTrue(all(p.ik_err < 0.002 for _, p in plans))

    def test_reachable_roll_is_met_at_the_line(self):
        pl = InterceptPlanner(PLANE, FRAME)
        trk = Tracker([0.95, -0.05], [-0.6, 0.15])
        y_true, t_true = crossing(trk.p0, trk.v0, pl.gate_x)
        plans = self.run_roll(pl, trk, 1.7)
        at_line = min(plans, key=lambda tp: abs(tp[0] - t_true))[1]
        self.assertLess(abs(at_line.jaw_y - y_true), 0.005)
        self.assertIn("arrived", [p.phase for _, p in plans])
        t0, early = next((t, p) for t, p in plans if p.phase == "tracking")   # the time it announces is right from the start
        self.assertLess(abs((t0 + early.t_cross) - t_true), 0.03)
        self.assertLess(abs(self.height(at_line.q) - pl.jaw_height), 0.002)   # lowered to the catch height

    def test_a_far_ball_is_followed_after_a_short_wait_a_near_one_at_once(self):
        """The first motion of a ball far up the table is the hand letting it go: the jaw waits ROLL_WAIT."""
        from eaiproject.real_intercept import ROLL_NEAR, ROLL_WAIT
        pl = InterceptPlanner(PLANE, FRAME)
        plans = self.run_roll(pl, Tracker([pl.gate_x + ROLL_NEAR + 0.25, 0.0], [-0.3, 0.1]), 0.8)
        first = next(t for t, p in plans if p.phase == "tracking")
        self.assertAlmostEqual(first, ROLL_WAIT, delta=1.5 / FPS)
        self.assertTrue(all(abs(p.jaw_y) < 1e-9 for t, p in plans if t < first))
        pl = InterceptPlanner(PLANE, FRAME)
        plans = self.run_roll(pl, Tracker([pl.gate_x + ROLL_NEAR - 0.05, 0.0], [-0.3, 0.1]), 0.5)
        self.assertLess(next(t for t, p in plans if p.phase == "tracking"), 0.05)
        pl = InterceptPlanner(PLANE, FRAME)                              # a fast ball from far is inside ROLL_NEAR before the wait ends
        plans = self.run_roll(pl, Tracker([pl.gate_x + ROLL_NEAR + 0.10, 0.0], [-1.0, 0.0]), 0.5)
        self.assertLess(next(t for t, p in plans if p.phase == "tracking"), 0.13)

    def test_a_caught_ball_creeping_at_the_line_is_not_a_new_roll(self):
        from eaiproject.real_intercept import ROLL_CLEAR
        pl = InterceptPlanner(PLANE, FRAME)
        plans = self.run_roll(pl, Tracker([pl.gate_x + 0.30, 0.05], [-0.5, 0.0]), 1.0)       # reaches the line
        self.assertEqual(plans[-1][1].phase, "arrived")
        y = plans[-1][1].jaw_y
        plans = self.run_roll(pl, Tracker([pl.gate_x + 0.04, 0.12], [-0.08, 0.02]), 0.4)     # creeps on, inside the margin
        self.assertTrue(all(p.phase != "tracking" and abs(p.jaw_y - y) < 1e-9 for _, p in plans))   # also after two frames without it
        plans = self.run_roll(pl, Tracker([pl.gate_x + ROLL_CLEAR + 0.20, -0.1], [-0.5, 0.0]), 0.3)   # a new ball up the table
        self.assertIn("tracking", [p.phase for _, p in plans])

    def test_push_strokes_the_way_the_jaw_faces_and_comes_back(self):
        for start, vel in (([0.90, 0.0], [-0.6, 0.0]), ([0.90, 0.05], [-0.6, 0.35]), ([0.90, 0.0], [-0.6, -0.4])):
            pl = InterceptPlanner(PLANE, FRAME, push=0.10)
            plans, pushes = [], []
            trk = Tracker(start, vel)
            for i in range(int(2.6 * FPS)):
                plans.append(pl.plan(trk.at(i / FPS), i / FPS))
                pushes.append(pl.push_cmd)
            q, pushes = np.array([p.q for p in plans]), np.array(pushes)
            first = int(np.argmax(pushes > 0))
            self.assertEqual(plans[first].phase, "arrived")                       # only once the ball is at the line
            self.assertGreater(pushes.max(), 0.035)                               # as far as the arm reaches there, 10 cm at most
            self.assertLessEqual(pushes.max(), 0.10 + 1e-9)
            self.assertEqual(pushes[-1], 0.0)                                     # back at the line,
            np.testing.assert_allclose(q[-1], q[first - 1], atol=1e-12)           # in the pose it left from
            self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * FPS, 3.0 * 1.03)
            self.assertFalse(pl.way)
            tip = np.array([pl.fingertip(x) for x in q[first - 1:]])
            xy, h = np.array([FRAME.table_xy(p[:2]) for p in tip]), tip[:, 2] - tip[0, 2]
            out = int(np.argmax(pushes[first - 1:]))                              # the end of the way out
            np.testing.assert_allclose(h, 0.0, atol=0.002)                        # at the height it had all the way,
            yaw = plans[first].yaw
            move = xy[out] - xy[0]
            np.testing.assert_allclose(move, pushes.max() * np.array([np.cos(yaw), np.sin(yaw)]), atol=0.003)   # the way it faces
        pl = InterceptPlanner(PLANE, FRAME)                                       # without --push the jaw stays on the line
        for i in range(int(2.0 * FPS)):
            pl.plan(Tracker([0.90, 0.0], [-0.6, 0.0]).at(i / FPS), i / FPS)
        self.assertEqual(pl.push_cmd, 0.0)

    def test_a_jaw_kept_facing_forward_does_not_turn_and_arrives_sooner(self):
        """max_yaw 0 (catch --face forward): the heading stays 0, the crossing is still met, the wrist moves less."""
        y_true, when = None, {}
        for name, kw in (("ball", {}), ("forward", {"max_yaw": 0.0})):
            pl = InterceptPlanner(PLANE, FRAME, **kw)
            trk = Tracker([0.95, 0.0], [-0.9, 0.35])                              # from the middle out to a side
            y_true, _ = crossing(trk.p0, trk.v0, pl.gate_x)
            plans = self.run_roll(pl, trk, 0.8)
            when[name] = next(t for t, p in plans if abs(p.jaw_y - y_true) < 0.01)
            if name == "forward":
                self.assertTrue(all(abs(p.yaw) < 1e-12 for _, p in plans))
                self.assertTrue(all(p.ik_err < 0.002 for _, p in plans))
        self.assertLess(when["forward"], when["ball"])

    def test_push_aimed_at_the_centre_line_turns_first_then_strokes_towards_it(self):
        for start, vel in (([0.90, 0.0], [-0.6, 0.2]), ([0.90, 0.0], [-0.6, -0.2]), ([0.90, 0.30], [-0.6, -0.25]),
                           ([0.90, 0.05], [-0.6, 0.35])):                                  # the last: at the end of the line
            pl = InterceptPlanner(PLANE, FRAME, push=0.10, push_aim=0.60)
            trk, plans, pushes = Tracker(start, vel), [], []
            for i in range(int(2.8 * FPS)):
                plans.append(pl.plan(trk.at(i / FPS), i / FPS))
                pushes.append(pl.push_cmd)
            q, pushes = np.array([p.q for p in plans]), np.array(pushes)
            arrived = next(i for i, p in enumerate(plans) if p.phase == "arrived")
            first, out = int(np.argmax(pushes > 0)), int(np.argmax(pushes))
            tip = np.array([pl.fingertip(x) for x in q])
            xy = np.array([FRAME.table_xy(p[:2]) for p in tip])
            self.assertLess(np.abs(xy[arrived - 1:first] - xy[arrived - 1]).max(), 0.002)       # the turn: on the spot
            move = xy[out] - xy[arrived - 1]
            want = np.array([pl.gate_x + 0.60, 0.0]) - xy[arrived - 1]
            self.assertAlmostEqual(float(np.linalg.norm(move)), 0.10, delta=0.003)
            got, aim = np.degrees(np.arctan2(move[1], move[0])), np.degrees(np.arctan2(want[1], want[0]))
            if abs(plans[arrived].jaw_y) < 0.25:
                self.assertLess(abs(got - aim), 1.0)                                            # at the aim point
            else:                                # at the ends the arm cannot turn that far: as far as it does, the right way
                self.assertTrue(got * aim > 0 and abs(got) <= abs(aim) + 1.0 and abs(got) > 15.0, (got, aim))
            self.assertLess(np.abs(tip[arrived - 1:, 2] - tip[arrived - 1, 2]).max(), 0.002)    # at its height all the way
            np.testing.assert_allclose(q[-1], q[arrived - 1], atol=1e-12)                       # and back in the pose it left
            self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * FPS, 3.0 * 1.03)

    def test_after_a_catch_the_jaw_goes_back_to_the_middle(self):
        from eaiproject.real_intercept import RETURN_AFTER
        roll = Tracker([0.90, 0.0], [-0.6, 0.25])                                 # crosses about 20 cm out
        pl = InterceptPlanner(PLANE, FRAME, push=0.10)                            # with the push: when the stroke is done
        jaw = [pl.plan(roll.at(i / FPS), i / FPS).jaw_y for i in range(int(1.2 * FPS))]
        self.assertGreater(max(jaw), 0.15)
        t = 1.2
        for _ in range(int(1.5 * FPS)):                                           # the ball is gone
            p = pl.plan(Tracker().at(t), t)
            t += 1 / FPS
        self.assertFalse(pl.way)
        self.assertLess(abs(p.jaw_y), 1e-3)
        self.assertLess(abs(p.yaw), 1e-3)
        pl = InterceptPlanner(PLANE, FRAME)                                       # without: only once the ball has left the line
        for i in range(int(1.2 * FPS)):
            p = pl.plan(roll.at(i / FPS), i / FPS)
        y = p.jaw_y
        rest = Tracker([pl.gate_x - 0.03, y], [0.0, 0.0])                         # the ball lies in the jaw
        t = 1.2
        for _ in range(int(1.5 * FPS)):
            p = pl.plan(rest.at(t), t)
            t += 1 / FPS
        self.assertAlmostEqual(p.jaw_y, y, places=9)                              # the jaw stays with it
        for i in range(int((RETURN_AFTER + 1.2) * FPS)):                          # taken away
            p = pl.plan(Tracker().at(t), t)
            t += 1 / FPS
            if i == int(0.8 * RETURN_AFTER * FPS):
                self.assertAlmostEqual(p.jaw_y, y, places=9)                      # not before RETURN_AFTER
        self.assertLess(abs(p.jaw_y), 1e-3)

    def test_no_ball_or_a_receding_ball_does_not_move_the_jaw(self):
        pl = InterceptPlanner(PLANE, FRAME)
        for trk in (Tracker(), Tracker([0.5, 0.2], [0.7, 0.0])):
            trk.t0 = 0.0
            plans = self.run_roll(pl, trk, 0.6)
            self.assertTrue(all(p.phase == "home" for _, p in plans))
            self.assertLess(max(abs(p.jaw_y) for _, p in plans), 1e-9)

    def test_reach_is_40_cm_with_every_pose_on_the_line(self):
        for y, vy in ((0.55, 0.0), (-0.55, 0.0), (0.0, 0.75), (0.0, -0.75)):      # beyond the reach, straight and steeply from the middle
            pl = InterceptPlanner(PLANE, FRAME)
            plans = self.run_roll(pl, Tracker([0.95, y], [-0.5, vy]), 1.6)
            self.assertAlmostEqual(max(abs(p.jaw_y) for _, p in plans), 0.40, places=3)
            self.assertTrue(all(p.ik_err < 0.002 for _, p in plans))
            for _, p in plans:                                                    # beyond 30 cm the jaw turns back less
                lo, hi = pl.yaw_range(p.jaw_y)
                self.assertTrue(lo - 1e-9 <= p.yaw <= hi + 1e-9)
        self.assertEqual(pl.yaw_range(0.2), (-0.6, 0.6))
        np.testing.assert_allclose(pl.yaw_range(0.4), (-0.15, 0.6))
        np.testing.assert_allclose(pl.yaw_range(-0.4), (-0.6, 0.15))

    def test_recentre_goes_back_at_the_planners_speed(self):
        pl = InterceptPlanner(PLANE, FRAME, max_joint_speed=2.0)
        plans = self.run_roll(pl, Tracker([0.95, 0.2], [-0.7, 0.0]), 1.0)
        self.assertGreater(plans[-1][1].jaw_y, 0.15)
        pl.recentre()
        trk, t, q = Tracker(), plans[-1][0], [plans[-1][1].q]
        for _ in range(int(1.5 * FPS)):
            t += 1 / FPS
            q.append(pl.plan(trk, t).q)
        self.assertLess(abs(pl.y_cmd), 1e-3)
        self.assertLessEqual(np.abs(np.diff(np.array(q), axis=0)).max() * FPS, 2.0 * 1.03)


class Bus:
    """Six MIT motors that take every target at once."""

    def __init__(self, q):
        self.pos = dict(zip(arm_mod.ARM_IDS, map(float, q)))
        self.sent = []

    def read_param_f32(self, m, idx, timeout=0.05):
        return self.pos[m]

    def mit(self, m, pos, kp, kd, vel=0.0, tau=0.0):
        self.pos[m] = pos
        self.kd = getattr(self, "kd", {}) | {m: kd}
        if m == arm_mod.ARM_IDS[-1]:
            self.sent.append(np.array([self.pos[k] for k in arm_mod.ARM_IDS]))


class BackstopTest(unittest.TestCase):
    def test_a_jump_is_cut_along_the_straight_line_to_the_target(self):
        q0 = np.radians([-90.0, 87.0, 16.0, 42.0, 0.0, 0.0])
        a = arm_mod.Arm(arm_mod.ArmConfig(), Bus(q0), speed=2.0, control="mit")
        a.last = q0.copy()
        target = q0 + np.radians([40.0, 10.0, -20.0, 5.0, 0.0, 0.0])
        a.command(target)
        step = a.last - q0
        self.assertAlmostEqual(float(np.abs(step).max()), 2.0 / arm_mod.RATE, places=6)     # the limit, on the fastest joint
        np.testing.assert_allclose(step / np.abs(step).max(), (target - q0) / np.abs(target - q0).max(), atol=1e-9)

    def test_a_step_below_the_limit_is_sent_as_it_is(self):
        q0 = np.radians([-90.0, 87.0, 16.0, 42.0, 0.0, 0.0])
        a = arm_mod.Arm(arm_mod.ArmConfig(), Bus(q0), speed=2.0, control="mit")
        a.last = q0.copy()
        target = q0 + np.radians([1.0, -0.5, 0.2, 0.0, 0.0, 0.0])
        a.command(target)
        np.testing.assert_allclose(a.last, target, atol=1e-12)


class HoldTest(unittest.TestCase):
    def test_damping_is_lower_while_the_target_stands_and_full_when_it_moves(self):
        q0 = np.radians([-90.0, 87.0, 16.0, 42.0, 0.0, 0.0])
        bus, clock = Bus(q0), SimpleNamespace(t=100.0)
        a = arm_mod.Arm(arm_mod.ArmConfig(), bus, speed=2.0, control="mit")
        a.last, a.t_move = q0.copy(), clock.t
        kd = lambda: np.array([bus.kd[m] for m in arm_mod.ARM_IDS])
        with unittest.mock.patch.object(arm_mod.time, "monotonic", lambda: clock.t):
            for _ in range(10):                                  # 0.2 s of the same target: still the full gain
                clock.t += 0.02
                a.command(q0)
            np.testing.assert_allclose(kd(), arm_mod.MIT_KD)
            for _ in range(10):                                  # 0.4 s: holding
                clock.t += 0.02
                a.command(q0)
            np.testing.assert_allclose(kd(), arm_mod.HOLD_KD * arm_mod.MIT_KD)
            clock.t += 0.02
            a.command(q0 + np.radians([0.5, 0, 0, 0, 0, 0]))     # it moves: the full gain at once
            np.testing.assert_allclose(kd(), arm_mod.MIT_KD)


if __name__ == "__main__":
    unittest.main()
