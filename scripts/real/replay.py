"""A recorded catch session shown in the simulation's scene, next to its video.

    ./rig replay                          # the newest session, whole
    ./rig replay 20261128_174343 --start 10 --end 25
    ./rig replay --view overview topdown --raw

Every control cycle of the log becomes one picture: on the left the session's video (the window's, or
with --raw the camera's own picture), on the right the simulation's arm in the joint angles the real
arm measured and the ball where the tracker had it. The ball is drawn only while the tracker has it;
it is where the tracker put it, not simulated. The simulation's table is in front of the arm: the real
base's turn is taken out. Nothing is powered and no camera is needed.

Output: outputs/hardware/catch_<time>_sim.mp4, the same picture order as the log and the videos.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eaiproject import rig_calib as rc  # noqa: E402
from eaiproject.ball_intercept_env import BallInterceptEnv, Launch  # noqa: E402
from eaiproject.real_intercept import InterceptPlanner  # noqa: E402

LOG_DIR = rc.OUT_DIR.parent / "hardware"
VIEWS = ("overview", "topdown", "gate_view", "ext_cam")
PHASES = ("home", "tracking", "arrived")


def session(name: str | None) -> Path:
    """The log of a session given as a path, its time stamp, or nothing (the newest with a video)."""
    if name and Path(name).exists():
        return Path(name)
    logs = sorted(p for p in LOG_DIR.glob(f"catch_{name or '*'}*.npz") if p.with_suffix(".mp4").exists())
    if not logs:
        raise SystemExit(f"no catch session with a video found in {LOG_DIR}" + (f" for {name!r}" if name else ""))
    return logs[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", help="a log (.npz), or its time stamp; default: the newest session")
    ap.add_argument("--start", type=float, default=0.0, help="from this second of the video")
    ap.add_argument("--end", type=float, default=None, help="to this second (default: the end)")
    ap.add_argument("--view", nargs="+", choices=VIEWS, default=["overview"],
                    help="the simulation's camera(s), one panel each (default overview)")
    ap.add_argument("--raw", action="store_true", help="left panel: the camera's own picture instead of the window's")
    ap.add_argument("--out", default=None, help="default: catch_<time>_sim.mp4 next to the log")
    args = ap.parse_args()

    log = session(args.session)
    video = log.with_name(log.stem + ("_raw.mp4" if args.raw else ".mp4"))
    if not video.exists():
        print(f"{video.name} not found: that session was recorded without it")
        return 2
    d = np.load(log)
    t, qm, ball, phase, rolls = d["t"], d["q_meas"], d["ball"], d["phase"], d["rolls"]
    rig_map = rc.RigMap.load(rc.MAP_PATH)
    frame = rig_map.frame
    turn = InterceptPlanner(rig_map.plane, frame).j1_turn       # joint 1's share of the base's turn
    env = BallInterceptEnv("forward")
    env.reset(Launch(y0=0.0, speed=0.5, heading=0.0))
    for _ in range(60):
        env.step(np.r_[env.q_home, 0.05])                        # the simulation's gripper opens
    m, data = env.model, env.data

    cap = cv2.VideoCapture(str(video))
    n = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(t))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    r0 = int(np.clip(round(args.start * 60), 0, n - 1))
    r1 = n if args.end is None else int(np.clip(round(args.end * 60), r0 + 1, n))
    out = Path(args.out) if args.out else log.with_name(log.stem + "_sim.mp4")
    ren = mujoco.Renderer(m, h, w)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (w * (1 + len(args.view)), h))
    arrivals = np.searchsorted(t, rolls[:, 0]) if len(rolls) else np.array([], int)
    cap.set(cv2.CAP_PROP_POS_FRAMES, r0)
    print(f"{log.name}: pictures {r0} .. {r1} of {n} ({(r1 - r0) / 60:.0f} s), views {', '.join(args.view)}", flush=True)
    for i in range(r0, r1):
        ok, left = cap.read()
        if not ok:
            break
        q = qm[i].copy()
        if np.isfinite(q).all():
            q[0] -= turn
            q[5] -= np.pi * np.round((q[5] - env.q_home[5]) / np.pi)      # the jaw looks the same half a turn on
            data.qpos[env.arm_qadr] = q
        if np.isfinite(ball[i, 0]):
            x, y = frame.table_xy(ball[i, :2])
            data.qpos[env.ball_q:env.ball_q + 3] = [x, y, env.ball_r]
        else:
            data.qpos[env.ball_q:env.ball_q + 3] = [0.0, 0.0, -1.0]       # not tracked: out of sight
        data.qvel[:] = 0.0
        mujoco.mj_forward(m, data)
        panels = [left]
        for view in args.view:
            ren.update_scene(data, camera=view)
            panels.append(cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR))
        img = np.concatenate(panels, axis=1)
        k = int(np.searchsorted(arrivals, i, side="right"))               # rolls that have arrived so far
        cv2.putText(img, f"simulation: measured joints, tracked ball   {i / 60:6.2f} s   {PHASES[int(phase[i])]}"
                    + (f"   roll {k}" if k else ""), (w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(img)
        if (i - r0) % 600 == 599:
            print(f"  {(i - r0 + 1) / 60:.0f} s done", flush=True)
    writer.release()
    cap.release()
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
