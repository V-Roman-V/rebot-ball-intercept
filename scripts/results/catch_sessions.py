"""The score of every recorded catch session, from the logs ./rig catch writes. No hardware.

    .venv/bin/python scripts/results/catch_sessions.py [folder with catch_<time>.npz, default outputs/hardware]

A roll counts as "in the jaw" when the jaw's middle was within 28 mm (half the open jaw's clear width) of
where the ball crossed the intercept line. It is the program's own score, the one catch prints at the end;
nobody counted catches by eye. Rolls that crossed beyond the jaw's range along the line are listed apart,
and entries faster than 5 m/s are not rolls (a bounced ball, a hand).
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

JAW_HALF = 0.028
WIDE_FROM = "20261128_172000"     # the jaw's range along the line went from +-30 to +-40 cm (commit e7fd983)
BASELINE = "20261128_145143"      # angle + gravity torque only, before any change of 28 Nov
FINAL = ("20261128_161128", "20261128_163251", "20261128_164237", "20261128_170840",
         "20261128_172205", "20261128_173425", "20261128_174343")     # model feed-forward, the reported seven


def session(path: str) -> dict | None:
    d = np.load(path)
    name = os.path.basename(path)[6:-4]
    if "rolls" not in d.files or not len(d["rolls"]):
        return None
    R = d["rolls"]                                  # time, ball y at the line, jaw y, ball speed, crossing seen
    R = R[R[:, 3] < 5.0]
    reach = np.abs(R[:, 1]) <= (0.40 if name >= WIDE_FROM else 0.30) + JAW_HALF
    off = np.abs(R[:, 2] - R[:, 1])
    row = {"name": name, "in_reach": int(reach.sum()), "in_jaw": int((reach & (off <= JAW_HALF)).sum()),
           "beyond": int((~reach).sum()), "off_mm": float(np.median(off[reach]) * 1000),
           "speed": float(np.median(R[:, 3])), "err": None}
    if "q_meas" in d.files:                         # how far joints 1-3 trail what they were sent, while moving
        t = d["t"] - d["t"][0]
        sent = d["q_sent"] if "q_sent" in d.files else d["q"]
        ok = np.isfinite(d["q_meas"]).all(axis=1) & np.isfinite(sent).all(axis=1)
        moving = ok & (np.abs(np.gradient(d["q"], t, axis=0))[:, :3].max(axis=1) > 0.3)
        e = np.degrees(np.abs(sent - d["q_meas"]))[:, :3].max(axis=1)[moving]
        row["err"] = float(np.sqrt((e ** 2).mean()))
    return row


def main() -> int:
    folder = sys.argv[1] if len(sys.argv) > 1 else "outputs/hardware"
    rows = [r for r in map(session, sorted(glob.glob(os.path.join(folder, "catch_2*.npz")))) if r]
    if not rows:
        print(f"no catch_<time>.npz with rolls in {folder}")
        return 1
    print("session           in jaw / in reach    beyond  median miss  median ball  joints trail")
    for r in rows:
        mark = "B" if r["name"] == BASELINE else "F" if r["name"] in FINAL else " "
        err = f"{r['err']:5.1f} deg" if r["err"] is not None else "    -"
        print(f"{r['name']} {mark} {r['in_jaw']:3d} / {r['in_reach']:<3d} {100 * r['in_jaw'] / max(r['in_reach'], 1):4.0f} %"
              f"   {r['beyond']:4d}    {r['off_mm']:5.1f} mm    {r['speed']:4.2f} m/s   {err}")
    for label, pick in (("B  baseline", (BASELINE,)), ("F  final seven sessions", FINAL)):
        sel = [r for r in rows if r["name"] in pick]
        if len(sel) == len(pick):
            k, n = sum(r["in_jaw"] for r in sel), sum(r["in_reach"] for r in sel)
            print(f"{label}: {k} of {n} ({100 * k / n:.0f} %)")
        else:
            print(f"{label}: {len(pick) - len(sel)} of its logs are not in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
