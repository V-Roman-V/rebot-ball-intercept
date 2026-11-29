# Hand-over: the whole project in one archive

Packed on 30 Nov 2026 for the poster and the video. This is the complete working folder of the real-arm
work: the code with its full git history, every recording and data file, the calibration sessions, the
figures and clips made for the poster, and the working conversation.

## Start here

1. `docs/project_story.md`: what was done, in order, with the numbers and what went wrong (about 10 pages).
2. `outputs/poster/README.md`: the ready figures, clips and stills, and what each may be used to claim.
3. `outputs/hardware/README.md`: every recording, session by session.

## What is where

| Path | What | In git? |
|---|---|---|
| `README.md`, `docs/` | Project overview; guides for the real rig, the simulation and the identification; the story | yes |
| `eaiproject/`, `scripts/`, `tests/`, `rig` | The code. `./rig help` lists the tasks | yes |
| `config/rig_map.json` | The table map of 28 Nov 14:30. The file in the folder is newer than the committed one (27 Nov map): the change was left uncommitted on purpose | modified |
| `config/arm_dynamics.json` | The fitted actuator parameters the controller uses | yes |
| `assets/` | The arm's model and meshes for MuJoCo | yes |
| `outputs/` | All data, recordings, figures and the conversation (`outputs/README.md`) | no (ignored) |
| `.git/` | The full history: branches `real-rig` (the work), `calibration-v2` (the first day as it happened), `sysid` (the identification code before the merge), `main` (the initial commit) | |

The `.venv` folder is not in the archive. To run the tools (Python 3.12):

    python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

Without the arm and camera these work: the tests (`.venv/bin/python -m unittest discover tests`), the
replay (`./rig replay <session>`), the figure scripts in `outputs/poster/`, the studies in
`outputs/sysid/analysis/`, the fit (`scripts/sysid/fit.py`) and the simulation (`docs/simulation.md`).
`./rig replay` needs `ffmpeg` on the PATH. The archive was made on macOS.

## Which number comes from where

| Number | Source |
|---|---|
| Rolls and catches per session, ball speeds, tracking errors | `outputs/poster/sessions.csv`, computed by `outputs/poster/session_metrics.py` from `outputs/hardware/catch_*.npz` |
| 23 of 26 on 27 Nov | Scored from `catch_20261127_105631.npz` on 27 Nov (the log has no roll table; the count is in the README's status table and the conversation) |
| Fitted parameters; 0.40 -> 0.22 deg | `outputs/sysid/fit_28nov_two_runs.log`, `config/arm_dynamics.json` |
| Logging lag of 1.2 ms per second | `outputs/poster/fig_sysid_logging_lag.csv`; method in `outputs/sysid/analysis/h2_drift.py` |
| Calibration residuals | `outputs/rig_calib/<day>/report/report.txt` |
| Simulation: 100 of 100 | The README of the initial commit (not re-run for this hand-over) |

## State of the code

- Branch `real-rig`, 82 commits of work plus one for this hand-over's documents, not pushed. 83 tests passed at the last full run (28 Nov).
- The last two changes of 28 Nov (jaw speed along the line 1.0 m/s; camera pose kept in the catch log) have
  not run on the real arm. Open points are listed at the end of the story.
- The first 13 commits by Roman (25 Nov, 18:16-18:45) are a clean rewrite of the work on branch
  `calibration-v2`; the story explains this.

## Care

The pictures and videos show the lab and people's hands; the conversation files contain Roman's e-mail
address and local paths. Roman shared all of it with the team knowingly. Ask before passing it on.
