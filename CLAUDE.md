# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ThrottleID is a Streamlit multipage app that analyzes HWiNFO CSV telemetry logs to detect CPU/GPU throttling. Git repo: github.com/UjwalReddy267/ThrottleID (`data/` and burn-in logs stay local, see `.gitignore`). No README or linter. Dependencies: `requirements.txt` (pinned to the local `venv/`; notebook/backup extras commented out).

## Commands

```bash
# Run the app (from project root); pages/ is auto-discovered by Streamlit
./venv/Scripts/streamlit run app.py        # or: venv\Scripts\activate; streamlit run app.py
```

`test.ipynb` is a scratch notebook for exploring a log (matplotlib `%matplotlib widget`), not a test suite.

Checks (plain-assert scripts, no pytest): `./venv/Scripts/python.exe tests/check_<name>.py` for `hwinfo_sm`, `csvlog_storage`, `loads`, `metrics`, `session` (end-to-end via the simulator, ~25 s).

## Live dashboard (NiceGUI, `live_app.py`)

```bash
./venv/Scripts/python.exe live_app.py      # http://localhost:8080 ; env THROTTLEID_PORT, THROTTLEID_DATA_DIR
```
Pages in `throttleid/ui/` (dashboard / setup / history / compare; `feed.py` is the shared 1 Hz state). Data via `throttleid/livefeed.py`: tails the running session's CSV, or Monitor mode reads HWiNFO directly (nothing recorded). Throttle banners come from `metrics.throttle_status`. History rows open `/run/{id}` (`ui/run_report.py`), a per-session throttling report built by `throttleid/report.py` (findings + CPU/GPU verdicts, recomputed from the CSVs; checks: `tests/check_report.py`, `tests/check_run_report.py`). Selecting two sessions on History opens `/compare/{id_a}/{id_b}` (`ui/compare.py`, backed by `throttleid/compare.py` and `charts.build_compare_options`; checks: `tests/check_compare.py`). `pages/4_Live_Test.py` is now only a pointer to it.

Game benchmarks (DESIGN §3.12): after the suite the runner waits for a choice (`commands` table: `game`/`finish`/`mark_start`/`mark_end`/`end_game`, sent by the dashboard), records one `game` test per game and detects the benchmark segment with `throttleid/gamedetect.py` (load step-up or PresentMon FPS drop). Simulate with `--simulate CSV [--game-variant normal|heavy|double]`; `--no-await` skips the waiting state (used by `tests/check_session.py`, and by Setup when its "game benchmarks" box is unticked; ticking only that box runs a games-only session, pre-flight treats `game` as a CPU+GPU test). Checks: `tests/check_game.py` (includes replays of real Cyberpunk/RDR2 recordings in `tests/fixtures/games/`), `tests/check_game_ui.py`. Game FPS comes from RTSS first (`throttleid/rtss.py`, `RTSSSharedMemoryV2`; `HWiNFOReader(rtss=True)` on real hardware only), HWiNFO's PresentMon as fallback — PresentMon can freeze on a stale value (windowed games, Cyberpunk), which `metrics.presentmon_frozen` blanks; use `metrics.frame_rate` rather than raw FPS columns. Check: `tests/check_rtss.py`.

## Live test suite (`throttleid/` package)

See `DESIGN.md` for all decisions. HWiNFO shared memory → `session.py` runner process (idle → Cinebench → Prime95 → FurMark, cooldowns between, adaptive stop rules in `metrics.py`) → HWiNFO-format CSVs in `data/runs/<session>/` + SQLite index `data/throttleid.db`. The Streamlit page only spawns the runner and polls SQLite/CSV/`status.json`. Simulation mode (`--simulate <csv> --time-scale K`) replays a sample log into a `Local\ThrottleID_SIM` mapping with dummy loads, so everything runs without HWiNFO or stress tools. Verified on the real machine (tools in `O:\Software`, see DESIGN.md §3.9). Non-obvious: HWiNFO shared memory lacks the CSV-only "(avg)" columns, so `hwinfo_sm.add_group_averages` recreates them; Cinebench writes its score to a console, so it runs under a hidden console that `loads.read_console_text` reads.

## Architecture

- `app.py` — landing page only. Lists the tools; each tool is a file in `pages/` (numeric prefix = sidebar order).
- `pages/1_CSV_Plotter.py` — uploads two HWiNFO CSVs, finds common columns, plots them on a shared relative-time axis (with a ±5s alignment offset slider).
- `pages/2_CPU_Throttle_Checker.py` — the bulk of the logic (~980 lines, one linear script, no helper modules). Single upload, then sequential numbered sections (clocks, package power with `find_peaks` envelope tracking, PPT SLOW limit, VRM vs. die heating rate, CPU die thermal mockup with clickable sensor grid, global temperature telemetry). Uses sklearn `LinearRegression` slopes over time to flag declining clock/power, restricted to a "plateau" window (≥90% of max `CPU PPT SLOW Limit [%]`). Hard-coded AMD-oriented column names (`Core Effective Clocks (avg) [MHz]`, `CPU Package Power [W]`, `CPU PPT SLOW Limit [%]`); page errors if missing. Max boost clock is inferred from `Frequency Limit - Global [MHz]`, falling back to the highest per-core clock, then 5100.
- `pages/3_GPU_Throttle_Checker.py` — placeholder stub.
- `index.html` — unrelated, stale standalone JS CSV plotter prototype (references `styles.css`/`app.js`, which don't exist). Ignore unless asked.
- `files/` — sample HWiNFO logs (various benchmarks/power profiles) for manual testing; `columns_analysis.txt` is a UTF-16 column summary. `videos/` holds a demo recording.

## HWiNFO CSV parsing conventions (shared across pages, duplicated per file)

Every page loads logs the same way; keep it consistent when adding pages:

```python
pd.read_csv(f, encoding='windows-1252', skipfooter=2, engine="python", true_values=['Yes'], false_values=['No'])
```

- `windows-1252` because column names contain `°C` as a non-UTF-8 byte; `skipfooter=2` drops HWiNFO's trailing summary rows.
- Index is built from `Date` + `Time` columns with `dayfirst=True`, then those columns are dropped; elapsed seconds are computed from the first row. Falls back to row ticks if parsing fails.
- Sensor columns are coerced with `pd.to_numeric(errors='coerce')`.
