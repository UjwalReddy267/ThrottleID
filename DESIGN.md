# ThrottleID Live — Design

A guided, live thermal test suite. The user installs HWiNFO and the stress tools once; ThrottleID
reads sensors live, launches each load, detects phases, stops tests adaptively, analyses live,
and archives every run. The existing CSV pages (`pages/1_…`, `pages/2_…`) remain for old logs.

Target machine (from sample logs): Lenovo Legion, AMD Ryzen 7 7745HX (Zen 4, 1 CCD, 8 cores, SVI3
sensors), NVIDIA GPU. Limiting factors observed: Thermal Limit (Tctl ≈ 100 °C within 2–15 s) and
APU STAPM (engages 550–905 s into a sustained load). PPT SLOW is never the binding limit.

## 1. Decisions

| Topic | Decision |
|---|---|
| Sensor source | HWiNFO **shared memory** (`Global\HWiNFO_SENS_SM2`), read via ctypes `OpenFileMappingW`/`MapViewOfFile`. HWiNFO must be running with "Shared Memory Support" on (free edition: re-enable every 12 h). Polling period in HWiNFO: 1000 ms. |
| Telemetry archive | Streamed **CSV in HWiNFO format** (one per test), path stored in SQLite. Parquet maybe later as a cache. |
| Index / history | SQLite `data/throttleid.db` — sessions, tests, events, metrics. Paths stored relative to `data/`. |
| Process model | Test suite runs in a **separate process** (`python -m throttleid.session …`), independent of Streamlit reruns. The page starts it, polls SQLite + CSV, and requests abort via SQLite. |
| Loads (v1) | Cinebench 2024 multi-core, Prime95 Small FFT, FurMark 2. **No** combined Prime95+FurMark, **no** game automation (later). |
| Tool locations | Not bundled. Paths + args in `data/config.json`, editable in the UI, with auto-detect of common install folders. |
| Testability | `throttleid/sim.py` replays a sample HWiNFO CSV into a shared-memory mapping with the identical binary layout, plus a `dummy` load, so the whole pipeline runs without HWiNFO or stress tools. |

## 2. Test suite

| # | Test | Duration | Stop rule |
|---|---|---|---|
| 0 | Pre-flight | — | Checks below must pass (warnings allowed) |
| 1 | Idle baseline | min 2 min, max 10 min | Tctl slope < 0.2 °C/min over last 60 s and CPU package power CV < 10% |
| 2 | Cinebench 2024 multi | ~10 min (`g_CinebenchMinimumTestDuration=600`) | Process exit; score parsed from stdout |
| 3 | Prime95 Small FFT | min 12 min, max 25 min | Adaptive (below) |
| 4 | FurMark 2 | min 8 min, max 15 min | Adaptive (GPU) |
| — | Cooldown (after each load) | max 5 min | Tctl within 3 °C of idle-baseline median |

Full suite ≈ 1 h 45 min fixed; ≈ 1 h with adaptive stopping.

**Adaptive stop (CPU, Prime95)** — stop when elapsed ≥ min AND all hold:
- STAPM has been ≥ 99% for ≥ 3 min (STAPM creeps slowly; the power drop happens at ~99%, so STAPM uses 99% while other limiters use 98%), **or** elapsed ≥ 20 min without STAPM engaging;
- rolling-median package power over the last 3 min stays within ±2% of its mean;
- Tctl slope over the last 3 min < 0.1 °C/min (absolute).

**Adaptive stop (GPU, FurMark)** — elapsed ≥ min AND over the last 3 min: GPU power within ±2%,
GPU temperature and GPU hot-spot slope < 0.1 °C/min (absolute).

Fixed tool settings (must not change between runs): Prime95 Small FFT range, in-place (`TortureMem=0`),
all threads, AVX-512 on/off as configured; FurMark resolution/demo fixed in config.

**Pre-flight checks:** HWiNFO shared memory present and updating; AC power connected
(`psutil.sensors_battery()`); background CPU usage < 5% over 5 s (`psutil.cpu_percent`); active
power plan name (`powercfg /getactivescheme`, recorded); required tool paths exist; ambient
temperature entered by user (°C, recorded); required columns present (see §5).

## 3. Architecture

```
throttleid/
  __init__.py
  hwinfo_sm.py   HWiNFO shared-memory reader
  sim.py         CSV → shared-memory replayer (testing)
  csvlog.py      streaming HWiNFO-format CSV writer
  storage.py     SQLite schema + accessors
  config.py      data/config.json load/save, tool auto-detect
  loads.py       load launchers (cinebench, prime95, furmark, dummy)
  metrics.py     metric functions on a DataFrame, phase/stop detection
  session.py     the suite runner process (CLI entry point)
pages/4_Live_Test.py   Streamlit wizard + live view + history
data/                  created at runtime: throttleid.db, config.json, runs/<session_id>/<test>.csv
```

### 3.1 hwinfo_sm.py
Binary layout (packed, little-endian; always step by the `dwSizeOf…Element` fields so newer
versions with extra fields still parse):

Header: `DWORD signature` ('HWiS' = 0x53695748; 'DEAD' means HWiNFO stopped), `DWORD version`,
`DWORD revision`, `int64 poll_time` (unix seconds), `DWORD offset_sensor`, `DWORD size_sensor`,
`DWORD num_sensor`, `DWORD offset_reading`, `DWORD size_reading`, `DWORD num_reading`.

Sensor element: `DWORD id`, `DWORD instance`, `char name_orig[128]`, `char name_user[128]`.

Reading element: `DWORD type` (0 none,1 temp,2 volt,3 fan,4 current,5 power,6 clock,7 usage,8 other),
`DWORD sensor_index`, `DWORD reading_id`, `char label_orig[128]`, `char label_user[128]`,
`char unit[16]`, `double value, value_min, value_max, value_avg`.

Strings are NUL-terminated, system code page → decode `cp1252`.

API:
```python
class HWiNFOReader:
    def __init__(self, mapping_name: str = r"Global\HWiNFO_SENS_SM2"): ...
    def open(self) -> None            # raises HWiNFONotAvailable
    def close(self) -> None
    def read(self) -> Snapshot        # one consistent snapshot
class Snapshot(NamedTuple):
    poll_time: float                  # unix seconds from header
    columns: list[str]                # f"{label_user} [{unit}]", HWiNFO CSV order, raw (may contain duplicates)
    values: list[float]
    sensor_names: list[str]           # name_user of each reading's sensor (CSV footer row)
    units: list[str]
def unique_columns(columns: list[str]) -> list[str]   # pandas-style dedup: "x", "x.1", "x.2"
```
Column naming matches HWiNFO's CSV header so `metrics.py` works identically on live and archived data.

### 3.2 sim.py
`python -m throttleid.sim <csv> [--mapping Local\ThrottleID_SIM] [--speed 1.0] [--loop]` creates a
mapping with the exact layout above and writes one CSV row per (2 s / speed), updating `poll_time`.
Sensor name per column comes from the CSV's footer row. Yes/No → 1/0. Used by tests and by the
session's `--mapping` option.

### 3.3 csvlog.py
```python
class HWiNFOCsvWriter:
    def __init__(self, path: Path, columns: list[str], units: list[str], sensor_names: list[str]): ...
    def write(self, ts: datetime, values: list[float]) -> None   # appends + flushes
    def close(self) -> None   # writes the 2 footer rows (header repeated, sensor names)
```
Format identical to HWiNFO: `windows-1252`, `\n` line endings, header `Date,Time,"<col>",…,`
(trailing comma), rows `dd.m.yyyy,HH:MM:SS.fff,v1,…,` (trailing comma). Units `Yes/No` written as
`Yes`/`No`; NaN written empty; floats with up to 3 decimals, trailing zeros trimmed. If the process
dies before `close()`, the file still loads with the standard loader (2 data rows lost to `skipfooter`).

### 3.4 storage.py
```sql
sessions(id INTEGER PK, started_at TEXT, ended_at TEXT, status TEXT,   -- running|done|aborted|failed
         power_plan TEXT, ambient_c REAL, on_ac INTEGER, notes TEXT, abort_requested INTEGER DEFAULT 0)
tests(id INTEGER PK, session_id INT, kind TEXT,     -- idle|cinebench|prime95|furmark|cooldown
      started_at TEXT, ended_at TEXT, status TEXT, stop_reason TEXT, csv_path TEXT, score REAL)
events(id INTEGER PK, test_id INT, t_s REAL, kind TEXT, message TEXT)
metrics(test_id INT, name TEXT, value REAL, unit TEXT, PRIMARY KEY(test_id, name))
```
Timestamps ISO-8601 local time. `csv_path` relative to `data/`. WAL mode (reader page + writer process).
Thin accessor functions: `connect(db_path)`, `create_session(...)`, `finish_session(...)`,
`create_test(...)`, `finish_test(...)`, `add_event(...)`, `set_metrics(test_id, dict[name→(value, unit)])`,
`request_abort(session_id)`, `abort_requested(session_id)`, `list_sessions()`, `get_session(id)`,
`get_tests(session_id)`, `get_events(test_id)`, `get_metrics(test_id)`, `metric_history(name, kind)`.

### 3.5 config.py / loads.py
`data/config.json` holds tool paths, args, durations, thresholds (defaults in code, merged with file).
Auto-detect searches Program Files, Program Files (x86), `%LOCALAPPDATA%\Programs`, Downloads, Desktop.

```python
class Load(Protocol):
    kind: str
    def start(self) -> None
    def is_running(self) -> bool
    def stop(self) -> None           # terminate process tree (psutil)
    def result(self) -> dict         # e.g. {"score": 1234.0} or {"errors": [...]}
```
- **Cinebench 2024:** `Cinebench.exe g_CinebenchCpuXTest=true g_CinebenchMinimumTestDuration=600`,
  launched via `cmd /c start /b /wait "parentconsole" <exe> …` so it writes to the console; parse
  `CB\s+([\d.]+)` from stdout. Score `None` if not found (verify on the real install).
- **Prime95:** writes `prime.txt` / `local.txt` keys before launch (`StressTester=1`, `UsePrimenet=0`,
  `MinTortureFFT`, `MaxTortureFFT`, `TortureMem=0`, `TortureTime`, AVX-512 flag — values configurable;
  verify the Small FFT range for the installed version), starts `prime95.exe -t`, stops by killing.
  After stop, scans `results.txt` for `FATAL ERROR` / `ROUNDING` / `hardware failure` lines → `errors`.
- **FurMark 2:** `furmark.exe --demo furmark-gl --width 1280 --height 720 --max-time <s>` (args configurable).
- **dummy:** `python -c "import time; time.sleep(N)"` for tests with the simulator.

### 3.6 metrics.py
Pure functions over a DataFrame loaded/accumulated with the standard conventions (numeric columns,
`t_s` elapsed seconds). Each returns `None` when inputs are missing. Loaded mask: power > 50% of max.

CPU:
- **limiter_share** — % of loaded samples where each of Thermal, STAPM, PPT FAST, PPT SLOW, TDC, EDC
  `[%]` is ≥ 98 (multiple can be active).
- **sustained_power_w** — median package power over the last 50% of loaded samples.
- **watts_at_tjmax** — median package power while Thermal Limit ≥ 98% (cooling capacity).
- **burst_power_w / burst_clock_mhz** — mean over first 30 s of load.
- **sustained_clock_mhz**, **sustained_burst_ratio** (clock and power).
- **time_to_thermal_limit_s**, **time_to_stapm_s** (first Thermal/STAPM ≥ 98% after load start).
- **clock_per_watt** — sustained clock ÷ sustained power.
- **freq_limit_utilisation_pct** — effective clock ÷ `Frequency Limit - Global` (sustained).
- **clock_p1_mhz** — 1st-percentile effective clock (sustained); **core_clock_spread_mhz**.
- **tctl_max_c**, **tjmax_headroom_c** (100 − p95 Tctl), **vrm_max_c** (VDDCR_VDD VRM), **core_temp_spread_c**
  (sustained, per-core temps).
- **thermal_resistance_c_per_w** — (Tctl − ambient) ÷ power, only if not thermal-limited (> 50% of time < 98%).
- **cooldown_tau_s** — time for Tctl to fall 63% of the way to idle (cooldown tests).

GPU (FurMark): **gpu_sustained_power_w**, **gpu_burst/sustained clock**, **gpu_temp_max_c**,
**gpu_hotspot_max_c**, **gpu_mem_junction_max_c**, **gpu_limit_share** (% time each
`Performance Limit - *` flag is Yes), **gpu_fan_max_rpm**.

Live:
```python
def detect_events(df, state) -> list[tuple[float, str, str]]   # thermal_limit, stapm_engaged, steady_state, load_start, load_end
def should_stop(df, kind, cfg) -> tuple[bool, str]              # adaptive stop rules of §2
def idle_settled(df) -> bool
def cooled_down(df, idle_tctl) -> bool
```

### 3.7 session.py
`python -m throttleid.session --session-id N [--mapping NAME] [--tests idle,cinebench,prime95,furmark] [--dummy]`
Loop at 1 Hz: read snapshot → append CSV → update in-memory DataFrame → `detect_events` → stop rules
→ check `abort_requested` → advance state machine. On each test end: close CSV, compute metrics,
store. On abort/exception: stop the load, close files, mark aborted/failed. Writes events as they occur.

### 3.8 pages/4_Live_Test.py
1. **Setup:** tool paths (auto-detected, editable), test selection, ambient temp, pre-flight results.
2. **Run:** start button spawns the session process; `st.fragment(run_every=2)` shows current test,
   elapsed/target, live charts (clock, package power, Tctl, limiter %; GPU charts for FurMark), event
   log, live metric tiles, Abort button.
3. **Results/History:** per-test metric table, comparison of `watts_at_tjmax` etc. across sessions,
   link to open a test's CSV in the CPU Throttle Checker.

## 3.9 Verified on the target machine (2026-11-24)
Tools in `O:\Software` (paths saved in `data/config.json`):
- **Cinebench R23** (not 2024): same CLI flags. R23 is single-instance — a launch while a window is
  open hands off and exits at once, so pre-flight fails if any stress tool is already running.
  With `parentconsole` it writes `CB <score>` to the parent's *console* (not redirected stdout), so
  it runs under a hidden console (cmd.exe, lingering 5 s after exit) whose screen buffer is read via
  AttachConsole — verified: single pass ≈ 60 s, score 15 855–16 065.
- **HWiNFO shared memory:** 305 readings (CSV logs had a 98-column subset; we log all). The CSV-only
  "(avg)" group columns are absent and are recreated in `hwinfo_sm.add_group_averages`;
  `Core Effective Clocks (avg)` comes from `Average Effective Clock` (per-thread T1 values read ≈ 0
  live). `Total CPU Usage [%]` is available and drives CPU `load_end` detection; GPU tests use GPU power.
- **Real 6-min smoke session** (shortened durations): all 7 steps done, events and metrics stored,
  CSVs load with both loaders.
- **Prime95 30.19:** `-t` with our `prime.txt` starts the torture test directly (no first-run dialog),
  100% CPU on all threads, clean stop. Thread keys are `TortureCores` / `TortureHyperthreading`
  (not `TortureThreads`). FFT range 36–248K is our fixed custom range (30.x derives its "Small FFTs"
  preset from cache sizes); keep it constant between runs.
- **FurMark 2:** `--demo furmark-gl --width --height --max-time` verified; renders on the RTX 4070
  Laptop GPU and exits by itself at max-time.
- Pre-flight additionally warns when the NVIDIA enforced power limit is < 60% of the maximum
  (observed: 40 W of 140 W in a low-power laptop mode, GPU capped at ~45% load).

## 3.10 Live dashboard (NiceGUI) — replaces pages/4_Live_Test.py
Streamlit can't push updates (polling + full chart redraws, no programmatic navigation), so the live
tool moves to **NiceGUI 4** (`live_app.py`, port 8080). The Streamlit CSV-analysis pages stay.

- **Server push, 1 Hz:** a `ui.timer(1.0)` per client appends only new samples to ECharts series
  (no full redraw, zoom preserved). New CSV rows are read incrementally (byte offset tail), never the
  whole file.
- **Two data sources, same dashboard:** while a test session runs, tail that session's current CSV
  (+ `status.json`, events from SQLite); when none runs, **Monitor mode** reads HWiNFO shared memory
  directly (nothing recorded) — usable while gaming.
- **Throttle alerts:** `metrics.throttle_status(df) -> list[Alert]` over the last ~5 s, shown as a
  banner row at the top (red = throttling, amber = limited, green = OK) for CPU and GPU separately:
  - CPU thermal throttling — `Thermal Limit [%]` ≥ 98 (Tctl at TjMax).
  - CPU skin-temperature limit — `APU STAPM Limit [%]` ≥ 99.
  - CPU power/current limited — PPT FAST/SLOW, TDC, EDC ≥ 98 (amber).
  - GPU thermal throttling — `Performance Limit - Thermal [Yes/No]` = Yes, or hot spot ≥ 100 °C.
  - GPU power limited — `Performance Limit - Power` = Yes (amber; expected under FurMark).
  - GPU voltage/reliability limit — informational.
  Each alert carries the evidence (e.g. "Tctl 100.2 °C, clock 4210 MHz, 4.2 s"). Throttle episodes
  are also logged as events during sessions.
- **Layout:** header (mode, session step timeline idle → Cinebench → … with current step highlighted,
  elapsed/target, Abort) · alert banners · CPU and GPU chart panels side by side (CPU: clock + package
  power; Tctl + Thermal/STAPM %. GPU: power + clock; temp/hot spot/mem junction + limit flags) · metric
  tiles · event log. Setup and History are separate pages; Start navigates to the dashboard.

## 3.11 Run report (History → `/run/{session_id}`)
Selecting a session in History opens a dashboard for that finished run whose job is to let the user
conclude **"is this PC throttling, how badly, and why?"**

Logic in `throttleid/report.py` (pure, testable; works on any stored session):
- `throttle_timeline(df)` — per-sample CPU/GPU throttle conditions (same rules as
  `metrics.throttle_status`) merged into intervals ≥ 3 s, for red/amber chart shading.
- `analyse_test(...)` → `TestReport` (metrics, timeline, findings, verdict) and
  `analyse_session(conn, session_id, data_dir)` → `SessionReport` (per-test reports + overall CPU / GPU
  verdict + top findings). Findings are plain-language with evidence numbers and a level
  (throttle / limited / ok / info), e.g. "CPU at TjMax (100 °C) for 98% of the load — sustained clock
  3950 MHz = 78% of max boost (5070 MHz)"; "STAPM (skin-temperature) limit engaged after 9:16 — package
  power 85 → 68 W"; "GPU power capped at 50 W (max 140 W) — laptop low-power mode?";
  "Hot spot runs 24 °C above GPU core — check paste/mount"; "Prime95 reported errors — unstable".
- Verdict per domain: **Throttling** (thermal/STAPM limits govern performance for a large share of
  load), **Limited** (power/current limits, not heat), **OK** (no limits, temperature headroom).

Page `throttleid/ui/run_report.py`:
- Header (date, status, power plan, ambient, tests, Cinebench score) and two big verdict cards
  (CPU, GPU) with the key findings.
- One tab per test: verdict chip, findings, the same CPU/GPU charts as the live dashboard with throttle
  shading over the whole run, a metrics grid where each value has a one-line meaning and is coloured
  good/bad, and the event log.

## 3.12 Optional game benchmarks (manual, after the suite)
After the last planned test and its cooldown the session does **not** end: it enters **awaiting choice**
and the dashboard asks: *Run a game benchmark* (optional game name) or *Finish session*. Each game run
adds a `game` test (+ cooldown) and returns to awaiting choice, until the user finishes. No choice for
30 min → the session finishes by itself.

**Recording:** nothing is recorded while awaiting a choice (the dashboard still shows Monitor-style live
data). Recording starts the moment the user clicks *Run a game benchmark* and runs continuously until
that game test ends — one CSV per game, covering launch, menus, the benchmark and exit. The launch/menu
part is the baseline that detection needs, files are small (~1 MB / 10 min), and keeping it lets the
report show (and later adjust) where the benchmark was. Then a normal cooldown test, then awaiting choice.

**Detection** (`throttleid/gamedetect.py`, pure + incremental) on load signal L = GPU power + CPU
package power (rolling median 5 s), plus the frame rate when present (see *FPS source* below):
1. *Waiting for game*: until `GPU Core Load` ≥ 40% for 5 s → event `game_detected`.
2. *In game (menus)*: menu level M = median L over the last 30 s outside a benchmark. Benchmark start when
   L ≥ max(1.15·M, M + 10 W) for ≥ 15 s, **or** FPS falls ≥ 30% below the menu FPS while GPU load ≥ 80% for
   ≥ 15 s (heavy uncapped menus); start is back-dated to the first sample of the step → `benchmark_start`.
   Frame rates are ignored while GPU load < 50% (loading screens render hundreds of FPS).
   **Step at detection** (RDR2): when the game is detected ≥ 45 s into the recording after ≥ 15 s of low
   load (median GPU load ≤ 30%, level P), and load then stays heavy (GPU ≥ 85%, L ≥ max(1.4·P, P + 40 W))
   for 60 s with no gap > 20 s, the benchmark starts at the detection time (the game loaded at low load and
   went straight into the benchmark, so there is no menu to measure M from).
3. *Benchmark*: ends when L ≤ 1.05·M or GPU load < 30% for ≥ 20 s (back-dated) → `benchmark_end`; then
   back to state 2, so a second run in the same game is detected as another segment. The 20 s hold bridges
   loading screens between benchmark scenes (RDR2: 5–11 s).
   **Report fallback** (`gamedetect.detect_offline`): when the state machine finds nothing, the report takes
   the last heavy block (GPU ≥ 85%, L ≥ 0.8 × the recording's 90th percentile; gaps ≤ 15 s merged; ≥ 30 s;
   starting ≥ 45 s into the recording after a lead-in with median GPU load ≤ 50%), labelled "found after
   the run". Real Cyberpunk and RDR2 recordings in `tests/fixtures/games/` guard against tuning to one game.
4. Game test ends when the user clicks *Done with this game*, or GPU load stays idle (< 15%) for 60 s
   after a benchmark (game closed).
Manual overrides on the dashboard: *Benchmark started now* / *Benchmark ended now* (events
`benchmark_start`/`benchmark_end` with `manual`). Not detected at all → metrics fall back to the whole
in-game period and the report says so.

**Results per game test** (computed on the benchmark segment(s)): CPU *and* GPU metrics + throttle
shares, FPS average, 1% low (1st percentile FPS), frame-time p99, GPU-bound share (PresentMon
`GPU Busy` ≥ 90% of `Frame Time`), segment start/end/duration. Report game tabs show both CPU and GPU.

**FPS source** (added after real Cyberpunk 2077 runs, where HWiNFO's PresentMon froze on one value for
the whole benchmark — also happens with windowed games): `throttleid/rtss.py` reads RivaTuner Statistics
Server's `RTSSSharedMemoryV2` directly (FPS = 1000·frames/(time1−time0) of RTSS's averaging window, frame
time = last frame). Of the hooked processes, known non-games (browsers, launchers, overlays) are ignored;
the foreground one wins, else the most recently updated. Real-hardware readers append `RTSS Framerate
[FPS]` / `RTSS Frame Time [ms]` to every snapshot (NaN without RTSS, so the column set is stable);
simulation never does. `metrics.frame_rate` merges per sample: RTSS, else PresentMon, with frozen
PresentMon runs (≥ 5 identical FPS + GPU Busy samples, `presentmon_frozen`) blanked. GPU-bound share
still needs PresentMon (RTSS has no GPU Busy). Pre-flight warns when games are ticked and RTSS is not
running; the report names the source and flags benchmark time with no usable FPS.

**Plumbing:** `commands` table in SQLite (page → runner: `game <name>`, `finish`, `mark_start`,
`mark_end`, `end_game`); `tests.label` column (game name); `status.json` gains `phase`
`awaiting_choice` and `game_state`.

## 4. Phases
1. **Core (now):** modules above, simulator, live page. Verified with simulator + dummy loads.
2. On real hardware: verify Cinebench score parsing, Prime95 config keys, FurMark args.
3. Later: refactor `pages/2_CPU_Throttle_Checker.py` onto `metrics.py` (drop misleading metrics:
   PPT SLOW alerts, slope thresholds, intra-cycle drop, VRM-vs-die ramp, Perf Efficiency vs boost);
   GPU page; combined CPU+GPU test; game benchmark profiles with image-matching automation.

## 5. Required columns
CPU: `CPU Package Power [W]`, `Core Effective Clocks (avg) [MHz]`, `CPU (Tctl/Tdie) [°C]`,
`Thermal Limit [%]`. Optional: `APU STAPM Limit [%]`, `CPU PPT FAST Limit [%]`, `CPU PPT SLOW Limit [%]`,
`CPU TDC Limit [%]`, `CPU EDC Limit [%]`, `Frequency Limit - Global [MHz]`,
`CPU VDDCR_VDD VRM (SVI3 TFN) [°C]`, per-core temps/clocks, `CPU Fan [RPM]`.
GPU: `GPU Power [W]`, `GPU Temperature [°C]`, `GPU Clock [MHz]`. Optional: `GPU Hot Spot Temperature [°C]`,
`GPU Memory Junction Temperature [°C]`, `Performance Limit - * [Yes/No]`, `GPU Fan [RPM]`.
