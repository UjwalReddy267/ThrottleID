import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CPU Throttle Checker", layout="wide")

st.title("CPU Throttle Checker")
st.write("Upload a HWiNFO CSV log of a CPU load test to see what limits sustained performance "
         "and how much heat the cooler can actually remove.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"], help="Limit 200MB per file • CSV")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LIMIT_HIT = 98.0  # a firmware limiter at >= this % is considered "binding"

LIMITERS = {  # label -> HWiNFO column
    'Thermal': 'Thermal Limit [%]',
    'STAPM': 'APU STAPM Limit [%]',
    'PPT FAST': 'CPU PPT FAST Limit [%]',
    'PPT SLOW': 'CPU PPT SLOW Limit [%]',
    'TDC': 'CPU TDC Limit [%]',
    'EDC': 'CPU EDC Limit [%]',
}
LIMITER_COLORS = {
    'Thermal': 'red', 'STAPM': 'orange', 'PPT FAST': 'gold',
    'PPT SLOW': 'purple', 'TDC': 'deepskyblue', 'EDC': 'limegreen',
    'None': 'gray',
}
LIMITER_ADVICE = {
    'Thermal': "The CPU sits at TjMax and sheds clocks to stay there — **cooling is the bottleneck**. "
               "Cleaning the fans/heatsink, repasting, a laptop stand or a more aggressive fan profile "
               "raise sustained performance.",
    'STAPM': "The OEM skin-temperature budget (STAPM) is capping power to keep the chassis "
                         "comfortable. This is firmware policy tied to chassis temperature: better airflow "
                         "under the laptop or a performance power mode delays it.",
    'PPT FAST': "The short-term package power limit is the cap. This is a firmware power setting, not a cooling problem.",
    'PPT SLOW': "The sustained package power limit is the cap — the cooler has headroom. Only a higher "
                "power mode / limit raises performance.",
    'TDC': "The sustained VRM current limit is the cap (electrical, not thermal).",
    'EDC': "The peak VRM current limit is the cap (electrical, not thermal).",
    'None': "No firmware limit reached ≥98%. The workload may not load every core, or an OEM "
            "frequency cap is active.",
}

VRM_COLS = {
    'Core VRM': 'CPU VDDCR_VDD VRM (SVI3 TFN) [°C]',
    'SoC VRM': 'CPU VDDCR_SOC VRM (SVI3 TFN) [°C]',
    'MISC VRM': 'CPU VDD_MISC VRM (SVI3 TFN) [°C]',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_col(columns, pattern):
    rx = re.compile(pattern, re.IGNORECASE)
    return next((c for c in columns if rx.search(c)), None)


def isnum(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def fmt(v, spec, unit=''):
    return f"{v:{spec}}{unit}" if isnum(v) else "N/A"


def first_time(mask, t):
    idx = mask[mask].index
    return float(t.loc[idx[0]]) if len(idx) else None


def layout(fig, title, x_title, y_title, y2_title=None, height=420, y2_range=None):
    lay = dict(
        title=title, xaxis_title=x_title, yaxis=dict(title=y_title),
        hovermode="x unified", height=height,
        margin=dict(l=0, r=60 if y2_title else 0, t=40, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    if y2_title:
        lay['yaxis2'] = dict(title=y2_title, overlaying='y', side='right', showgrid=False)
        if y2_range:
            lay['yaxis2']['range'] = y2_range
    fig.update_layout(**lay)


def hline_y2(fig, y, color, text):
    fig.add_shape(type='line', xref='paper', x0=0, x1=1, yref='y2', y0=y, y1=y,
                  line=dict(color=color, dash='dash', width=1))
    fig.add_annotation(xref='paper', x=1, yref='y2', y=y, text=text, showarrow=False,
                       xanchor='right', yanchor='bottom', font=dict(color=color, size=10))


def shade_windows(fig, burst_win, ss_win):
    fig.add_vrect(x0=burst_win[0], x1=burst_win[1], fillcolor="green", opacity=0.10,
                  line_width=0, annotation_text="Burst", annotation_position="top left")
    fig.add_vrect(x0=ss_win[0], x1=ss_win[1], fillcolor="gray", opacity=0.12,
                  line_width=0, annotation_text="Steady state", annotation_position="top left")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def run(df, has_time):
    clock_col = 'Core Effective Clocks (avg) [MHz]'
    power_col = 'CPU Package Power [W]'
    missing = [c for c in (clock_col, power_col) if c not in df.columns]
    if missing:
        st.error(f"Missing required columns in CSV: {', '.join(missing)}")
        return

    for c in df.columns:
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=[clock_col, power_col])
    if len(df) < 10:
        st.warning("Not enough valid samples (fewer than 10) to analyse.")
        return

    if has_time:
        t_vals = (df.index - df.index[0]).total_seconds().values.astype(float)
        x_label = "Time (s)"
    else:
        t_vals = np.arange(len(df), dtype=float)
        x_label = "Time (samples)"
    df = df.reset_index(drop=True)
    df['t'] = t_vals
    t = df['t']
    dt = float(np.median(np.diff(t_vals))) if len(t_vals) > 1 else 1.0

    clk, pw = df[clock_col], df[power_col]

    # --- Optional columns ---
    cols = df.columns
    tctl_col = find_col(cols, r'Tctl')
    usage_col = find_col(cols, r'^Total CPU Usage')
    freq_limit_col = 'Frequency Limit - Global [MHz]' if 'Frequency Limit - Global [MHz]' in cols else None
    vid_col = 'Core VIDs (avg) [V]' if 'Core VIDs (avg) [V]' in cols else None
    die_avg_col = 'CPU Die (average) [°C]' if 'CPU Die (average) [°C]' in cols else None
    limiters = {k: c for k, c in LIMITERS.items() if c in cols and df[c].notna().any()}
    thermal_col = limiters.get('Thermal')
    stapm_col = limiters.get('STAPM')
    vrms = {k: c for k, c in VRM_COLS.items() if c in cols and df[c].notna().any()}

    # --- Inferred defaults ---
    inferred_max_clock = 5100
    if freq_limit_col and pd.notna(df[freq_limit_col].max()):
        inferred_max_clock = int(np.ceil(df[freq_limit_col].max()))
    else:
        core_clock_cols = [c for c in cols if re.match(r'^Core \d+ Clock', c)]
        if core_clock_cols and pd.notna(df[core_clock_cols].max().max()):
            inferred_max_clock = int(np.ceil(df[core_clock_cols].max().max()))

    inferred_tjmax = 100.0
    if tctl_col and thermal_col:
        at_lim = df.loc[df[thermal_col] >= 99, tctl_col].dropna()
        if len(at_lim) >= 3:
            inferred_tjmax = float(round(at_lim.median()))

    # --- Settings ---
    st.markdown("---")
    s1, s2, s3, s4 = st.columns(4)
    max_boost_clock = s1.number_input(
        "Rated max boost clock (MHz)", min_value=1000, value=inferred_max_clock, step=50,
        help="Inferred from the peak of 'Frequency Limit - Global' (or highest core clock). Used as a reference line.")
    tjmax = s2.number_input(
        "TjMax (°C)", min_value=60.0, max_value=115.0, value=inferred_tjmax, step=1.0,
        help="Inferred from Tctl while 'Thermal Limit' ≥ 99%. Most AMD laptop chips use 100 °C, Zen 4/5 desktop 95 °C.")
    ambient = s3.number_input(
        "Room temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.5,
        help="Not logged by HWiNFO — enter it for an accurate thermal resistance (°C/W).")
    if usage_col:
        load_thr = s4.slider("Load threshold (Total CPU Usage %)", 10, 95, 80,
                             help="Samples at or above this CPU usage count as 'under load'.")
        load = df[usage_col] >= load_thr
        load_basis = f"Total CPU Usage ≥ {load_thr}%"
    else:
        load_thr = s4.slider("Load threshold (% of peak package power)", 10, 90, 50,
                             help="Samples at or above this share of peak power count as 'under load'.")
        load = pw >= pw.max() * load_thr / 100
        load_basis = f"package power ≥ {load_thr}% of peak ({pw.max() * load_thr / 100:.0f} W)"

    if load.sum() < 5:
        st.error("No sustained load detected in this log. Lower the load threshold or check the log.")
        return

    load_idx = load[load].index
    load_start, load_end = float(t[load_idx[0]]), float(t[load_idx[-1]])
    load_dur = load_end - load_start

    # Burst = first 30 s of load; steady state = later part of the load
    burst_win = (load_start, load_start + 30)
    burst = load & (t >= burst_win[0]) & (t <= burst_win[1])
    if burst.sum() < 2:
        burst = pd.Series(False, index=df.index)
        burst[load_idx[:3]] = True
        burst_win = (load_start, float(t[load_idx[:3][-1]]))

    default_ss_start = load_start + min(max(60.0, 0.4 * load_dur), 0.8 * load_dur)
    t_min, t_max = float(t.min()), float(t.max())
    ss_win = st.slider(
        "Steady-state window (s)", min_value=t_min, max_value=t_max,
        value=(round(default_ss_start, 1), round(load_end, 1)), step=max(dt, 0.1),
        help="Window used for all 'sustained' metrics. Defaults to the last ~60% of the load (min. 60 s after load starts).")
    ss = load & (t >= ss_win[0]) & (t <= ss_win[1])
    if ss.sum() < 3:
        st.warning("Steady-state window has fewer than 3 loaded samples — falling back to the whole load period.")
        ss = load.copy()
        ss_win = (load_start, load_end)

    # Data quality notes
    st.caption(f"Sampling interval {dt:.1f} s · {len(df)} samples · load detected by {load_basis} "
               f"({load_start:.0f}–{load_end:.0f} s) · steady state {ss_win[0]:.0f}–{ss_win[1]:.0f} s "
               f"({int(ss.sum())} samples)")
    notes = []
    if dt > 1.5:
        notes.append(f"Logging every {dt:.0f} s blurs the burst phase and time-to-throttle. Set HWiNFO's logging interval to 1000 ms.")
    if not usage_col:
        notes.append("Enable **Total CPU Usage** in HWiNFO so load is detected from usage instead of power.")
    if load_dur < 300:
        notes.append(f"Load lasted only {load_dur:.0f} s. Run ≥ 10 min to reach thermal steady state (≥ 30 min to see STAPM).")
    for n in notes:
        st.info(n)

    # -----------------------------------------------------------------------
    # Core metrics
    # -----------------------------------------------------------------------
    burst_clk, ss_clk = clk[burst].mean(), clk[ss].median()
    burst_pw, ss_pw = pw[burst].mean(), pw[ss].median()
    clk_ratio = ss_clk / burst_clk * 100 if burst_clk else np.nan
    pw_ratio = ss_pw / burst_pw * 100 if burst_pw else np.nan
    clk_p1 = clk[ss].quantile(0.01)
    limit_util = (clk[ss] / df.loc[ss, freq_limit_col]).median() * 100 if freq_limit_col else None

    # Per-core effective clock spread (threads averaged per core)
    core_thread_cols = {}
    for c in cols:
        m = re.match(r'^Core (\d+) T\d+ Effective Clock', c)
        if m:
            core_thread_cols.setdefault(int(m.group(1)), []).append(c)
    per_core_clk = {n: df.loc[ss, cs].mean(axis=1).median() for n, cs in sorted(core_thread_cols.items())}
    core_clk_spread = (max(per_core_clk.values()) - min(per_core_clk.values())) if len(per_core_clk) >= 2 else None

    # Limiter attribution
    lim_df = pd.DataFrame({k: df[c] for k, c in limiters.items()})
    if not lim_df.empty:
        pct_at_limit = (lim_df[load] >= LIMIT_HIT).mean() * 100
        filled = lim_df.fillna(-1)
        dom_series = filled.idxmax(axis=1).where(filled.max(axis=1) >= LIMIT_HIT, 'None')
        dom_share = dom_series[ss].value_counts(normalize=True) * 100
        dominant = dom_share.index[0]
    else:
        pct_at_limit = pd.Series(dtype=float)
        dom_series = pd.Series('None', index=df.index)
        dom_share = pd.Series({'None': 100.0})
        dominant = None

    # Thermal / cooling capacity
    if thermal_col:
        pegged = df[thermal_col] >= LIMIT_HIT
    elif tctl_col:
        pegged = df[tctl_col] >= tjmax - 1
    else:
        pegged = None
    w_at_tjmax = pw[ss & pegged].median() if pegged is not None and (ss & pegged).sum() >= 3 else None
    r_th = ((df[tctl_col] - ambient) / pw)[ss].median() if tctl_col else None
    t_throttle = first_time(load & pegged & (t >= load_start), t) if pegged is not None else None
    time_to_throttle = t_throttle - load_start if t_throttle is not None else None
    t_stapm = first_time(load & (df[stapm_col] >= LIMIT_HIT), t) if stapm_col else None
    time_to_stapm = t_stapm - load_start if t_stapm is not None else None
    headroom = tjmax - df.loc[ss, tctl_col].quantile(0.95) if tctl_col else None

    # Power stability
    ss_pw_cv = pw[ss].std() / pw[ss].mean() * 100 if pw[ss].mean() else None
    inner = (t >= load_start) & (t <= load_end)
    dips = (~load) & inner
    idle_dips = int((dips & ~dips.shift(fill_value=False)).sum())

    # Efficiency drift inside steady state (first vs last quarter)
    ss_idx = ss[ss].index
    q = max(1, len(ss_idx) // 4)
    early, late = ss_idx[:q], ss_idx[-q:]
    d_clk = (clk[late].mean() / clk[early].mean() - 1) * 100
    d_pw = (pw[late].mean() / pw[early].mean() - 1) * 100
    burst_eff = clk[burst].mean() / pw[burst].mean() if pw[burst].mean() else None
    ss_eff = ss_clk / ss_pw if ss_pw else None
    d_eff = (clk[late].mean() / pw[late].mean()) / (clk[early].mean() / pw[early].mean()) * 100 - 100
    vid_burst = df.loc[burst, vid_col].mean() if vid_col else None
    vid_ss = df.loc[ss, vid_col].median() if vid_col else None
    heat_driven_loss = d_clk < -2 and abs(d_pw) < 3

    # Cooldown time constant (needs ≥ 30 s idle tail after the load)
    tau = None
    if tctl_col and (t_max - load_end) >= 30:
        tail = t > load_end
        T = df[tctl_col]
        T0, Tf = T[load_idx[-1]], T[tail].iloc[-1]
        if pd.notna(T0) and pd.notna(Tf) and T0 - Tf > 3:
            t63 = first_time(tail & (T <= T0 - 0.632 * (T0 - Tf)), t)
            tau = t63 - load_end if t63 is not None else None

    # -----------------------------------------------------------------------
    # Verdict
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Verdict", divider="gray")

    dom_name = {'STAPM': 'STAPM (skin temperature)', 'TDC': 'TDC (sustained current)',
                'EDC': 'EDC (peak current)'}.get(dominant, dominant)
    dom_txt = (f"**Dominant limiter: {dom_name}** ({dom_share.iloc[0]:.0f}% of steady state)"
               if dominant else "**No firmware limiter columns in this log**")
    clk_txt = (f"Sustained clock is **{clk_ratio:.0f}%** of burst ({ss_clk:.0f} vs {burst_clk:.0f} MHz); "
               f"sustained power is {pw_ratio:.0f}% of burst ({ss_pw:.0f} vs {burst_pw:.0f} W).")
    msg = f"{dom_txt}. {clk_txt}\n\n{LIMITER_ADVICE.get(dominant, '')}"
    if not isnum(clk_ratio) or clk_ratio >= 95:
        st.success(msg)
    elif clk_ratio >= 85:
        st.warning(msg)
    else:
        st.error(msg)

    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("Dominant limiter", dominant or "N/A",
              help=f"Firmware limit closest to 100% (≥{LIMIT_HIT:.0f}%) for the largest share of the steady state.")
    h2.metric("Sustained W @ TjMax", fmt(w_at_tjmax, '.1f', ' W'),
              help="Median package power while thermally limited in the steady state. This is the heat your cooler "
                   "removes at TjMax — the best number for comparing logs (higher = better cooling). "
                   "N/A = never thermally limited.")
    h3.metric("Sustained clock", fmt(ss_clk, '.0f', ' MHz'),
              delta=f"{clk_ratio - 100:+.1f}% vs burst" if isnum(clk_ratio) else None)
    h4.metric("Time to throttle", fmt(time_to_throttle, '.0f', ' s'),
              help="Seconds from load start until the thermal limit is first reached. "
                   f"Resolution is limited by the {dt:.0f} s sampling interval.")
    h5.metric("Thermal resistance", fmt(r_th, '.2f', ' °C/W'),
              help="(Tctl − room temperature) ÷ package power, median over the steady state. Lower = better cooling. "
                   "Depends on the room temperature you entered.")

    if w_at_tjmax is not None:
        st.caption("Compare **Sustained W @ TjMax** and **Thermal resistance** between logs of the same benchmark "
                   "(before/after cleaning, repaste, stand, fan mode) — they track the cooler, not the workload.")

    # -----------------------------------------------------------------------
    # Row 1: Limiters | Clocks
    # -----------------------------------------------------------------------
    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("1. Limiter Breakdown", divider="red",
                     help="Which firmware limit is holding the CPU back. A limiter at ≥98% is binding. "
                          "'Dominant' = the limiter closest to 100% at each sample.")
        if lim_df.empty:
            st.info("ℹ️ No limiter columns (Thermal Limit, STAPM, PPT, TDC, EDC) found in this log.")
        else:
            labels = list(limiters.keys())
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                y=labels, x=[pct_at_limit.get(k, 0) for k in labels], orientation='h',
                name='% of load time at limit', marker_color='lightgray',
                text=[f"{pct_at_limit.get(k, 0):.0f}%" for k in labels], textposition='outside'))
            fig_bar.add_trace(go.Bar(
                y=labels, x=[dom_share.get(k, 0) for k in labels], orientation='h',
                name='% of steady state as dominant limiter',
                marker_color=[LIMITER_COLORS.get(k, 'gray') for k in labels],
                text=[f"{dom_share.get(k, 0):.0f}%" for k in labels], textposition='outside'))
            fig_bar.update_layout(
                barmode='group', height=300, xaxis=dict(title="% of time", range=[0, 115]),
                yaxis=dict(autorange='reversed'), margin=dict(l=0, r=0, t=10, b=40),
                legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5))
            st.plotly_chart(fig_bar, width="stretch")

            fig_lim = go.Figure()
            for k, c in limiters.items():
                fig_lim.add_trace(go.Scatter(x=t, y=df[c], mode='lines', name=k,
                                             line=dict(color=LIMITER_COLORS.get(k), width=1.5)))
            fig_lim.add_hline(y=100, line_dash="dash", line_color="white", annotation_text="Limit")
            shade_windows(fig_lim, burst_win, ss_win)
            layout(fig_lim, "Limiter Utilisation Over Time", x_label, "% of limit", height=380)
            st.plotly_chart(fig_lim, width="stretch")

    with col_b:
        st.subheader("2. Clocks: Burst vs Sustained", divider="blue",
                     help="Burst = first 30 s of load. Sustained = median over the steady-state window.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Burst clock", fmt(burst_clk, '.0f', ' MHz'))
        c2.metric("Sustained clock", fmt(ss_clk, '.0f', ' MHz'),
                  delta=f"{clk_ratio - 100:+.1f}%" if isnum(clk_ratio) else None)
        c3.metric("1% low clock", fmt(clk_p1, '.0f', ' MHz'),
                  help="1st percentile of the effective clock in the steady state — captures dips the median hides.")
        c4, c5, c6 = st.columns(3)
        c4.metric("Clock vs allowed limit", fmt(limit_util, '.1f', '%'),
                  help="Effective clock ÷ 'Frequency Limit - Global' (median). Near 100% = the cores run at the speed "
                       "firmware allows; well below = cores are idle/stalled, not limited.")
        c5.metric("Per-core clock spread", fmt(core_clk_spread, '.0f', ' MHz'),
                  help="Fastest minus slowest core (steady-state median). Large values point to parked or "
                       "individually limited cores.")
        c6.metric("Sustained vs rated boost", fmt(ss_clk / max_boost_clock * 100, '.0f', '%'),
                  help="All-core sustained clock as a share of the rated single-core boost. Never 100% under all-core "
                       "load — use it to compare logs, not as a pass/fail.")

        if isnum(clk_ratio) and clk_ratio < 85:
            st.error(f"🚨 Sustained clock dropped {100 - clk_ratio:.0f}% below burst.")
        elif isnum(clk_ratio) and clk_ratio < 95:
            st.warning(f"⚠️ Sustained clock is {100 - clk_ratio:.0f}% below burst.")
        else:
            st.success("✅ Clocks hold within 5% of burst.")
        if core_clk_spread is not None and core_clk_spread > 300:
            st.warning(f"⚠️ Cores differ by {core_clk_spread:.0f} MHz in the steady state — check for parked cores "
                       "or a workload that doesn't load every core.")

        fig_clk = go.Figure()
        fig_clk.add_hline(y=max_boost_clock, line_dash="solid", line_color="green", annotation_text="Rated max boost",
                          annotation_position="bottom right")
        fig_clk.add_trace(go.Scatter(x=t, y=clk, mode='lines', name='Effective clock (avg)',
                                     line=dict(color='deepskyblue')))
        if freq_limit_col:
            fig_clk.add_trace(go.Scatter(x=t, y=df[freq_limit_col], mode='lines', name='Frequency limit (global)',
                                         line=dict(color='orange', width=1.5)))
        if thermal_col:
            fig_clk.add_trace(go.Scatter(x=t, y=df[thermal_col], mode='lines', name='Thermal limit [%]',
                                         line=dict(color='red', width=1.2, dash='dot'), yaxis='y2'))
        shade_windows(fig_clk, burst_win, ss_win)
        layout(fig_clk, "Clocks & Frequency Limit", x_label, "MHz",
               y2_title="Thermal limit [%]" if thermal_col else None, y2_range=[0, 110])
        st.plotly_chart(fig_clk, width="stretch")

    # -----------------------------------------------------------------------
    # Row 2: Power & cooling | Efficiency
    # -----------------------------------------------------------------------
    st.markdown("---")
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("3. Power & Cooling Capacity", divider="orange",
                     help="How much power the CPU sustains, and how much of it the cooler can remove at TjMax.")
        p1, p2, p3 = st.columns(3)
        p1.metric("Burst power", fmt(burst_pw, '.1f', ' W'))
        p2.metric("Sustained power", fmt(ss_pw, '.1f', ' W'),
                  delta=f"{pw_ratio - 100:+.1f}%" if isnum(pw_ratio) else None)
        p3.metric("Sustained W @ TjMax", fmt(w_at_tjmax, '.1f', ' W'))
        p4, p5, p6 = st.columns(3)
        p4.metric("Thermal resistance", fmt(r_th, '.2f', ' °C/W'))
        p5.metric("Power variation (CV)", fmt(ss_pw_cv, '.1f', '%'),
                  help="Standard deviation ÷ mean of steady-state power. High values = power oscillating "
                       "(limiter hunting or a bursty workload).")
        p6.metric("Idle dips during load", f"{idle_dips}",
                  help="Times power fell below the load threshold mid-run (e.g. Cinebench scene reloads). "
                       "They are excluded from steady-state metrics.")

        if w_at_tjmax is None and pegged is not None:
            st.success("✅ The CPU never reached its thermal limit in the steady state — the cooler has headroom.")
        if ss_pw_cv is not None and ss_pw_cv > 10:
            st.warning(f"⚠️ Steady-state power varies by {ss_pw_cv:.0f}% — limiters may be hunting.")

        fig_pw = go.Figure()
        fig_pw.add_trace(go.Scatter(x=t, y=pw, mode='lines', name='Package power', line=dict(color='orange')))
        fig_pw.add_hline(y=burst_pw, line_dash="dot", line_color="green", annotation_text=f"Burst {burst_pw:.0f} W")
        fig_pw.add_hline(y=ss_pw, line_dash="dot", line_color="gray", annotation_text=f"Sustained {ss_pw:.0f} W",
                         annotation_position="bottom right")
        if tctl_col:
            fig_pw.add_trace(go.Scatter(x=t, y=df[tctl_col], mode='lines', name='Tctl',
                                        line=dict(color='red', width=1.2), yaxis='y2'))
            hline_y2(fig_pw, tjmax, 'red', f"TjMax {tjmax:.0f} °C")
        shade_windows(fig_pw, burst_win, ss_win)
        layout(fig_pw, "Package Power & Tctl", x_label, "Power [W]",
               y2_title="Temperature [°C]" if tctl_col else None, y2_range=[40, tjmax + 5])
        st.plotly_chart(fig_pw, width="stretch")

    with col_d:
        st.subheader("4. Efficiency (MHz per W & Voltage)", divider="green",
                     help="Clock delivered per watt. If clocks fall while power stays flat, the hotter silicon is "
                          "leaking more power as heat.")
        e1, e2, e3 = st.columns(3)
        e1.metric("Burst MHz/W", fmt(burst_eff, '.1f'))
        e2.metric("Sustained MHz/W", fmt(ss_eff, '.1f'))
        e3.metric("MHz/W drift", fmt(d_eff, '+.1f', '%'),
                  help="MHz/W in the last quarter vs the first quarter of the steady-state window.")
        e4, e5, e6 = st.columns(3)
        e4.metric("Clock drift", fmt(d_clk, '+.1f', '%'), help="Last vs first quarter of the steady state.")
        e5.metric("Power drift", fmt(d_pw, '+.1f', '%'), help="Last vs first quarter of the steady state.")
        e6.metric("Core VID (sustained)", fmt(vid_ss, '.3f', ' V'),
                  delta=f"{(vid_ss - vid_burst) * 1000:+.0f} mV vs burst" if isnum(vid_burst) and isnum(vid_ss) else None,
                  delta_color="off")

        if heat_driven_loss:
            st.warning(f"⚠️ Clocks fell {abs(d_clk):.1f}% while power stayed within ±3% — heat is costing "
                       "efficiency (more leakage at the same power). Better cooling recovers clocks.")
        elif d_clk < -2:
            st.info(f"ℹ️ Clocks fell {abs(d_clk):.1f}% together with power ({d_pw:+.1f}%) — a power/thermal limit "
                    "tightened during the run.")
        else:
            st.success("✅ Efficiency is stable through the steady state.")

        eff = (clk / pw.replace(0, np.nan)).where(load)
        eff_smooth = eff.rolling(max(1, int(round(10 / max(dt, 0.1)))), min_periods=1).mean().where(load)
        fig_eff = go.Figure()
        fig_eff.add_trace(go.Scatter(x=t, y=eff_smooth, mode='lines', name='MHz per W (10 s avg)',
                                     line=dict(color='limegreen')))
        if vid_col:
            fig_eff.add_trace(go.Scatter(x=t, y=df[vid_col].where(load), mode='lines', name='Core VID (avg)',
                                         line=dict(color='violet', width=1.2), yaxis='y2'))
        shade_windows(fig_eff, burst_win, ss_win)
        layout(fig_eff, "Clock per Watt & Core Voltage (load only)", x_label, "MHz / W",
               y2_title="VID [V]" if vid_col else None)
        st.plotly_chart(fig_eff, width="stretch")

    # -----------------------------------------------------------------------
    # Row 3: Thermal timeline & VRM | Shared CPU+GPU
    # -----------------------------------------------------------------------
    st.markdown("---")
    col_e, col_f = st.columns(2)

    with col_e:
        st.subheader("5. Thermal Timeline & VRM", divider="violet",
                     help="When limits kick in, how close the CPU runs to TjMax, how fast it cools down, and how hot the "
                          "voltage regulators get.")
        th1, th2, th3, th4 = st.columns(4)
        th1.metric("Time to throttle", fmt(time_to_throttle, '.0f', ' s'))
        th2.metric("Time to STAPM", fmt(time_to_stapm, '.0f', ' s') if stapm_col else "N/A",
                   help="Seconds from load start until the skin-temperature limit reaches ≥98%. "
                        "N/A = never engaged (or not logged). Usually needs a 20–30 min run.")
        th3.metric("TjMax headroom", fmt(headroom, '.1f', ' °C'),
                   help="TjMax minus the 95th-percentile Tctl in the steady state. ≤ 1 °C means the CPU lives at its limit.")
        th4.metric("Cooldown τ", fmt(tau, '.0f', ' s'),
                   help="Seconds for Tctl to fall 63% of the way to its final idle value after the load ends. "
                        "Needs ≥ 30 s of idle logging after the test. Shorter = heatsink sheds heat faster.")

        if vrms:
            vcols = st.columns(len(vrms))
            first_load = load_idx[0]
            for (name, c), vc in zip(vrms.items(), vcols):
                peak = df.loc[load, c].max()
                start = df[c].iloc[:first_load + 1].dropna()
                rise = peak - start.iloc[-1] if len(start) else None
                vc.metric(f"{name} peak", fmt(peak, '.1f', ' °C'),
                          delta=f"+{rise:.1f} °C from start" if isnum(rise) else None, delta_color="off")
            vrm_peak = max(df.loc[load, c].max() for c in vrms.values())
            if vrm_peak >= 105:
                st.error(f"🚨 A VRM reached {vrm_peak:.0f} °C — power delivery is running hot.")
            elif vrm_peak >= 95:
                st.warning(f"⚠️ A VRM reached {vrm_peak:.0f} °C.")
            else:
                st.success(f"✅ VRMs peak at {vrm_peak:.0f} °C.")
            st.caption("SVI3 VRM temperatures are firmware estimates, not physical probes.")
        if tau is None:
            st.caption("Keep HWiNFO logging for ~5 min after the load ends to measure the cooldown τ.")

        fig_th = go.Figure()
        if tctl_col:
            fig_th.add_trace(go.Scatter(x=t, y=df[tctl_col], mode='lines', name='Tctl', line=dict(color='red')))
        if die_avg_col:
            fig_th.add_trace(go.Scatter(x=t, y=df[die_avg_col], mode='lines', name='Die (avg)',
                                        line=dict(color='orangered', width=1)))
        for (name, c), color in zip(vrms.items(), ['violet', 'magenta', 'mediumpurple']):
            fig_th.add_trace(go.Scatter(x=t, y=df[c], mode='lines', name=name, line=dict(color=color, width=1.2)))
        fig_th.add_hline(y=tjmax, line_dash="dash", line_color="red", annotation_text="TjMax")
        if t_throttle is not None:
            fig_th.add_vline(x=t_throttle, line_dash="dot", line_color="red", annotation_text="Throttle")
        if t_stapm is not None:
            fig_th.add_vline(x=t_stapm, line_dash="dot", line_color="orange", annotation_text="STAPM",
                             annotation_position="bottom right")
        fig_th.add_vline(x=load_end, line_dash="dot", line_color="gray", annotation_text="Load end",
                         annotation_position="bottom left")
        layout(fig_th, "CPU & VRM Temperatures", x_label, "Temperature [°C]")
        st.plotly_chart(fig_th, width="stretch")

    with col_f:
        st.subheader("6. Shared CPU + GPU Cooling", divider="gray",
                     help="Laptops share heat pipes between CPU and GPU. Heat from one reduces the other's headroom.")
        gpu_pw_col = 'GPU Power [W]' if 'GPU Power [W]' in cols else None
        if not gpu_pw_col:
            st.info("ℹ️ No 'GPU Power [W]' in this log.")
        else:
            gpu_pw = df[gpu_pw_col]
            gpu_hot_col = find_col(cols, r'^GPU Hot Spot Temperature')
            gpu_temp_col = find_col(cols, r'^GPU Temperature')
            gpu_flags = {k: c for k, c in (('Thermal', 'Performance Limit - Thermal [Yes/No]'),
                                           ('Power', 'Performance Limit - Power [Yes/No]')) if c in cols}
            total = pw + gpu_pw.fillna(0)
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("GPU power", fmt(gpu_pw[ss].median(), '.1f', ' W'))
            g2.metric("CPU + GPU", fmt(total[ss].median(), '.1f', ' W'),
                      help="Median total power (heat) the shared cooler handles in the steady state.")
            g3.metric("GPU hot spot", fmt(df.loc[load, gpu_hot_col].max(), '.1f', ' °C') if gpu_hot_col else "N/A")
            if gpu_flags:
                flag_pct = {k: df.loc[load, c].astype(float).mean() * 100 for k, c in gpu_flags.items()}
                g4.metric("GPU thermal limit", fmt(flag_pct.get('Thermal'), '.0f', '%'),
                          delta=f"power limit {flag_pct['Power']:.0f}%" if 'Power' in flag_pct else None,
                          delta_color="off",
                          help="% of loaded time the GPU reported a thermal (value) / power (below) performance limit.")

            if gpu_pw[load].median() < 15:
                st.info("ℹ️ The GPU was mostly idle during this load. Run a combined CPU + GPU test (e.g. OCCT Power, "
                        "or Prime95 + FurMark) to see how the shared cooler copes with both.")

            fig_gpu = go.Figure()
            fig_gpu.add_trace(go.Scatter(x=t, y=pw, mode='lines', name='CPU power', stackgroup='p',
                                         line=dict(color='orange')))
            fig_gpu.add_trace(go.Scatter(x=t, y=gpu_pw.fillna(0), mode='lines', name='GPU power', stackgroup='p',
                                         line=dict(color='limegreen')))
            if gpu_temp_col:
                fig_gpu.add_trace(go.Scatter(x=t, y=df[gpu_temp_col], mode='lines', name='GPU temp',
                                             line=dict(color='cyan', width=1.2), yaxis='y2'))
            if tctl_col:
                fig_gpu.add_trace(go.Scatter(x=t, y=df[tctl_col], mode='lines', name='CPU Tctl',
                                             line=dict(color='red', width=1.2), yaxis='y2'))
            layout(fig_gpu, "CPU + GPU Power (stacked) & Temperatures", x_label, "Power [W]",
                   y2_title="Temperature [°C]" if (gpu_temp_col or tctl_col) else None)
            st.plotly_chart(fig_gpu, width="stretch")

    # -----------------------------------------------------------------------
    # Row 4: Die mockup | Sensor telemetry
    # -----------------------------------------------------------------------
    st.markdown("---")
    col_heat, col_global = st.columns(2)

    core_temp_cols = {}
    c_pattern = re.compile(r'(?:CPU )?Core\s*#?(\d+)', re.IGNORECASE)
    for c in cols:
        if '°C' in c and 'avg' not in c.lower() and 'die' not in c.lower():
            m = c_pattern.search(c)
            if m and int(m.group(1)) not in core_temp_cols:
                core_temp_cols[int(m.group(1))] = c

    with col_heat:
        if len(core_temp_cols) >= 2:
            render_die_mockup(df, ss, core_temp_cols)
        else:
            st.info("ℹ️ No per-core temperature sensors found.")

    with col_global:
        st.subheader("8. Sensor Telemetry", divider="blue",
                     help="Click any component on the die map to plot its temperature here.")
        display_sensors = [s for s in st.session_state.selected_thermal_sensors if s in df.columns]
        if display_sensors:
            if st.button("Reset Selection", type="secondary"):
                st.session_state.selected_thermal_sensors = []
                st.session_state.selection_reset_counter += 1
                st.rerun()
            fig_global = go.Figure()
            for s in display_sensors:
                name = s.replace(' [°C]', '').replace(' (SVI3 TFN)', '').replace('CPU ', '')
                fig_global.add_trace(go.Scatter(x=t, y=df[s], mode='lines', name=name, line=dict(width=1.8)))
            shade_windows(fig_global, burst_win, ss_win)
            layout(fig_global, "", x_label, "Temperature [°C]", height=450)
            st.plotly_chart(fig_global, width="stretch")
        else:
            st.info("📍 **Choose a component on the die map to view its temperature plot**")


# ---------------------------------------------------------------------------
# Die mockup (clickable schematic)
# ---------------------------------------------------------------------------
def render_die_mockup(df, ss, core_temp_cols):
    st.subheader("7. CPU Die Thermal Map", divider="orange",
                 help="Schematic of the AMD package: CCDs with cores and L3, the IO die and VRMs, coloured by "
                      "temperature over the steady-state window. Click a component to plot it.")
    agg_mode = st.radio("Metric", ["Average", "Maximum"], horizontal=True, key="core_heatmap_agg")
    cols = df.columns

    def _agg_col(col_name):
        if not col_name or col_name not in cols:
            return None
        s = df.loc[ss, col_name].dropna()
        if s.empty:
            return None
        return round(s.mean() if agg_mode == "Average" else s.max(), 1)

    iod_col = (next((c for c in cols if 'IOD' in c and 'Average' in c and '°C' in c), None)
               or next((c for c in cols if 'IOD Hotspot' in c), None)
               or next((c for c in cols if 'IOD' in c and '°C' in c), None))
    iod_val = _agg_col(iod_col)

    sorted_cores = sorted(core_temp_cols.keys())
    core_vals = [_agg_col(core_temp_cols[n]) for n in sorted_cores]

    ccd_die_temps, ccd_die_cols = {}, {}
    for c in cols:
        m = re.search(r'CCD\s*(\d+).*Tdie', c, re.IGNORECASE)
        if m and '°C' in c:
            i = int(m.group(1)) - 1
            ccd_die_temps[i], ccd_die_cols[i] = _agg_col(c), c

    ccd_l3_temps, ccd_l3_cols = {}, {}
    for c in cols:
        m = re.search(r'CCD\s*(\d+).*L3|L3.*CCD\s*(\d+)', c, re.IGNORECASE)
        if m and '°C' in c:
            i = int(m.group(1) or m.group(2)) - 1
            ccd_l3_temps[i], ccd_l3_cols[i] = _agg_col(c), c

    vrm_vals = {k: _agg_col(c) for k, c in VRM_COLS.items()}
    die_avg_val = _agg_col('CPU Die (average) [°C]')

    valid_temps = [v for v in core_vals if v is not None]
    for v in [iod_val, die_avg_val, *ccd_die_temps.values(), *ccd_l3_temps.values(), *vrm_vals.values()]:
        if v is not None:
            valid_temps.append(v)
    if not valid_temps:
        st.info("ℹ️ No temperature data in the steady-state window.")
        return

    cores_nn = [v for v in core_vals if v is not None]
    spread = (max(cores_nn) - min(cores_nn)) if len(cores_nn) >= 2 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Hottest point", f"{max(valid_temps):.1f}°C")
    m2.metric("Coolest point", f"{min(valid_temps):.1f}°C")
    m3.metric("Core temperature spread", f"{spread:.1f}°C",
              help="Hottest minus coolest core over the steady-state window (all-core load).")

    if spread > 15:
        st.warning(f"⚠️ Cores differ by {spread:.1f}°C under load. Some spread is normal (core position, uneven load); "
                   "if it persists across logs, check thermal paste coverage / cooler mount pressure.")
    elif spread > 8:
        st.info(f"ℹ️ Moderate core spread ({spread:.1f}°C) — typical for core position on the die.")
    else:
        st.success("✅ Core temperatures are well balanced.")

    vmin_t, vmax_t = min(valid_temps) - 5, max(valid_temps) + 5

    def temp_to_color(val):
        if val is None:
            return 'rgba(55,58,68,1)'
        ratio = max(0.0, min(1.0, (val - vmin_t) / (vmax_t - vmin_t)))
        if ratio < 0.5:
            r_c, g_c = int(ratio * 2 * 220), 200
        else:
            r_c, g_c = 220, int((1 - (ratio - 0.5) * 2) * 180)
        return f'rgba({r_c},{g_c},0,0.88)'

    def label_font(size, color='#111111'):
        return dict(size=size, color=color, shadow='0px 0px 3px white, 0px 0px 3px white')

    def add_click_grid(targets, x0, y0, x1, y1, col_name):
        if not col_name:
            return
        for x in np.linspace(x0, x1, 8):
            for y in np.linspace(y0, y1, 8):
                targets.append({"x": x, "y": y, "col": col_name})

    shapes, annots, click_targets = [], [], []

    PKG_X0, PKG_Y0, PKG_X1, PKG_Y1 = 20, 130, 980, 820
    shapes.append(dict(type="rect", x0=PKG_X0, y0=PKG_Y0, x1=PKG_X1, y1=PKG_Y1,
                       line=dict(color="rgba(200,200,200,0.5)", width=3), fillcolor="rgba(32,34,40,1)"))
    annots.append(dict(x=PKG_X0 + 12, y=PKG_Y0 + 8, text="CPU Package", showarrow=False,
                       font=dict(size=9, color="rgba(160,160,160,0.7)"), xanchor="left", yanchor="bottom"))

    CCD_HDR_H = 30
    if len(sorted_cores) <= 8:
        ccd_configs = [{"label": "CCD 1", "ccd_idx": 0, "cores": list(zip(sorted_cores[:8], core_vals[:8])),
                        "x0": 50, "y0": 345, "x1": 490, "y1": 800}]
    else:
        ccd_configs = [
            {"label": "CCD 1", "ccd_idx": 0, "cores": list(zip(sorted_cores[:8], core_vals[:8])),
             "x0": 50, "y0": 405, "x1": 490, "y1": 800},
            {"label": "CCD 2", "ccd_idx": 1, "cores": list(zip(sorted_cores[8:16], core_vals[8:16])),
             "x0": 510, "y0": 405, "x1": 950, "y1": 800},
        ]

    for ccd in ccd_configs:
        cx0, cy0, cx1, cy1 = ccd["x0"], ccd["y0"], ccd["x1"], ccd["y1"]
        ccd_w, cidx = cx1 - cx0, ccd["ccd_idx"]
        ccd_die_v, l3_v = ccd_die_temps.get(cidx), ccd_l3_temps.get(cidx)

        shapes.append(dict(type="rect", x0=cx0, y0=cy0, x1=cx1, y1=cy1,
                           line=dict(color="rgba(220,220,220,0.7)", width=2), fillcolor="rgba(42,46,56,1)"))

        hdr_y0, hdr_y1 = cy1 - CCD_HDR_H, cy1
        shapes.append(dict(type="rect", x0=cx0 + 2, y0=hdr_y0, x1=cx1 - 2, y1=hdr_y1,
                           line=dict(color="rgba(0,0,0,0)", width=0),
                           fillcolor=temp_to_color(ccd_die_v) if ccd_die_v is not None else "rgba(50,55,68,1)"))
        ccd_die_str = f" — {ccd_die_v:.1f}°C" if ccd_die_v is not None else ""
        annots.append(dict(x=(cx0 + cx1) / 2, y=(hdr_y0 + hdr_y1) / 2, text=f"<b>{ccd['label']}{ccd_die_str}</b>",
                           showarrow=False, font=label_font(10), xanchor="center", yanchor="middle"))
        add_click_grid(click_targets, cx0, hdr_y0, cx1, hdr_y1, ccd_die_cols.get(cidx))

        content_y0, content_y1 = cy0, hdr_y0
        cache_y0 = content_y0 + 5
        cache_y1 = cache_y0 + (content_y1 - content_y0) * 0.27
        shapes.append(dict(type="rect", x0=cx0 + 7, y0=cache_y0, x1=cx1 - 7, y1=cache_y1,
                           line=dict(color="rgba(150,150,150,0.4)", width=1),
                           fillcolor=temp_to_color(l3_v) if l3_v is not None else "rgba(58,62,74,1)"))
        l3_str = f"L3 Cache — {l3_v:.1f}°C" if l3_v is not None else "L3 Cache"
        annots.append(dict(x=(cx0 + cx1) / 2, y=(cache_y0 + cache_y1) / 2, text=f"<b>{l3_str}</b>",
                           showarrow=False, font=label_font(10), xanchor="center", yanchor="middle"))
        add_click_grid(click_targets, cx0 + 7, cache_y0, cx1 - 7, cache_y1, ccd_l3_cols.get(cidx))

        cores_y0, cores_y1 = cache_y1 + 5, content_y1 - 5
        core_w = (ccd_w - 14) / 4
        core_h = (cores_y1 - cores_y0 - 10) / 2
        pad = 3
        for i, (core_num, temp) in enumerate(ccd["cores"]):
            bx0 = cx0 + 7 + (i % 4) * core_w + pad
            bx1 = bx0 + core_w - pad * 2
            by0 = cores_y0 + 4 + (i // 4) * core_h + pad
            by1 = by0 + core_h - pad * 2
            shapes.append(dict(type="rect", x0=bx0, y0=by0, x1=bx1, y1=by1,
                               line=dict(color="rgba(0,0,0,0.7)", width=1), fillcolor=temp_to_color(temp)))
            temp_str = f"{temp:.1f}°C" if temp is not None else "N/A"
            annots.append(dict(x=(bx0 + bx1) / 2, y=(by0 + by1) / 2,
                               text=f"<b>Core {core_num}</b><br><span style='font-size:8px'>{temp_str}</span>",
                               showarrow=False, font=label_font(9), xanchor="center", yanchor="middle"))
            add_click_grid(click_targets, bx0, by0, bx1, by1, core_temp_cols[core_num])

    IOD_X0, IOD_Y0, IOD_X1, IOD_Y1 = 285, 160, 715, 330
    shapes.append(dict(type="rect", x0=IOD_X0, y0=IOD_Y0, x1=IOD_X1, y1=IOD_Y1,
                       line=dict(color="rgba(220,220,220,0.75)", width=2), fillcolor=temp_to_color(iod_val)))
    annots.append(dict(x=(IOD_X0 + IOD_X1) / 2, y=(IOD_Y0 + IOD_Y1) / 2,
                       text=f"<b>IO Die — {iod_val:.1f}°C</b>" if iod_val is not None else "<b>IO Die — N/A</b>",
                       showarrow=False, font=label_font(12), xanchor="center", yanchor="middle"))
    add_click_grid(click_targets, IOD_X0, IOD_Y0, IOD_X1, IOD_Y1, iod_col)

    VRM_Y0, VRM_Y1 = 20, 115
    for (name, col_name), (x0, x1) in zip(VRM_COLS.items(), [(50, 300), (375, 625), (700, 950)]):
        val = vrm_vals[name]
        shapes.append(dict(type="rect", x0=x0, y0=VRM_Y0, x1=x1, y1=VRM_Y1,
                           line=dict(color="rgba(200,200,200,0.55)", width=2), fillcolor=temp_to_color(val)))
        vstr = f"{val:.1f}°C" if val is not None else "N/A"
        annots.append(dict(x=(x0 + x1) / 2, y=(VRM_Y0 + VRM_Y1) / 2, text=f"<b>CPU {name}</b><br>{vstr}",
                           showarrow=False, font=label_font(9), xanchor="center", yanchor="middle"))
        add_click_grid(click_targets, x0, VRM_Y0, x1, VRM_Y1, col_name if col_name in cols else None)

    fig_die = go.Figure()
    fig_die.add_trace(go.Scatter(
        x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
        marker=dict(colorscale='RdYlGn_r', cmin=vmin_t, cmax=vmax_t, color=[vmin_t], showscale=True,
                    colorbar=dict(title=dict(text="°C", side="right"), thickness=14, len=0.85,
                                  tickfont=dict(size=10)))))
    fig_die.add_trace(go.Scatter(
        x=[c["x"] for c in click_targets], y=[c["y"] for c in click_targets], mode='markers',
        marker=dict(size=80, color='rgba(0,0,0,0)'), customdata=[c["col"] for c in click_targets],
        hovertemplate="Click to view telemetry<extra></extra>", name="interactive_targets", showlegend=False))
    fig_die.update_layout(
        title=dict(text=f"CPU Die Thermal Map ({agg_mode} @ steady state)", font=dict(size=13)),
        shapes=shapes, annotations=annots,
        xaxis=dict(range=[0, 1000], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[0, 850], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
        height=520, margin=dict(l=10, r=70, t=45, b=10),
        paper_bgcolor='rgba(20,20,22,1)', plot_bgcolor='rgba(20,20,22,1)', dragmode=False)

    event = st.plotly_chart(fig_die, on_select="rerun", selection_mode="points", width="stretch",
                            key=f"die_mockup_{st.session_state.selection_reset_counter}")
    if event and "selection" in event:
        points = event["selection"].get("points", [])
        if points:
            new = {p["customdata"] for p in points if p.get("customdata")}
            updated = sorted(set(st.session_state.selected_thermal_sensors) | new)
            if st.session_state.selected_thermal_sensors != updated:
                st.session_state.selected_thermal_sensors = updated
                st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if uploaded_file is not None:
    st.session_state.setdefault('selected_thermal_sensors', [])
    st.session_state.setdefault('selection_reset_counter', 0)
    try:
        df = pd.read_csv(uploaded_file, encoding='windows-1252', skipfooter=2, engine="python",
                         true_values=['Yes'], false_values=['No'])
        df = df.loc[:, ~df.columns.str.startswith('Unnamed')]
        has_time = False
        try:
            df.index = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), dayfirst=True)
            df.index.name = 'Datetime'
            df = df.drop(columns=['Date', 'Time'], errors='ignore')
            has_time = True
        except Exception:
            df = df.drop(columns=['Date', 'Time'], errors='ignore')
        run(df, has_time)
    except Exception as e:
        st.error(f"Error processing file: {e}")
