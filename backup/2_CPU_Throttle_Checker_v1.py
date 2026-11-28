import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from scipy.signal import find_peaks
import re
import math

st.set_page_config(page_title="CPU Throttle Checker", layout="wide")

st.title("CPU Throttle Checker")
st.write("Upload a HWiNFO CSV file to analyze CPU clocks and wattage for potential throttling.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"], help="Limit 200MB per file • CSV")

if uploaded_file is not None:
    if 'selected_thermal_sensors' not in st.session_state:
        st.session_state.selected_thermal_sensors = []
    if 'selection_reset_counter' not in st.session_state:
        st.session_state.selection_reset_counter = 0

    try:
        df = pd.read_csv(uploaded_file, encoding='windows-1252', skipfooter=2, engine="python", true_values=['Yes'], false_values=['No'])
        
        try:
            df.index = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), dayfirst=True)
            df.index.name = 'Datetime'
            df.drop(columns=['Date', 'Time'], inplace=True, errors='ignore')
        except Exception:
            pass
        
        # Look for our target columns
        clock_col = 'Core Effective Clocks (avg) [MHz]'
        power_col = 'CPU Package Power [W]'
        slow_col = 'CPU PPT SLOW Limit [%]'
        
        missing_cols = []
        if clock_col not in df.columns:
            missing_cols.append(clock_col)
        if power_col not in df.columns:
            missing_cols.append(power_col)
        if slow_col not in df.columns:
            missing_cols.append(slow_col)
            
        if missing_cols:
            st.error(f"Missing required columns in CSV: {', '.join(missing_cols)}")
        else:
            st.success("Successfully loaded data!")
            
            # Infer Max Boost Clock — prefer Frequency Limit Global, fall back to recorded core clocks
            freq_limit_col = 'Frequency Limit - Global [MHz]'
            inferred_max_clock = 5100  # Safe fallback

            if freq_limit_col in df.columns:
                freq_limit_numeric = pd.to_numeric(df[freq_limit_col], errors='coerce')
                freq_limit_max = freq_limit_numeric.max()
                if pd.notna(freq_limit_max):
                    inferred_max_clock = int(np.ceil(freq_limit_max))
            else:
                freq_limit_col = None  # Mark as unavailable
                core_clock_cols = [c for c in df.columns if 'Core' in c and 'Clock' in c and 'Effective' not in c]
                if core_clock_cols:
                    numeric_clocks = df[core_clock_cols].apply(pd.to_numeric, errors='coerce')
                    max_recorded_clock = numeric_clocks.max().max()
                    if pd.notna(max_recorded_clock):
                        inferred_max_clock = int(np.ceil(max_recorded_clock))

            st.markdown("---")
            max_boost_clock = st.number_input("Inferred CPU Max Boost Clock (MHz)", min_value=1000, value=inferred_max_clock, step=50, help="Inferred from 'Frequency Limit - Global' peak (or highest recorded Core Clock if unavailable). Adjust if incorrect.")
            
            # Convert to numeric, handle missing values
            df[clock_col] = pd.to_numeric(df[clock_col], errors='coerce')
            df[power_col] = pd.to_numeric(df[power_col], errors='coerce')
            df[slow_col]  = pd.to_numeric(df[slow_col],  errors='coerce')
            if freq_limit_col:
                df[freq_limit_col] = pd.to_numeric(df[freq_limit_col], errors='coerce')
            
            # Drop NaNs to perform regression
            df_clean = df.dropna(subset=[clock_col, power_col, slow_col]).copy()
            
            if df_clean.index.name == 'Datetime' or isinstance(df_clean.index, pd.DatetimeIndex):
                x_axis_data = (df_clean.index - df_clean.index[0]).total_seconds().values
                x_axis_label = "Time (Seconds)"
                slope_unit = "s"
            else:
                x_axis_data = np.arange(len(df_clean))
                x_axis_label = "Time (Ticks)"
                slope_unit = "tick"
                
            df_clean = df_clean.reset_index(drop=True)
            df_clean['Time_Axis'] = x_axis_data
            
            if len(df_clean) < 10:
                st.warning("Not enough valid numeric data points (less than 10) to perform trend analysis.")
            else:
                st.markdown("---")
                st.subheader("Trend Analysis Results")
                
                # Prepare X for linear regression (using Time_Axis as time substitute)
                X = df_clean['Time_Axis'].values.reshape(-1, 1)
                
                # Clock Regression
                y_clock = df_clean[clock_col].values
                reg_clock = LinearRegression().fit(X, y_clock)
                slope_clock = reg_clock.coef_[0]
                trend_clock = reg_clock.predict(X)
                
                # Power Regression
                y_power = df_clean[power_col].values
                reg_power = LinearRegression().fit(X, y_power)
                slope_power = reg_power.coef_[0]
                trend_power = reg_power.predict(X)
                
                is_clock_dropping = slope_clock < -0.5  # Arbitrary threshold
                is_power_dropping = slope_power < -0.05
                
                # Pre-calculate plateau for metrics
                max_utility = df_clean[slow_col].max()
                plateau_threshold = max_utility * 0.90
                plateau_start_idx = (df_clean[slow_col] >= plateau_threshold).idxmax()
                plateau_start_time = df_clean.loc[plateau_start_idx, 'Time_Axis']
                
                # --- Create Grid Layout ---
                st.markdown("---")
                col_clock, col_power = st.columns(2)
                             # --- CPU Clock Section ---
                with col_clock:
                    st.subheader("1. Core Effective Clocks", divider="blue", help="Tracks sustained CPU clock speeds during the benchmark. Compares the peak boost frequency (inferred from Frequency Limit - Global) against the plateau average to calculate Performance Efficiency. Also overlays the Thermal Limit % on a second axis to reveal whether frequency drops are heat-driven.")

                    avg_clock_plateau = df_clean.loc[plateau_start_idx:, clock_col].mean()
                    perf_efficiency   = (avg_clock_plateau / max_boost_clock) * 100

                    # Freq limit drop: initial value vs plateau average
                    freq_limit_drop_pct = None
                    freq_initial = freq_plateau_avg = None
                    if freq_limit_col and freq_limit_col in df_clean.columns:
                        freq_initial        = df_clean[freq_limit_col].dropna().iloc[0]
                        freq_plateau_avg    = df_clean.loc[plateau_start_idx:, freq_limit_col].mean()
                        freq_limit_drop_pct = (freq_initial - freq_plateau_avg) / freq_initial * 100

                    # Thermal pegging stats (computed here so alerts can be contextual)
                    thermal_col = 'Thermal Limit [%]'
                    pct_time_pegged = None
                    freq_drop_during_thermal = None
                    freq_pegged = freq_unpegged = None
                    power_pegged = power_unpegged = None
                    if thermal_col in df_clean.columns:
                        df_clean[thermal_col] = pd.to_numeric(df_clean[thermal_col], errors='coerce')
                        thermal_series  = df_clean[thermal_col].dropna()
                        pegged_mask     = thermal_series >= 99.0
                        pct_time_pegged = pegged_mask.sum() / len(thermal_series) * 100

                        if freq_limit_col and freq_limit_col in df_clean.columns:
                            freq_series   = df_clean[freq_limit_col]
                            freq_pegged   = freq_series[pegged_mask[pegged_mask].index].mean()
                            freq_unpegged = freq_series[pegged_mask[~pegged_mask].index].mean() if (~pegged_mask).any() else None
                            if freq_unpegged and freq_unpegged > 0:
                                freq_drop_during_thermal = (freq_unpegged - freq_pegged) / freq_unpegged * 100

                        power_pegged   = df_clean.loc[pegged_mask[pegged_mask].index, power_col].mean() if pegged_mask.any() else None
                        power_unpegged = df_clean.loc[pegged_mask[~pegged_mask].index, power_col].mean() if (~pegged_mask).any() else None

                    # --- Metrics: 3 cols or 4 if thermal available ---
                    if pct_time_pegged is not None:
                        mc1, mc2, mc3, mc4 = st.columns(4)
                    else:
                        mc1, mc2, mc3 = st.columns(3)
                        mc4 = None

                    with mc1:
                        st.metric(label="Clock Speed Trend (Slope)", value=f"{slope_clock:.4f} MHz/{slope_unit}",
                                  delta="Dropping" if is_clock_dropping else "Stable",
                                  delta_color="inverse" if is_clock_dropping else "normal")
                    with mc2:
                        st.metric(label="Performance Efficiency Index", value=f"{perf_efficiency:.1f}%",
                                  help="Average effective clock speed during plateau as a % of Rated Max Clock")
                    with mc3:
                        if freq_limit_drop_pct is not None:
                            st.metric(label="Freq Limit Drop",
                                      value=f"{freq_limit_drop_pct:.1f}%",
                                      help=f"Drop from initial limit ({freq_initial:.0f} MHz) to plateau avg ({freq_plateau_avg:.0f} MHz)")
                        else:
                            st.metric(label="Freq Limit Drop", value="N/A",
                                      help="'Frequency Limit - Global [MHz]' not found in CSV")
                    if mc4 is not None:
                        with mc4:
                            st.metric(label="Time at Thermal Limit",
                                      value=f"{pct_time_pegged:.1f}%",
                                      help="% of samples where Thermal Limit ≥ 99% (at TJ Max)")

                    # --- Alerts: freq drop is only concerning when thermal is persistently pegged ---
                    thermally_constrained = pct_time_pegged is not None and pct_time_pegged > 50
                    if freq_limit_drop_pct is not None and freq_limit_drop_pct > 15 and thermally_constrained:
                        st.error(f"🚨 **ALERT**: Frequency limit dropped {freq_limit_drop_pct:.1f}% while thermally pegged {pct_time_pegged:.1f}% of the time — sustained thermal throttling.")
                    elif freq_limit_drop_pct is not None and freq_limit_drop_pct > 10 and thermally_constrained:
                        st.warning(f"⚠️ **WARNING**: Frequency limit dropped {freq_limit_drop_pct:.1f}% with thermal limit active {pct_time_pegged:.1f}% of the time.")
                    elif perf_efficiency < 75:
                        st.error(f"🚨 **ALERT**: Performance Efficiency is {perf_efficiency:.1f}%, which is less than 75% of max boost.")
                    elif perf_efficiency < 90:
                        st.warning(f"⚠️ **WARNING**: Performance Efficiency is {perf_efficiency:.1f}%, which is less than 90% of max boost.")
                    elif is_clock_dropping:
                        st.warning("⚠️ **WARNING**: CPU Clocks are dropping over time, indicating possible throttling or changing workloads.")
                    else:
                        st.success("✅ **OK**: CPU Clocks appear stable.")

                    # Clock plot — left axis: MHz (clocks + freq limit), right axis: Thermal Limit %
                    fig_clock = go.Figure()
                    fig_clock.add_hline(y=max_boost_clock, line_dash="solid", line_color="green",
                                        annotation_text="Rated Max Clock")
                    fig_clock.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=y_clock,
                        mode='lines', name='Core Clocks (avg)', opacity=0.4,
                        line=dict(color='blue'), yaxis='y1'))
                    fig_clock.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=trend_clock,
                        mode='lines', name='Clock Trendline',
                        line=dict(color='blue', dash='dash'), yaxis='y1'))

                    if freq_limit_col and freq_limit_col in df_clean.columns:
                        fig_clock.add_trace(go.Scatter(
                            x=df_clean['Time_Axis'], y=df_clean[freq_limit_col],
                            mode='lines', name='Freq Limit - Global',
                            line=dict(color='orange', width=1.5), yaxis='y1'))

                    if thermal_col in df_clean.columns:
                        fig_clock.add_trace(go.Scatter(
                            x=df_clean['Time_Axis'], y=df_clean[thermal_col],
                            mode='lines', name='Thermal Limit [%]',
                            line=dict(color='red', width=1.2, dash='dot'), yaxis='y2'))
                        fig_clock.add_hline(y=100, line_dash="dash", line_color="red",
                                            annotation_text="TJ Max", yref='y2')

                    fig_clock.add_vline(x=plateau_start_time, line_dash="solid",
                                        line_color="white", annotation_text="Plateau Start")
                    fig_clock.update_layout(
                        title="Core Effective Clocks & Thermal Limit Over Time",
                        xaxis_title=x_axis_label,
                        yaxis=dict(title="Clock Speed [MHz]", side='left'),
                        yaxis2=dict(
                            title="Thermal Limit [%]",
                            overlaying='y', side='right',
                            range=[80, 105]
                        ),
                        hovermode="x unified",
                        margin=dict(l=0, r=60, t=40, b=60),
                        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_clock, use_container_width=True)

                # --- CPU Power Section ---
                with col_power:
                    st.subheader("2. CPU Package Power", divider="red", help="Analyzes total CPU power draw during the benchmark plateau using envelope tracking. Detects individual cycle peaks and troughs to measure intra-cycle power drops (the CPU boosting then backing off within each benchmark cycle). A large average intra-cycle drop indicates the CPU cannot sustain its power target.")

                    # --- Envelope Tracking (plateau data only) ---
                    y_power_plateau = df_clean.loc[plateau_start_idx:, power_col].values
                    t_power_plateau = df_clean.loc[plateau_start_idx:, 'Time_Axis'].values

                    min_distance = max(5, len(y_power_plateau) // 20)
                    peak_idxs,   _ = find_peaks( y_power_plateau, prominence=0.5, distance=min_distance)
                    trough_idxs, _ = find_peaks(-y_power_plateau, prominence=0.5, distance=min_distance)

                    peak_times   = t_power_plateau[peak_idxs]
                    peak_vals    = y_power_plateau[peak_idxs]
                    trough_times = t_power_plateau[trough_idxs]
                    trough_vals  = y_power_plateau[trough_idxs]

                    # Peak envelope regression
                    peak_slope = None
                    peak_trend_x = []
                    peak_trend_y = []
                    if len(peak_idxs) >= 3:
                        reg_peaks  = LinearRegression().fit(peak_times.reshape(-1, 1), peak_vals)
                        peak_slope = reg_peaks.coef_[0]
                        peak_trend_x = [t_power_plateau[0], t_power_plateau[-1]]
                        peak_trend_y = reg_peaks.predict(np.array(peak_trend_x).reshape(-1, 1)).tolist()

                    # Intra-cycle drop: peak → nearest subsequent trough
                    cycle_drop_pcts  = []
                    cycle_drop_rates = []
                    for pi in peak_idxs:
                        subsequent = trough_idxs[trough_idxs > pi]
                        if len(subsequent) == 0:
                            continue
                        ti       = subsequent[0]
                        drop     = y_power_plateau[pi] - y_power_plateau[ti]
                        duration = t_power_plateau[ti] - t_power_plateau[pi]
                        if duration > 0 and drop > 0 and y_power_plateau[pi] > 0:
                            cycle_drop_pcts.append(drop / y_power_plateau[pi] * 100)
                            cycle_drop_rates.append(drop / duration)

                    mean_cycle_drop_pct  = np.mean(cycle_drop_pcts)  if cycle_drop_pcts  else None
                    mean_cycle_drop_rate = np.mean(cycle_drop_rates) if cycle_drop_rates else None

                    # --- Metrics ---
                    mp1, mp2, mp3 = st.columns(3)
                    with mp1:
                        st.metric(
                            label="Global Power Trend",
                            value=f"{slope_power:.4f} W/{slope_unit}",
                            delta="Dropping" if is_power_dropping else "Stable",
                            delta_color="inverse" if is_power_dropping else "normal")
                    with mp2:
                        if peak_slope is not None:
                            peaks_decaying = peak_slope < -0.01
                            st.metric(
                                label="Peak Envelope Slope",
                                value=f"{peak_slope:.4f} W/{slope_unit}",
                                delta="Peaks Decaying" if peaks_decaying else "Peaks Stable",
                                delta_color="inverse" if peaks_decaying else "normal",
                                help="Linear regression through cycle peaks only — shows if peak power degrades over cycles.")
                        else:
                            st.metric(label="Peak Envelope Slope", value="N/A (< 3 peaks)")
                    with mp3:
                        if mean_cycle_drop_pct is not None:
                            st.metric(
                                label="Mean Intra-Cycle Drop",
                                value=f"{mean_cycle_drop_pct:.1f}%",
                                help=f"Avg drop from cycle peak to next trough, as % of peak power. Drop rate: {mean_cycle_drop_rate:.4f} W/s")
                        else:
                            st.metric(label="Mean Intra-Cycle Drop", value="N/A")

                    peaks_decaying     = peak_slope is not None and peak_slope < -0.01
                    cycle_drop_alert   = mean_cycle_drop_pct is not None and mean_cycle_drop_pct > 15
                    cycle_drop_warning = mean_cycle_drop_pct is not None and mean_cycle_drop_pct > 5

                    if cycle_drop_alert:
                        st.error(f"🚨 **ALERT**: Mean intra-cycle power drop is {mean_cycle_drop_pct:.1f}%, greater than 15%. Significant within-cycle power limiting detected.")
                    elif cycle_drop_warning:
                        st.warning(f"⚠️ **WARNING**: Mean intra-cycle power drop is {mean_cycle_drop_pct:.1f}%, greater than 5%. Power may be cycling under thermal pressure.")
                    elif is_power_dropping or peaks_decaying:
                        st.warning("⚠️ **WARNING**: CPU Power is declining over cycles. If correlated with dropping clocks, this suggests power or thermal limits being hit.")
                    else:
                        st.success("✅ **OK**: CPU Power usage appears stable.")

                    # --- Plot ---
                    fig_power = go.Figure()
                    fig_power.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=y_power,
                        mode='lines', name='CPU Power', opacity=0.4, line=dict(color='red')))
                    fig_power.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=trend_power,
                        mode='lines', name='Global Trendline', line=dict(color='red', dash='dash')))

                    if len(peak_idxs) > 0:
                        fig_power.add_trace(go.Scatter(
                            x=peak_times, y=peak_vals,
                            mode='markers', name='Cycle Peaks',
                            marker=dict(color='orange', size=8, symbol='triangle-up')))
                    if len(trough_idxs) > 0:
                        fig_power.add_trace(go.Scatter(
                            x=trough_times, y=trough_vals,
                            mode='markers', name='Cycle Troughs',
                            marker=dict(color='cyan', size=7, symbol='triangle-down')))
                    if peak_trend_x:
                        fig_power.add_trace(go.Scatter(
                            x=peak_trend_x, y=peak_trend_y,
                            mode='lines', name='Peak Envelope Trend',
                            line=dict(color='orange', dash='dot', width=2)))

                    fig_power.add_vline(
                        x=plateau_start_time, line_dash="solid", line_color="white",
                        annotation_text="Plateau Start")
                    fig_power.update_layout(
                        title="CPU Package Power Over Time",
                        xaxis_title=x_axis_label,
                        yaxis_title="Power [W]",
                        hovermode="x unified",
                        margin=dict(l=0, r=0, t=40, b=60),
                        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_power, use_container_width=True)
                
                # --- VRM variable setup (needed by both column guard and section 4) ---
                vrm_col     = 'CPU VDDCR_VDD VRM (SVI3 TFN) [°C]'
                die_avg_col = 'CPU Die (average) [°C]'
                ccd_cols    = [c for c in df_clean.columns if 'CCD' in c and 'Tdie' in c and '°C' in c]
                vrm_available = vrm_col in df_clean.columns and die_avg_col in df_clean.columns

                # --- Sections 3 & 4 side by side ---
                st.markdown("---")
                col_slow, col_vrm = st.columns(2)

                with col_slow:
                    st.subheader("3. CPU PPT SLOW Limit Analysis", divider="orange", help="PPT SLOW (Package Power Tracking — Slow) is AMD's sustained power limit for the CPU. This section measures how much of that budget is actually used. A plateau average well below 100% means the system is being throttled below its allowed power envelope — typically by thermals or firmware policy.")

                    df_clean['SLOW Limit [W]'] = 100 * df_clean[power_col] / df_clean[slow_col].replace(0, np.nan)

                    avg_utility_plateau = df_clean.loc[plateau_start_idx:, slow_col].mean()
                    max_w_limit = df_clean['SLOW Limit [W]'].max()
                    avg_w_limit_plateau = df_clean.loc[plateau_start_idx:, 'SLOW Limit [W]'].mean()

                    throttle_depth = 0
                    if pd.notna(max_w_limit) and pd.notna(avg_w_limit_plateau) and max_w_limit > 0:
                        throttle_depth = ((max_w_limit - avg_w_limit_plateau) / max_w_limit) * 100

                    m1, m2 = st.columns(2)
                    with m1:
                        st.metric(label="Throttle Depth (Limit Drop)", value=f"{throttle_depth:.1f}%", help="The percentage of power limit budget lost between the initial burst limit and the sustained plateau.")
                    with m2:
                        st.metric(label="Plateau PPT SLOW Limit", value=f"{avg_utility_plateau:.1f}%", help="Average PPT SLOW utilisation during the sustained plateau phase. 100% means the CPU is fully using its allowed sustained power budget. Below 90% suggests thermal or firmware throttling is cutting power before the limit is reached.")

                    if avg_utility_plateau < 75:
                        st.error(f"🚨 **ALERT**: Plateau PPT SLOW Limit average utility is {avg_utility_plateau:.1f}%, which is less than 75%.")
                    elif avg_utility_plateau < 90:
                        st.warning(f"⚠️ **WARNING**: Plateau PPT SLOW Limit average utility is {avg_utility_plateau:.1f}%, which is less than 90%.")
                    else:
                        st.success(f"✅ **OK**: Plateau PPT SLOW Limit average utility is {avg_utility_plateau:.1f}%.")

                    fig_slow = go.Figure()
                    fig_slow.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=df_clean['SLOW Limit [W]'],
                        mode='lines', name='SLOW Limit [W]',
                        line=dict(color='orange'), yaxis='y1'))
                    fig_slow.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=df_clean[power_col],
                        mode='lines', name='Package Power [W]', opacity=0.8,
                        line=dict(color='red'), yaxis='y1'))
                    fig_slow.add_trace(go.Scatter(
                        x=df_clean['Time_Axis'], y=df_clean[slow_col],
                        mode='lines', name='PPT SLOW Limit [%]',
                        line=dict(color='purple', dash='dot', width=1.5), yaxis='y2'))

                    fig_slow.add_vline(x=plateau_start_time, line_dash="solid",
                                       line_color="white", annotation_text="Plateau Start")
                    fig_slow.update_layout(
                        title="Power Limit vs Actual Power & PPT SLOW Utilisation",
                        xaxis_title=x_axis_label,
                        yaxis=dict(title="Power [W]", side='left'),
                        yaxis2=dict(title="PPT SLOW Limit [%]", overlaying='y', side='right'),
                        hovermode="x unified",
                        margin=dict(l=0, r=60, t=40, b=60),
                        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_slow, use_container_width=True)
                
                # --- Overall Conclusion ---
                st.markdown("---")
                if is_clock_dropping and is_power_dropping:
                    st.error("🚨 **OVERALL CONCLUSION**: Both metrics are dropping significantly. This strongly suggests Thermal or Power Limit Throttling is occurring.")

                with col_vrm:
                    if vrm_available:
                        st.subheader("4. Voltage Regulator (VDD) Analysis", divider="violet", help="Compares how quickly the main CPU VDD VRM heats up versus the CPU Die. If the VRM heats faster, the power delivery cooling may be the bottleneck.")

                        # Convert to numeric
                        for col in [vrm_col, die_avg_col] + ccd_cols:
                            if col in df_clean.columns:
                                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

                        def plateau_heating_rate(series, time_axis):
                            """
                            Heating rate = (90% of total rise) / time to reach that level.
                            Automatically finds the ramp end regardless of duration.
                            Returns (rate_C_per_s, start_val, threshold_val, t_to_plateau) or None.
                            """
                            valid = series.dropna()
                            if len(valid) < 5:
                                return None
                            t = time_axis.loc[valid.index]
                            start_val = valid.iloc[0]
                            peak_val  = valid.max()
                            rise = peak_val - start_val
                            if rise < 1.0:           # Less than 1°C total rise — no meaningful ramp
                                return None
                            threshold = start_val + 0.90 * rise
                            crossed = valid[valid >= threshold]
                            if len(crossed) == 0:
                                return None
                            t_cross = t.loc[crossed.index[0]] - t.iloc[0]
                            if t_cross <= 0:
                                return None
                            return (threshold - start_val) / t_cross, start_val, threshold, float(t_cross)

                        vrm_result = plateau_heating_rate(df_clean[vrm_col],     df_clean['Time_Axis'])
                        die_result = plateau_heating_rate(df_clean[die_avg_col], df_clean['Time_Axis'])

                        ccd_results = {}
                        for ccd_col in ccd_cols:
                            ccd_results[ccd_col] = plateau_heating_rate(df_clean[ccd_col], df_clean['Time_Axis'])

                        vrm_rate = vrm_result[0] if vrm_result else None
                        die_rate = die_result[0] if die_result else None

                        # --- Metrics row ---
                        all_temp_cols = [die_avg_col] + ccd_cols
                        metric_cols   = st.columns(1 + len(all_temp_cols))

                        with metric_cols[0]:
                            val = f"{vrm_rate:.2f} °C/s" if vrm_rate is not None else "N/A"
                            t_note = f" (in {vrm_result[3]:.1f}s)" if vrm_result else ""
                            st.metric(label="VRM Heating Rate", value=val,
                                      help=f"Rise to 90% of peak{t_note}. Plateau-based, not fixed window.")
                        with metric_cols[1]:
                            val = f"{die_rate:.2f} °C/s" if die_rate is not None else "N/A"
                            t_note = f" (in {die_result[3]:.1f}s)" if die_result else ""
                            st.metric(label="CPU Die (avg) Heating Rate", value=val,
                                      help=f"Rise to 90% of peak{t_note}.")
                        for i, ccd_col in enumerate(ccd_cols):
                            with metric_cols[2 + i]:
                                res = ccd_results[ccd_col]
                                label = ccd_col.replace(' [°C]', '').replace('CPU ', '')
                                val = f"{res[0]:.2f} °C/s" if res else "N/A"
                                t_note = f" (in {res[3]:.1f}s)" if res else ""
                                st.metric(label=f"{label} Heating Rate", value=val,
                                          help=f"Rise to 90% of peak{t_note}.")

                        # --- Status banners ---
                        vrm_faster_than_die = vrm_rate is not None and die_rate is not None and vrm_rate > die_rate
                        vrm_faster_than_any_ccd = any(
                            vrm_rate is not None and r is not None and vrm_rate > r[0]
                            for r in ccd_results.values()
                        )

                        if vrm_faster_than_die or vrm_faster_than_any_ccd:
                            st.error("🚨 **VRM Bottleneck Detected**: Power delivery is heating up faster than the cores.")
                        elif vrm_rate is None:
                            st.info("ℹ️ Could not detect a meaningful temperature ramp (< 1°C rise). VRM vs Die analysis requires a cold-start recording.")
                        else:
                            st.success("✅ **OK**: VRM is not heating faster than the CPU cores.")

                        # --- Plot: full-run temperatures with ramp markers ---
                        fig_vrm = go.Figure()
                        fig_vrm.add_trace(go.Scatter(
                            x=df_clean['Time_Axis'], y=df_clean[vrm_col],
                            mode='lines', name='VRM (VDDCR_VDD)', line=dict(color='violet')))
                        fig_vrm.add_trace(go.Scatter(
                            x=df_clean['Time_Axis'], y=df_clean[die_avg_col],
                            mode='lines', name='CPU Die (avg)', line=dict(color='orangered')))

                        ccd_colors = ['deepskyblue', 'limegreen', 'gold', 'hotpink']
                        for i, ccd_col in enumerate(ccd_cols):
                            label = ccd_col.replace(' [°C]', '').replace('CPU ', '')
                            fig_vrm.add_trace(go.Scatter(
                                x=df_clean['Time_Axis'], y=df_clean[ccd_col],
                                mode='lines', name=label,
                                line=dict(color=ccd_colors[i % len(ccd_colors)])))

                        # Draw plateau-crossing markers per sensor
                        if vrm_result:
                            fig_vrm.add_vline(x=vrm_result[3], line_dash="dot", line_color="violet",
                                              annotation_text=f"VRM plateau ({vrm_result[3]:.1f}s)")
                        if die_result:
                            fig_vrm.add_vline(x=die_result[3], line_dash="dot", line_color="orangered",
                                              annotation_text=f"Die plateau ({die_result[3]:.1f}s)")

                        fig_vrm.update_layout(
                            title="VRM vs CPU Temperatures Over Time",
                            xaxis_title=x_axis_label,
                            yaxis_title="Temperature [°C]",
                            hovermode="x unified",
                            margin=dict(l=0, r=0, t=40, b=60),
                            legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)
                        )
                        st.plotly_chart(fig_vrm, use_container_width=True)

                # --- Sections 5 & 6 side by side ---
                st.markdown("---")
                col_heat, col_global = st.columns(2)
                
                # Robust core temp detection
                core_temp_cols = {}
                c_pattern = re.compile(r'(?:CPU )?Core\s*#?(\d+)', re.IGNORECASE)
                for col in df_clean.columns:
                    if '°C' in col and 'avg' not in col.lower() and 'die' not in col.lower():
                        m = c_pattern.search(col)
                        if m:
                            c_num = int(m.group(1))
                            if c_num not in core_temp_cols:
                                core_temp_cols[c_num] = col

                with col_heat:
                    if len(core_temp_cols) >= 2:
                        st.subheader("5. CPU Die Thermal Mockup", divider="orange",
                                     help="A schematic diagram of the AMD CPU die layout. Shows CCDs (Core Complex Dies) with individual cores and L3 cache, the IO Die, and VRM components. Colors reflect temperature via a heatmap scale.")

                        agg_mode = st.radio("Metric", ["Average", "Maximum"], horizontal=True,
                                            key="core_heatmap_agg")

                        def _agg_col(col_name):
                            if col_name not in df_clean.columns:
                                return None
                            df_clean[col_name] = pd.to_numeric(df_clean[col_name], errors='coerce')
                            s = df_clean.loc[plateau_start_idx:, col_name].dropna()
                            if s.empty:
                                return None
                            return round(s.mean() if agg_mode == "Average" else s.max(), 1)

                        # --- Detect IOD temp ---
                        iod_col = next((c for c in df_clean.columns if 'IOD' in c and 'Average' in c and '°C' in c), None)
                        if not iod_col:
                            iod_col = next((c for c in df_clean.columns if 'IOD Hotspot' in c), None)
                        if not iod_col:
                            iod_col = next((c for c in df_clean.columns if 'IOD' in c and '°C' in c), None)
                        iod_val = _agg_col(iod_col) if iod_col else None

                        sorted_cores = sorted(core_temp_cols.keys())
                        core_vals = []
                        for n in sorted_cores:
                            core_vals.append(_agg_col(core_temp_cols[n]))

                        # --- Detect per-CCD die temps ---
                        ccd_die_pattern = re.compile(r'CCD\s*(\d+).*Tdie', re.IGNORECASE)
                        ccd_die_temps = {}  # {ccd_idx: value}
                        ccd_die_cols  = {}  # {ccd_idx: col_name}
                        for col_c in df_clean.columns:
                            m = ccd_die_pattern.search(col_c)
                            if m and '°C' in col_c:
                                cidx = int(m.group(1)) - 1
                                ccd_die_temps[cidx] = _agg_col(col_c)
                                ccd_die_cols[cidx]  = col_c

                        # --- Detect per-CCD L3 cache temps ---
                        ccd_l3_pattern = re.compile(r'CCD\s*(\d+).*L3|L3.*CCD\s*(\d+)', re.IGNORECASE)
                        ccd_l3_temps = {}  # {ccd_idx: value}
                        ccd_l3_cols  = {}  # {ccd_idx: col_name}
                        for col_c in df_clean.columns:
                            m = ccd_l3_pattern.search(col_c)
                            if m and '°C' in col_c:
                                cidx = int((m.group(1) or m.group(2))) - 1
                                ccd_l3_temps[cidx] = _agg_col(col_c)
                                ccd_l3_cols[cidx]  = col_c

                        # --- CPU Die average temp ---
                        die_avg_val_s = _agg_col('CPU Die (average) [°C]')

                        # --- Detect VRM temps ---
                        vrm_core_val = _agg_col('CPU VDDCR_VDD VRM (SVI3 TFN) [°C]')
                        vrm_soc_val  = _agg_col('CPU VDDCR_SOC VRM (SVI3 TFN) [°C]')
                        vrm_misc_val = _agg_col('CPU VDD_MISC VRM (SVI3 TFN) [°C]')
                        vrm_core_col = 'CPU VDDCR_VDD VRM (SVI3 TFN) [°C]'
                        vrm_soc_col  = 'CPU VDDCR_SOC VRM (SVI3 TFN) [°C]'
                        vrm_misc_col = 'CPU VDD_MISC VRM (SVI3 TFN) [°C]'

                        n_cores = len(sorted_cores)
                        n_ccds  = 2 if n_cores > 8 else 1

                        valid_temps = [v for v in core_vals if v is not None]
                        if iod_val is not None:       valid_temps.append(iod_val)
                        if die_avg_val_s is not None: valid_temps.append(die_avg_val_s)
                        for vv in list(ccd_die_temps.values()) + list(ccd_l3_temps.values()):
                            if vv is not None: valid_temps.append(vv)
                        for vv in [vrm_core_val, vrm_soc_val, vrm_misc_val]:
                            if vv is not None:
                                valid_temps.append(vv)

                        if valid_temps:
                            h_val  = max(valid_temps)
                            c_val  = min(valid_temps)
                            core_vals_notnone = [v for v in core_vals if v is not None]
                            spread = (max(core_vals_notnone) - min(core_vals_notnone)) if len(core_vals_notnone) >= 2 else 0

                            # --- Metrics row ---
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Hottest Point", f"{h_val:.1f}°C")
                            m2.metric("Coolest Point", f"{c_val:.1f}°C")
                            m3.metric("Core Spread",   f"{spread:.1f}°C")

                            if spread > 15:
                                st.error(f"🚨 **ALERT**: High thermal delta ({spread:.1f}°C). This may indicate uneven thermal paste application.")
                            elif spread > 8:
                                st.warning(f"⚠️ **WARNING**: Moderate thermal delta ({spread:.1f}°C).")
                            else:
                                st.success(f"✅ **OK**: Thermals are well-balanced.")

                            # -------------------------------------------------------
                            # Schematic AMD Die Diagram — Plotly shapes + annotations
                            # Coordinate space: x 0–1000, y 0–850 (y increases upward)
                            # -------------------------------------------------------
                            vmin_t = min(valid_temps) - 5
                            vmax_t = max(valid_temps) + 5

                            def temp_to_color(val):
                                if val is None:
                                    return 'rgba(55,58,68,1)'
                                ratio = max(0.0, min(1.0, (val - vmin_t) / (vmax_t - vmin_t)))
                                if ratio < 0.5:
                                    r_c = int(ratio * 2 * 220)
                                    g_c = 200
                                else:
                                    r_c = 220
                                    g_c = int((1 - (ratio - 0.5) * 2) * 180)
                                return f'rgba({r_c},{g_c},0,0.88)'

                            # --- Text styling helper ---
                            def label_font(size, color='#111111'):
                                return dict(
                                    size=size,
                                    color=color,
                                    shadow='0px 0px 3px white, 0px 0px 3px white'
                                )

                            def add_click_grid(targets, x0, y0, x1, y1, col_name):
                                """Fills a rectangle with a dense 10x10 marker grid for full-box clickability."""
                                if not col_name: return
                                x_pts = np.linspace(x0, x1, 8)
                                y_pts = np.linspace(y0, y1, 8)
                                for x in x_pts:
                                    for y in y_pts:
                                        targets.append({"x": x, "y": y, "col": col_name})

                            fig_die = go.Figure()
                            shapes  = []
                            annots  = []
                            click_targets = []  # List of dicts: {"x":, "y":, "col":}

                            # --- Substrate (CPU Package) ---
                            PKG_X0, PKG_Y0, PKG_X1, PKG_Y1 = 20, 130, 980, 820
                            shapes.append(dict(
                                type="rect", x0=PKG_X0, y0=PKG_Y0, x1=PKG_X1, y1=PKG_Y1,
                                line=dict(color="rgba(200,200,200,0.5)", width=3),
                                fillcolor="rgba(32,34,40,1)"
                            ))
                            # Package label placed at BOTTOM edge — avoids overlap with CCD/IOD content
                            annots.append(dict(
                                x=PKG_X0 + 12, y=PKG_Y0 + 8,
                                text="CPU Package",
                                showarrow=False, font=dict(size=9, color="rgba(160,160,160,0.7)"),
                                xanchor="left", yanchor="bottom"
                            ))

                            # --- CCDs ---
                            # CCD_HDR_H = height reserved at the top of each CCD box for the label strip
                            CCD_HDR_H = 30
                            if n_ccds == 1:
                                ccd_configs = [
                                    {"label": "CCD 1", "ccd_idx": 0,
                                     "cores": list(zip(sorted_cores[:8], core_vals[:8])),
                                     "x0": 50, "y0": 345, "x1": 490, "y1": 800}
                                ]
                            else:
                                ccd_configs = [
                                    {"label": "CCD 1", "ccd_idx": 0,
                                     "cores": list(zip(sorted_cores[:8], core_vals[:8])),
                                     "x0": 50,  "y0": 405, "x1": 490, "y1": 800},
                                    {"label": "CCD 2", "ccd_idx": 1,
                                     "cores": list(zip(sorted_cores[8:16], core_vals[8:16])),
                                     "x0": 510, "y0": 405, "x1": 950, "y1": 800},
                                ]

                            for ccd in ccd_configs:
                                cx0, cy0, cx1, cy1 = ccd["x0"], ccd["y0"], ccd["x1"], ccd["y1"]
                                ccd_cores = ccd["cores"]
                                ccd_w = cx1 - cx0
                                ccd_h = cy1 - cy0
                                cidx  = ccd["ccd_idx"]

                                # CCD die temp for coloring the header strip
                                ccd_die_v = ccd_die_temps.get(cidx)
                                l3_v      = ccd_l3_temps.get(cidx)

                                # CCD outer border — neutral fill, header strip carries any die temp
                                shapes.append(dict(
                                    type="rect", x0=cx0, y0=cy0, x1=cx1, y1=cy1,
                                    line=dict(color="rgba(220,220,220,0.7)", width=2),
                                    fillcolor="rgba(42,46,56,1)"
                                ))

                                # --- CCD header strip (top CCD_HDR_H units) ---
                                # Colored by CCD die temp; label sits here — no overlap with cores
                                hdr_y0 = cy1 - CCD_HDR_H
                                hdr_y1 = cy1
                                shapes.append(dict(
                                    type="rect", x0=cx0+2, y0=hdr_y0, x1=cx1-2, y1=hdr_y1,
                                    line=dict(color="rgba(0,0,0,0)", width=0),
                                    fillcolor=temp_to_color(ccd_die_v) if ccd_die_v is not None else "rgba(50,55,68,1)"
                                ))
                                ccd_die_str = f" — {ccd_die_v:.1f}°C" if ccd_die_v is not None else ""
                                annots.append(dict(
                                    x=(cx0+cx1)/2, y=(hdr_y0+hdr_y1)/2,
                                    text=f"<b>{ccd['label']}{ccd_die_str}</b>",
                                    showarrow=False, font=label_font(10),
                                    xanchor="center", yanchor="middle"
                                ))
                                add_click_grid(click_targets, cx0, hdr_y0, cx1, hdr_y1, ccd_die_cols.get(cidx))

                                # --- L3 Cache bar — bottom 25% of content area ---
                                content_y0 = cy0         # bottom of CCD
                                content_y1 = hdr_y0      # top of content = bottom of header strip
                                content_h  = content_y1 - content_y0
                                cache_h  = content_h * 0.27
                                cache_y0 = content_y0 + 5
                                cache_y1 = cache_y0 + cache_h
                                l3_fill  = temp_to_color(l3_v) if l3_v is not None else "rgba(58,62,74,1)"
                                shapes.append(dict(
                                    type="rect", x0=cx0+7, y0=cache_y0, x1=cx1-7, y1=cache_y1,
                                    line=dict(color="rgba(150,150,150,0.4)", width=1),
                                    fillcolor=l3_fill
                                ))
                                l3_str = f"L3 Cache — {l3_v:.1f}°C" if l3_v is not None else "L3 Cache"
                                annots.append(dict(
                                    x=(cx0+cx1)/2, y=(cache_y0+cache_y1)/2,
                                    text=f"<b>{l3_str}</b>",
                                    showarrow=False, font=label_font(10),
                                    xanchor="center", yanchor="middle"
                                ))
                                add_click_grid(click_targets, cx0+7, cache_y0, cx1-7, cache_y1, ccd_l3_cols.get(cidx))

                                # --- 8 Cores — 2 rows × 4 cols, between cache and header ---
                                cores_y0    = cache_y1 + 5
                                cores_y1    = content_y1 - 5   # clear gap below header strip
                                core_area_h = cores_y1 - cores_y0
                                core_w = (ccd_w - 14) / 4
                                core_h = (core_area_h - 10) / 2
                                pad = 3

                                for i, (core_num, temp) in enumerate(ccd_cores):
                                    row_i = i // 4
                                    col_i = i % 4
                                    bx0 = cx0 + 7 + col_i * core_w + pad
                                    bx1 = bx0 + core_w - pad * 2
                                    by0 = cores_y0 + 4 + row_i * core_h + pad
                                    by1 = by0 + core_h - pad * 2

                                    shapes.append(dict(
                                        type="rect", x0=bx0, y0=by0, x1=bx1, y1=by1,
                                        line=dict(color="rgba(0,0,0,0.7)", width=1),
                                        fillcolor=temp_to_color(temp)
                                    ))
                                    temp_str = f"{temp:.1f}°C" if temp is not None else "N/A"
                                    annots.append(dict(
                                        x=(bx0+bx1)/2, y=(by0+by1)/2,
                                        text=f"<b>Core {core_num}</b><br><span style='font-size:8px'>{temp_str}</span>",
                                        showarrow=False, font=label_font(9),
                                        xanchor="center", yanchor="middle"
                                    ))
                                    add_click_grid(click_targets, bx0, by0, bx1, by1, core_temp_cols[core_num])

                            # --- IO Die ---
                            IOD_X0, IOD_Y0, IOD_X1, IOD_Y1 = 285, 160, 715, 330
                            shapes.append(dict(
                                type="rect", x0=IOD_X0, y0=IOD_Y0, x1=IOD_X1, y1=IOD_Y1,
                                line=dict(color="rgba(220,220,220,0.75)", width=2),
                                fillcolor=temp_to_color(iod_val)
                            ))
                            iod_str = f"{iod_val:.1f}°C" if iod_val is not None else "N/A"
                            annots.append(dict(
                                x=(IOD_X0+IOD_X1)/2, y=(IOD_Y0+IOD_Y1)/2,
                                text=f"<b>IO Die — {iod_str}</b>",
                                showarrow=False, font=label_font(12),
                                xanchor="center", yanchor="middle"
                            ))
                            add_click_grid(click_targets, IOD_X0, IOD_Y0, IOD_X1, IOD_Y1, iod_col)

                            # --- VRM Boxes (below package) ---
                            vrm_defs = [
                                {"label": "CPU Core VRM", "val": vrm_core_val, "x0": 50,  "x1": 300},
                                {"label": "CPU SOC VRM",  "val": vrm_soc_val,  "x0": 375, "x1": 625},
                                {"label": "CPU MISC VRM", "val": vrm_misc_val, "x0": 700, "x1": 950},
                            ]
                            VRM_Y0, VRM_Y1 = 20, 115
                            for vrm in vrm_defs:
                                shapes.append(dict(
                                    type="rect", x0=vrm["x0"], y0=VRM_Y0, x1=vrm["x1"], y1=VRM_Y1,
                                    line=dict(color="rgba(200,200,200,0.55)", width=2),
                                    fillcolor=temp_to_color(vrm["val"])
                                ))
                                vstr = f"{vrm['val']:.1f}°C" if vrm["val"] is not None else "N/A"
                                annots.append(dict(
                                    x=(vrm["x0"]+vrm["x1"])/2, y=(VRM_Y0+VRM_Y1)/2,
                                    text=f"<b>{vrm['label']}</b><br>{vstr}",
                                    showarrow=False, font=label_font(9),
                                    xanchor="center", yanchor="middle"
                                ))
                                vcol = [vrm_core_col, vrm_soc_col, vrm_misc_col][vrm_defs.index(vrm)]
                                add_click_grid(click_targets, vrm["x0"], VRM_Y0, vrm["x1"], VRM_Y1, vcol if vcol in df_clean.columns else None)

                            # --- Hidden scatter trace for colorbar ---
                            fig_die.add_trace(go.Scatter(
                                x=[None], y=[None], mode='markers',
                                marker=dict(
                                    colorscale='RdYlGn_r', cmin=vmin_t, cmax=vmax_t,
                                    color=[vmin_t],
                                    colorbar=dict(
                                        title=dict(text="°C", side="right"),
                                        thickness=14, len=0.85,
                                        tickfont=dict(size=10)
                                    ),
                                    showscale=True
                                ),
                                showlegend=False, hoverinfo='skip'
                            ))

                            # --- Interactive Click Targets ---
                            target_x = [t["x"] for t in click_targets]
                            target_y = [t["y"] for t in click_targets]
                            target_cols = [t["col"] for t in click_targets]
                            
                            fig_die.add_trace(go.Scatter(
                                x=target_x, y=target_y, mode='markers',
                                marker=dict(size=80, color='rgba(0,0,0,0)'), # Larger, still invisible
                                customdata=target_cols,
                                hovertemplate="Click to view telemetry<extra></extra>",
                                name="interactive_targets",
                                showlegend=False
                            ))

                            fig_die.update_layout(
                                title=dict(text=f"CPU Die Thermal Diagram ({agg_mode} @ Plateau)", font=dict(size=13)),
                                shapes=shapes,
                                annotations=annots,
                                xaxis=dict(range=[0, 1000], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
                                yaxis=dict(range=[0, 850],  showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
                                height=520,
                                margin=dict(l=10, r=70, t=45, b=10),
                                paper_bgcolor='rgba(20,20,22,1)',
                                plot_bgcolor='rgba(20,20,22,1)',
                                dragmode=False # Disable panning/zooming to make clicks more reliable
                            )
                            
                            event = st.plotly_chart(fig_die, on_select="rerun", selection_mode="points", width="stretch", key=f"die_mockup_{st.session_state.selection_reset_counter}")
                            
                            if event and "selection" in event:
                                points = event["selection"].get("points", [])
                                if points:
                                    new_sensors = set(p["customdata"] for p in points if p.get("customdata"))
                                    current_sensors = set(st.session_state.selected_thermal_sensors)
                                    
                                    # Additive behavior: add new distinct ones to the list
                                    updated_sensors = list(current_sensors.union(new_sensors))
                                    updated_sensors.sort()
                                    
                                    if st.session_state.selected_thermal_sensors != updated_sensors:
                                        st.session_state.selected_thermal_sensors = updated_sensors
                                        st.rerun()

                    else:
                        st.info("ℹ️ No per-core sensors found.")

                with col_global:
                    global_sensor_targets = [
                        'CPU Die (average) [°C]',
                        'CPU Tctl/Tdie [°C]',
                        iod_col,
                        vrm_core_col,
                        vrm_soc_col,
                        vrm_misc_col
                    ]
                    global_sensor_targets = [s for s in global_sensor_targets if s] # filter None

                    st.subheader("6. Global Temperature Telemetry", divider="blue",
                                 help="Aggregates all high-level CPU and VRM sensors.")

                    selected_sensors = st.session_state.selected_thermal_sensors
                    
                    if selected_sensors:
                        display_sensors = [s for s in selected_sensors if s in df_clean.columns]
                        if st.button("Reset Selection", type="secondary"):
                            st.session_state.selected_thermal_sensors = []
                            st.session_state.selection_reset_counter += 1
                            st.rerun()
                    else:
                        display_sensors = []
                    
                    if display_sensors:
                        fig_global = go.Figure()
                        color_map = {
                            'Tctl/Tdie': 'red', 'IOD Hotspot': 'orange', 'VDDCR_VDD VRM': 'violet', 
                            'VDDCR_SOC VRM': 'magenta', 'VDD_MISC VRM': 'mediumpurple', 'Die (average)': 'coral'
                        }
                        for s in display_sensors:
                            name = s.replace(' [°C]', '').replace(' (SVI3 TFN)', '').replace('CPU ', '')
                            # Color logic: use discrete colors for globals, fallback to default for cores/other
                            line_color = color_map.get(name)
                            fig_global.add_trace(go.Scatter(
                                x=df_clean['Time_Axis'], y=df_clean[s], 
                                mode='lines', name=name, 
                                line=dict(color=line_color, width=1.8 if selected_sensors else 1.5)
                            ))
                        fig_global.update_layout(
                            height=450, margin=dict(l=0, r=0, t=30, b=60), 
                            yaxis=dict(title="Temperature (°C)"),
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5)
                        )
                        st.plotly_chart(fig_global, width="stretch")
                    else:
                        st.info("📍 **Choose a Component to View the Temperature Plot**")


    except Exception as e:
        st.error(f"Error processing file: {e}")
