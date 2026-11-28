import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="CSV Compare & Plot", layout="wide")

st.title("CSV Compare & Plot")
st.write("Upload two CSV files to easily find common fields and visualize their values.")

col1, col2 = st.columns(2)

with col1:
    file1 = st.file_uploader("Upload first CSV", type=["csv"], key="file1")

with col2:
    file2 = st.file_uploader("Upload second CSV", type=["csv"], key="file2")

if file1 and file2:
    try:
        df1 = pd.read_csv(file1, encoding='windows-1252', skipfooter=2, engine="python", true_values=['Yes'], false_values=['No'])
        df2 = pd.read_csv(file2, encoding='windows-1252', skipfooter=2, engine="python", true_values=['Yes'], false_values=['No'])
        
        for df in [df1, df2]:
            try:
                # Ensure we have a Datetime index
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), dayfirst=True)
                df.index.name = 'Datetime'
                # Calculate relative time in seconds
                df['RelativeTime'] = (df.index - df.index[0]).total_seconds()
                df.drop(columns=['Date', 'Time'], inplace=True, errors='ignore')
            except Exception:
                # Fallback to index if datetime parsing fails
                df['RelativeTime'] = range(len(df))
        
        st.success("Successfully loaded both datasets!")
        
        # Time Offset for the second plot
        st.markdown("---")
        st.subheader("Alignment Settings")
        time_offset = st.slider(
            "Time Offset for Second Plot (Seconds)",
            min_value=-5.0,
            max_value=5.0,
            value=0.0,
            step=0.1,
            help="Fine-tune the horizontal alignment of the second dataset relative to the first."
        )
        
        # Find common columns, excluding static text columns like Date/Time and our new RelativeTime
        common_cols = sorted([c for c in list(set(df1.columns) & set(df2.columns)) if c not in ['Date', 'Time', 'RelativeTime'] and not c.startswith('Unnamed:')])
        
        if not common_cols:
            st.warning("No common fields found between the two CSV files.")
        else:
            st.markdown("---")
            st.subheader("Data Visualization")
            
            import re
            def format_column_name(col_name):
                # Remove anything in square brackets and trim whitespace
                return re.sub(r'\s*\[.*?\]', '', col_name).strip()
            
            # Initialize session state for plots if not already present
            if 'plot_keys' not in st.session_state:
                st.session_state.plot_keys = [0]
                st.session_state.next_key = 1
            
            # Container for all plots
            for idx, key in enumerate(st.session_state.plot_keys):
                with st.container():
                    col_sel, col_rem = st.columns([0.92, 0.08])
                    with col_sel:
                        selected_col = st.selectbox(
                            f"Select field for Plot {idx+1}:", 
                            common_cols, 
                            key=f"plot_sel_{key}",
                            format_func=format_column_name
                        )
                    with col_rem:
                        st.write("##") # Align button with selectbox
                        if st.button("🗑️", key=f"remove_{key}", help="Remove this plot"):
                            if len(st.session_state.plot_keys) > 1:
                                st.session_state.plot_keys.pop(idx)
                                st.rerun()
                            else:
                                st.warning("At least one plot must remain.")

                    if selected_col:
                        # Extract the unit from the column name if present
                        unit_match = re.search(r'\[(.*?)\]', selected_col)
                        unit = unit_match.group(1) if unit_match else ""
                        
                        # Try coercing to numeric
                        if unit == 'Yes/No':
                            df1_col_num = df1[selected_col].astype(float)
                            df2_col_num = df2[selected_col].astype(float)
                        else:
                            df1_col_num = pd.to_numeric(df1[selected_col], errors='coerce')
                            df2_col_num = pd.to_numeric(df2[selected_col], errors='coerce')
                        
                        # Check if we have any valid numeric data after coercion
                        has_numeric1 = not df1_col_num.dropna().empty
                        has_numeric2 = not df2_col_num.dropna().empty
                        
                        if has_numeric1 or has_numeric2:
                            fig = go.Figure()
                            
                            if has_numeric1:
                                trace_name = file1.name.rsplit('.', 1)[0]
                                fig.add_trace(go.Scatter(
                                    x=df1.loc[df1_col_num.notna(), 'RelativeTime'],
                                    y=df1_col_num.dropna().values,
                                    mode='lines',
                                    name=trace_name,
                                    line=dict(color='#ff4b4b'), # Red
                                    line_shape='hv' if unit == 'Yes/No' else None,
                                    opacity=0.8
                                ))
                            else:
                                st.info(f"Column '{selected_col}' in {file1.name} contains no valid data.")
                                
                            if has_numeric2:
                                trace_name = file2.name.rsplit('.', 1)[0]
                                fig.add_trace(go.Scatter(
                                    x=df2.loc[df2_col_num.notna(), 'RelativeTime'] + time_offset,
                                    y=df2_col_num.dropna().values,
                                    mode='lines',
                                    name=trace_name,
                                    line=dict(color='#00d1b2'), # Green
                                    line_shape='hv' if unit == 'Yes/No' else None,
                                    opacity=0.8
                                ))
                            else:
                                st.info(f"Column '{selected_col}' in {file2.name} contains no valid data.")
                                
                            fig.update_layout(
                                title=f"Comparison of {format_column_name(selected_col)}",
                                xaxis_title="Time (Seconds)",
                                yaxis_title=unit if unit else "Value",
                                legend_title="Datasets",
                                hovermode="x unified",
                                height=450,
                                margin=dict(l=0, r=0, t=40, b=0)
                            )
                            
                            if unit == 'Yes/No':
                                fig.update_layout(
                                    yaxis=dict(
                                        tickvals=[0, 1],
                                        ticktext=['No (0)', 'Yes (1)']
                                    )
                                )
                                
                            st.plotly_chart(fig, use_container_width=True, key=f"chart_{key}")
                        else:
                            st.warning(f"The selected column '{selected_col}' does not contain plottable numeric data.")
                st.markdown("---")

            if st.button("➕ Add Plot"):
                st.session_state.plot_keys.append(st.session_state.next_key)
                st.session_state.next_key += 1
                st.rerun()
                    

                    
    except Exception as e:
        st.error(f"An error occurred while reading the files: {e}")
