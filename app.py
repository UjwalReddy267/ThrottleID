import streamlit as st

st.set_page_config(
    page_title="ThrottleID - PC Diagnostics",
    page_icon="🔍",
    layout="wide"
)

st.title("ThrottleID")
st.write("Welcome to ThrottleID! This tool helps you analyze HWiNFO telemetry data to detect potential system throttling.")

st.markdown("""
### Available Tools
👈 **Select a page from the sidebar to begin.**

- **CSV Plotter**: Compare two HWiNFO CSV logs to find common telemetry data and plot them side by side.
- **CPU Throttle Checker**: Upload a single CSV log and run linear regression on your CPU clocks and wattage to see if performance is degrading over time.
- **Live Test**: moved to the Live dashboard (below).
- **Live dashboard** (separate app): run a guided CPU/GPU thermal test suite (idle, Cinebench, Prime95, FurMark) from HWiNFO shared memory with live charts and throttle alerts, monitor your PC live while gaming, and browse run history. Start it with `venv\\Scripts\\python.exe live_app.py` and open http://localhost:8080.
- **GPU Throttle Checker**: (Coming Soon) Check for GPU throttling.
""")
