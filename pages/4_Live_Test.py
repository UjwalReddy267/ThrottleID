"""Live Thermal Test: moved to the NiceGUI live dashboard (live_app.py)."""
import streamlit as st

st.set_page_config(page_title="Live Thermal Test", layout="wide")
st.title("Live Thermal Test")
st.info(
    "The live test suite and monitor moved to a separate dashboard with real-time push updates. "
    "Start it from the project folder with `venv\\Scripts\\python.exe live_app.py` "
    "and open http://localhost:8080 (Dashboard, Setup, History)."
)
