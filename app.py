from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import detrend, find_peaks, windows


st.set_page_config(
    page_title="PumpCare CMS",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 12px 14px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@dataclass
class Analysis:
    time: np.ndarray
    signal: np.ndarray
    frequency: np.ndarray
    amplitude_peak: np.ndarray
    rms: float
    peak: float
    peak_to_peak: float
    crest_factor: float
    dominant_frequency: float
    frequency_resolution: float


def analyse_signal(values: np.ndarray, sample_rate: float) -> Analysis:
    """Calculate basic waveform statistics and a single-sided FFT peak spectrum."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 32:
        raise ValueError("At least 32 valid samples are required.")
    if sample_rate <= 0:
        raise ValueError("Sampling frequency must be positive.")

    x = detrend(x, type="constant")
    n = x.size
    time = np.arange(n) / sample_rate
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    p2p = float(np.ptp(x))
    crest = float(peak / rms) if rms > 0 else float("nan")

    win = windows.hann(n, sym=False)
    spectrum = np.fft.rfft(x * win)
    coherent_gain = np.sum(win)
    amplitude = np.abs(spectrum) * (2.0 / coherent_gain)
    amplitude[0] *= 0.5
    if n % 2 == 0:
        amplitude[-1] *= 0.5
    frequency = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    valid = frequency > 0
    if np.any(valid):
        idx = int(np.argmax(amplitude[valid]))
        dominant_frequency = float(frequency[valid][idx])
    else:
        dominant_frequency = 0.0

    return Analysis(
        time=time,
        signal=x,
        frequency=frequency,
        amplitude_peak=amplitude,
        rms=rms,
        peak=peak,
        peak_to_peak=p2p,
        crest_factor=crest,
        dominant_frequency=dominant_frequency,
        frequency_resolution=sample_rate / n,
    )


def make_sample(case: str, sample_rate: float, duration: float, rpm: float, noise: float):
    n = max(2048, int(sample_rate * duration))
    t = np.arange(n) / sample_rate
    one_x = rpm / 60.0
    rng = np.random.default_rng(42)
    x = noise * rng.normal(size=n)

    if case == "Healthy-like baseline":
        x += 0.25 * np.sin(2 * np.pi * one_x * t)
        x += 0.06 * np.sin(2 * np.pi * 2 * one_x * t)
    elif case == "Dominant 1X component":
        x += 1.0 * np.sin(2 * np.pi * one_x * t)
        x += 0.08 * np.sin(2 * np.pi * 2 * one_x * t)
    elif case == "Harmonic-rich waveform":
        x += 0.55 * np.sin(2 * np.pi * one_x * t)
        x += 0.42 * np.sin(2 * np.pi * 2 * one_x * t)
        x += 0.25 * np.sin(2 * np.pi * 3 * one_x * t)
        x += 0.12 * np.sin(2 * np.pi * 4 * one_x * t)
    elif case == "Impact-like signal":
        x += 0.2 * np.sin(2 * np.pi * one_x * t)
        impact_positions = np.arange(int(sample_rate * 0.1), n, int(sample_rate * 0.23))
        for pos in impact_positions:
            length = min(int(sample_rate * 0.025), n - pos)
            if length > 0:
                x[pos:pos + length] += 1.2 * np.exp(-np.arange(length) / (sample_rate * 0.004))
    return t, x


st.title("⚙️ PumpCare CMS")
st.caption("Pump Condition Monitoring & Diagnostic System · Prototype V0.1")
st.info(
    "Prototype for engineering learning and dataset evaluation. "
    "It does not replace a calibrated vibration analyser, machine protection system, "
    "or an approved machinery assessment procedure."
)

with st.sidebar:
    st.header("Analysis setup")
    pump_tag = st.text_input("Pump tag", "P-1001 A")
    motor_tag = st.text_input("Motor tag", "M-1001 A")
    rpm = st.number_input("Running speed (RPM)", min_value=1.0, value=1480.0, step=10.0)
    machine_note = st.text_input("Operating condition", "Steady state")
    units = st.selectbox("Input acceleration unit", ["m/s²", "g"])
    st.divider()
    st.caption("1X frequency is calculated from the RPM entered above.")

tab_dashboard, tab_analysis, tab_assets, tab_method = st.tabs(
    ["Dashboard", "Vibration Analysis", "Pump Register", "Methods & Standards"]
)

with tab_assets:
    st.subheader("Pump and motor register")
    assets = pd.DataFrame([
        {
            "Pump Tag": pump_tag,
            "Motor Tag": motor_tag,
            "Equipment": "Centrifugal pump + electric motor",
            "Speed (RPM)": rpm,
            "Operating Condition": machine_note,
            "Status": "Prototype asset",
        }
    ])
    st.dataframe(assets, use_container_width=True, hide_index=True)
    st.caption("Asset details will be expanded to include bearings, rated flow/head, motor rating and measurement locations.")

with tab_analysis:
    st.subheader("Waveform and FFT analysis")
    source = st.radio("Data source", ["Generate test signal", "Upload CSV waveform"], horizontal=True)

    signal = None
    sample_rate = None
    signal_name = ""

    if source == "Generate test signal":
        col1, col2, col3 = st.columns(3)
        with col1:
            case = st.selectbox(
                "Test case",
                [
                    "Healthy-like baseline",
                    "Dominant 1X component",
                    "Harmonic-rich waveform",
                    "Impact-like signal",
                ],
            )
        with col2:
            sample_rate = st.number_input("Sampling rate (Hz)", 100.0, 50000.0, 6400.0, 100.0)
        with col3:
            duration = st.number_input("Duration (seconds)", 0.5, 10.0, 2.0, 0.5)
        noise = st.slider("Noise level (arbitrary acceleration units)", 0.0, 0.5, 0.04, 0.01)
        _, signal = make_sample(case, sample_rate, duration, rpm, noise)
        signal_name = case
    else:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
                if not numeric_cols:
                    st.error("The CSV must contain at least one numeric acceleration column.")
                else:
                    signal_col = st.selectbox("Acceleration column", numeric_cols)
                    sample_rate = st.number_input("Sampling rate (Hz)", 10.0, 100000.0, 6400.0, 100.0)
                    signal = df[signal_col].dropna().to_numpy(dtype=float)
                    signal_name = uploaded.name
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    if signal is not None and sample_rate is not None:
        scale = 9.80665 if units == "g" else 1.0
        try:
            result = analyse_signal(signal * scale, sample_rate)
            st.caption(
                f"Dataset: {signal_name} · Samples: {len(result.signal):,} · "
                f"Duration: {len(result.signal)/sample_rate:.3f} s · "
                f"Frequency resolution: {result.frequency_resolution:.3f} Hz"
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Acceleration RMS", f"{result.rms:.3f} m/s²")
            m2.metric("Peak", f"{result.peak:.3f} m/s²")
            m3.metric("Peak-to-peak", f"{result.peak_to_peak:.3f} m/s²")
            m4.metric("Crest factor", f"{result.crest_factor:.2f}")
            m5.metric("Dominant frequency", f"{result.dominant_frequency:.2f} Hz")

            fig_wave = go.Figure()
            fig_wave.add_trace(go.Scattergl(x=result.time, y=result.signal, mode="lines", name="Acceleration"))
            fig_wave.update_layout(
                title="Time waveform",
                xaxis_title="Time (s)",
                yaxis_title="Acceleration (m/s²)",
                height=360,
                margin=dict(l=20, r=20, t=55, b=20),
            )
            st.plotly_chart(fig_wave, use_container_width=True)

            fig_fft = go.Figure()
            fig_fft.add_trace(
                go.Scattergl(
                    x=result.frequency,
                    y=result.amplitude_peak,
                    mode="lines",
                    name="FFT amplitude",
                )
            )
            one_x = rpm / 60.0
            for order in range(1, 6):
                freq = order * one_x
                if freq <= sample_rate / 2:
                    fig_fft.add_vline(
                        x=freq,
                        line_dash="dash",
                        annotation_text=f"{order}X",
                        annotation_position="top",
                    )
            fig_fft.update_layout(
                title="Single-sided FFT amplitude spectrum",
                xaxis_title="Frequency (Hz)",
                yaxis_title="Peak amplitude (m/s²)",
                height=420,
                margin=dict(l=20, r=20, t=65, b=20),
            )
            st.plotly_chart(fig_fft, use_container_width=True)

            peak_indices, _ = find_peaks(result.amplitude_peak, distance=2)
            peak_indices = peak_indices[np.argsort(result.amplitude_peak[peak_indices])[::-1]][:10]
            peak_table = pd.DataFrame({
                "Frequency (Hz)": result.frequency[peak_indices],
                "Amplitude (m/s² peak)": result.amplitude_peak[peak_indices],
            }).sort_values("Amplitude (m/s² peak)", ascending=False)
            st.subheader("Dominant spectral peaks")
            st.dataframe(peak_table, use_container_width=True, hide_index=True)

            st.download_button(
                "Download analysed waveform CSV",
                data=pd.DataFrame({
                    "time_s": result.time,
                    "acceleration_m_s2": result.signal,
                }).to_csv(index=False).encode("utf-8"),
                file_name="pumpcare_analysed_waveform.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Analysis error: {exc}")

with tab_dashboard:
    st.subheader("Condition monitoring overview")
    st.write(f"**Selected asset:** {pump_tag} · **Motor:** {motor_tag}")
    st.write(f"**Operating speed:** {rpm:.0f} RPM · **Operating condition:** {machine_note}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered assets", "1", help="Prototype register currently contains the selected asset.")
    c2.metric("Measurements uploaded", "0", help="Increases as measurement session storage is implemented.")
    c3.metric("Active alerts", "Not evaluated")
    c4.metric("Condition status", "Awaiting data")
    st.markdown("### Measurement workflow")
    st.write("1. Select the pump and motor. 2. Upload a waveform or generate a test signal. 3. Review waveform and FFT. 4. Save the measurement session in a future release.")
    st.warning("No machine severity status is assigned in this first release. Applicable evaluation requires machine classification, support type, measurement location, operating conditions and the correct standard limits.")

with tab_method:
    st.subheader("Engineering method register")
    methods = pd.DataFrame([
        ["ISO 10816-7:2009", "Rotodynamic pumps", "Pump vibration evaluation reference; check applicability and machine category."],
        ["ISO 20816-1", "General machinery", "General measurement and evaluation framework; verify current edition."],
        ["ISO 20816-3", "Industrial machinery", "Use only for machine classes within its stated scope."],
        ["ISO 13373 series", "Vibration condition monitoring", "Measurement, processing and analysis methods."],
        ["ISO 17359", "Condition monitoring programme", "Programme design and implementation principles."],
        ["ISO 13379-1", "Diagnostics", "General diagnostic data interpretation guidance."],
        ["ISO 13381-1", "Prognostics", "Prognostic concepts and methods."],
        ["ISO 21940 series", "Rotor balancing", "Balancing concepts and procedures."],
        ["ISO 2041", "Terminology", "Vibration and shock terminology."],
    ], columns=["Reference", "Subject", "Intended software use"])
    st.dataframe(methods, use_container_width=True, hide_index=True)
    st.caption("This register is a project planning aid, not evidence of conformity. Verify editions, clauses, scope and licensed standards before implementing normative acceptance limits.")

st.divider()
st.caption("PumpCare CMS · V0.1 · Use only for prototype evaluation; validate calculations and measurement chains before field or maintenance decisions.")
