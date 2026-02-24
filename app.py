"""
app.py
------
Streamlit web UI for the Wind Turbine Structural Analysis Tool.

Launch:
    streamlit run app.py

Features:
  - Drag-and-drop CSV upload (SCADA data)
  - Auto-fills wind parameters from uploaded data
  - Editable turbine / tower / design input fields
  - One-click structural analysis
  - Inline result plots and summary table
  - Download buttons for all output files
"""

import io
import sys
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

# ── Project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from python.scada_preprocessor import preprocess_scada, compute_wind_statistics
from python.input_validator     import validate_input
from python.structural_calcs    import run_full_analysis
from python.output_generator    import (
    plot_wind_load_profile,
    plot_bending_moment,
    plot_stress_distribution,
    save_results_csv,
)

# ── Suppress noisy loggers in the UI ─────────────────────────────────────────
logging.getLogger('python.structural_calcs').setLevel(logging.WARNING)
logging.getLogger('python.scada_preprocessor').setLevel(logging.WARNING)
logging.getLogger('python.input_validator').setLevel(logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title  = "Wind Turbine Structural Analysis",
    page_icon   = "💨",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #004B8D 0%, #0072CE 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.6rem; }
    .main-header p  { color: #cce4ff; margin: 0.2rem 0 0 0; font-size: 0.9rem; }

    .result-pass {
        background: #e6f9f0; border-left: 5px solid #00884B;
        padding: 1rem 1.5rem; border-radius: 6px; margin: 1rem 0;
    }
    .result-fail {
        background: #fff0f0; border-left: 5px solid #CC0000;
        padding: 1rem 1.5rem; border-radius: 6px; margin: 1rem 0;
    }
    .result-pass h2 { color: #00884B; margin: 0; }
    .result-fail h2 { color: #CC0000; margin: 0; }

    .metric-box {
        background: #f8f9fa; border-radius: 6px;
        padding: 0.8rem; text-align: center;
    }
    .section-header {
        color: #004B8D; font-weight: 600;
        border-bottom: 2px solid #004B8D;
        padding-bottom: 4px; margin: 1.2rem 0 0.8rem 0;
    }
    div[data-testid="stExpander"] { border: 1px solid #dee2e6; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def fig_to_bytes(fig: plt.Figure) -> bytes:
    """Render a Matplotlib figure to PNG bytes for Streamlit display / download."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.read()


def build_input_dict(site_name, v_mean, TI, air_density, terrain,
                     rotor_d, hub_h, rated_thrust,
                     D_out, t_wall, E, f_y, gamma_M) -> dict:
    return {
        "site":    {"name": site_name, "mean_wind_speed": v_mean,
                    "turbulence_intensity": TI, "air_density": air_density,
                    "terrain_category": terrain},
        "turbine": {"rotor_diameter": rotor_d, "hub_height": hub_h,
                    "rated_thrust": rated_thrust},
        "tower":   {"outer_diameter": D_out, "wall_thickness": t_wall,
                    "youngs_modulus": E, "yield_strength": f_y},
        "design":  {"safety_factor": gamma_M},
    }


@st.cache_data(show_spinner=False)
def process_scada(csv_bytes: bytes) -> dict:
    """Load and process uploaded SCADA CSV. Cached so it doesn't re-run on every widget change."""
    df_raw = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    df_clean = preprocess_scada(df_raw)
    stats = compute_wind_statistics(df_clean)
    return stats, df_clean


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
  <h1>💨 Wind Turbine Structural Analysis Tool</h1>
  <p>Internal Design Tools &nbsp;|&nbsp; Structural Engineering &nbsp;|&nbsp; v1.0.0</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — INPUT PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Analysis Parameters")

    # ── Site ──────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Site</p>', unsafe_allow_html=True)
    site_name = st.text_input("Site Name", value="Bangalore_Wind_Site_01")

    st.markdown('<p class="section-header">Wind (auto-filled from CSV)</p>',
                unsafe_allow_html=True)
    v_mean_input    = st.number_input("Mean Wind Speed (m/s)",   min_value=1.0,  max_value=25.0, value=7.6,   step=0.1,  format="%.2f")
    TI_input        = st.number_input("Turbulence Intensity (—)", min_value=0.01, max_value=0.6,  value=0.15,  step=0.01, format="%.3f")
    air_density     = st.number_input("Air Density (kg/m³)",     min_value=0.9,  max_value=1.35, value=1.225, step=0.001,format="%.3f")
    terrain         = st.selectbox("Terrain Category (IEC)",
                                   options=["I", "II", "III", "IV"],
                                   index=1,
                                   help="I=Open/coastal  II=Agricultural  III=Suburban  IV=Urban")

    # ── Turbine ───────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Turbine</p>', unsafe_allow_html=True)
    rotor_d      = st.number_input("Rotor Diameter (m)",       min_value=20.0,  max_value=300.0, value=130.0,     step=1.0)
    hub_h        = st.number_input("Hub Height (m)",           min_value=20.0,  max_value=250.0, value=120.0,     step=1.0)
    rated_thrust = st.number_input("Rated Thrust (kN)",        min_value=10.0,  max_value=10000.0,value=1200.0,   step=10.0,
                                   help="Maximum aerodynamic thrust — from turbine loads report")

    # ── Tower ─────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Tower (Steel CHS)</p>', unsafe_allow_html=True)
    D_out   = st.number_input("Outer Diameter (m)",        min_value=1.0,   max_value=12.0,  value=4.5,   step=0.1,  format="%.2f")
    t_wall  = st.number_input("Wall Thickness (mm)",       min_value=5.0,   max_value=100.0, value=35.0,  step=1.0)
    f_y_MPa = st.number_input("Yield Strength f_y (MPa)",  min_value=100.0, max_value=700.0, value=355.0, step=5.0,
                               help="S355 steel = 355 MPa (EN 10025-2)")

    # ── Design ────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Design</p>', unsafe_allow_html=True)
    gamma_M = st.number_input("Safety Factor γ_M (—)",     min_value=1.0,   max_value=3.0,   value=1.35,  step=0.05, format="%.2f",
                               help="Combined load/resistance factor (IEC 61400-1 DLC 1.x)")

    st.divider()
    run_btn = st.button("▶  Run Analysis", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA — TABS
# ─────────────────────────────────────────────────────────────────────────────

tab_upload, tab_results, tab_plots, tab_json = st.tabs([
    "📂  Upload SCADA Data",
    "📊  Results",
    "📈  Plots",
    "🔧  Input JSON",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — UPLOAD
# ─────────────────────────────────────────────────────────────────────────────

with tab_upload:
    st.markdown("### Upload Your SCADA CSV File")
    st.markdown(
        "Upload a wind turbine SCADA dataset. The tool will extract **mean wind speed** "
        "and **turbulence intensity** and auto-fill the sidebar parameters."
    )

    col_fmt, col_ex = st.columns([1, 1])
    with col_fmt:
        with st.expander("📋 Expected CSV format"):
            st.markdown("""
| Column | Required | Notes |
|--------|----------|-------|
| `Wind Speed (m/s)` | **Yes** | Also accepts: `WindSpeed`, `Wspd`, `WS_ms` |
| `Date/Time` | No | Used for sorting |
| `Wind Direction (°)` | No | Used for wind rose |
| `LV ActivePower (kW)` | No | Used for capacity factor |
| `Theoretical_Power_Curve (KWh)` | No | Reference only |

Only the wind speed column is required. All others are optional.
            """)

    with col_ex:
        with st.expander("💡 No real data? Generate synthetic data"):
            st.code("python data/generate_scada_data.py", language="bash")
            st.caption("Creates `data/T1.csv` — 1 year, 52,560 records")

    uploaded_file = st.file_uploader(
        "Drop your CSV here or click Browse",
        type=["csv"],
        help="SCADA time-series CSV with at minimum a wind speed column",
    )

    if uploaded_file is not None:
        csv_bytes = uploaded_file.read()
        with st.spinner("Processing SCADA data..."):
            try:
                stats, df_clean = process_scada(csv_bytes)
            except KeyError as e:
                st.error(f"Column not found: {e}\n\nCheck the expected format above.")
                st.stop()
            except Exception as e:
                st.error(f"Error processing file: {e}")
                st.stop()

        # ── Auto-fill sidebar wind values ─────────────────────────────────────
        v_mean_input = stats['mean_wind_speed']
        TI_input     = stats['turbulence_intensity']
        st.session_state['scada_stats'] = stats
        st.session_state['scada_df']    = df_clean

        st.success(f"Loaded **{stats['record_count']:,}** valid records  "
                   f"({stats['data_availability']*100:.1f}% availability)")

        # ── Wind statistics summary ────────────────────────────────────────────
        st.markdown("#### Wind Statistics")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mean Wind Speed",     f"{stats['mean_wind_speed']:.2f} m/s")
        c2.metric("Std Dev",             f"{stats['std_wind_speed']:.2f} m/s")
        c3.metric("TI (std/mean)",       f"{stats['turbulence_intensity']:.4f}")
        c4.metric("Max Wind Speed",      f"{stats['max_wind_speed']:.1f} m/s")
        c5.metric("Capacity Factor",
                  f"{stats['capacity_factor']:.3f}" if stats['capacity_factor'] else "N/A")

        if stats['weibull_k']:
            st.caption(
                f"Weibull fit:  k = {stats['weibull_k']:.2f},  "
                f"c = {stats['weibull_c']:.2f} m/s  |  "
                f"Dominant direction: {stats['wind_direction_dominant']}°"
                if stats['wind_direction_dominant'] else
                f"Weibull fit:  k = {stats['weibull_k']:.2f},  c = {stats['weibull_c']:.2f} m/s"
            )

        # ── Warning about TI proxy ─────────────────────────────────────────────
        if stats['turbulence_intensity'] > 0.25:
            st.warning(
                f"TI = {stats['turbulence_intensity']:.3f} reflects **inter-period wind variability** "
                f"from 10-min means, not true turbulence intensity.  "
                f"For structural design, use a site-measured met-mast TI (typically 0.08–0.18)."
            )

        # ── Auto-update sidebar fields ─────────────────────────────────────────
        st.info(
            f"Sidebar updated:  Mean Wind Speed → **{stats['mean_wind_speed']:.2f} m/s**,  "
            f"TI → **{stats['turbulence_intensity']:.4f}**  \n"
            f"Review and adjust turbine / tower parameters before running."
        )

        # ── Data preview ──────────────────────────────────────────────────────
        with st.expander("🔍 Data preview (first 20 rows)"):
            st.dataframe(df_clean.head(20), use_container_width=True)

        # ── Wind speed histogram ───────────────────────────────────────────────
        with st.expander("📊 Wind speed distribution"):
            fig_hist, ax = plt.subplots(figsize=(8, 3.5))
            ax.hist(df_clean['wind_speed'].dropna(), bins=50,
                    color='#004B8D', edgecolor='white', alpha=0.85)
            ax.axvline(stats['mean_wind_speed'], color='#E87722', lw=2,
                       label=f"Mean = {stats['mean_wind_speed']:.2f} m/s")
            ax.set_xlabel("Wind Speed (m/s)")
            ax.set_ylabel("Record Count")
            ax.set_title("Wind Speed Distribution from SCADA Data")
            ax.legend()
            ax.grid(True, alpha=0.4)
            fig_hist.tight_layout()
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)
    else:
        st.info("Upload a CSV file above, or proceed directly with the sidebar parameters.")


# ─────────────────────────────────────────────────────────────────────────────
# RUN ANALYSIS (triggered by sidebar button)
# ─────────────────────────────────────────────────────────────────────────────

if run_btn:
    # Build input dict from current sidebar values
    # (v_mean_input / TI_input may have been updated by SCADA upload above)
    scada_stats = st.session_state.get('scada_stats', {})
    v_mean_use  = scada_stats.get('mean_wind_speed', v_mean_input)
    TI_use      = scada_stats.get('turbulence_intensity', TI_input)

    data = build_input_dict(
        site_name, v_mean_use, TI_use, air_density, terrain,
        rotor_d, hub_h, rated_thrust * 1e3,          # kN → N
        D_out, t_wall / 1e3,                          # mm → m
        210e9, f_y_MPa * 1e6,                         # MPa → Pa
        gamma_M,
    )

    # ── Validate ──────────────────────────────────────────────────────────────
    is_valid, errors, warnings = validate_input(data)
    for w in warnings:
        st.warning(w)
    if not is_valid:
        with tab_results:
            st.error("**Input validation failed.** Fix the following errors:")
            for e in errors:
                st.markdown(f"- {e}")
        st.stop()

    # ── Run structural analysis ────────────────────────────────────────────────
    with st.spinner("Running structural analysis..."):
        results = run_full_analysis(
            data['site'], data['turbine'], data['tower'], data['design']
        )

    # ── Generate plots (in-memory, no disk write needed) ──────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        plot_wind_load_profile(results, tmpdir)
        plot_bending_moment(results, tmpdir)
        plot_stress_distribution(results, tmpdir)
        save_results_csv(results, tmpdir)

        png_wind   = open(f"{tmpdir}/wind_load_profile.png",           'rb').read()
        png_bm     = open(f"{tmpdir}/bending_moment_distribution.png", 'rb').read()
        png_stress = open(f"{tmpdir}/stress_distribution.png",         'rb').read()
        csv_bytes_out = open(f"{tmpdir}/results_summary.csv",          'rb').read()

    # Store in session state so tabs can access them
    st.session_state['results']    = results
    st.session_state['png_wind']   = png_wind
    st.session_state['png_bm']     = png_bm
    st.session_state['png_stress'] = png_stress
    st.session_state['csv_out']    = csv_bytes_out
    st.session_state['data']       = data
    st.session_state['ran']        = True

    st.success("Analysis complete — see Results and Plots tabs.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — RESULTS
# ─────────────────────────────────────────────────────────────────────────────

with tab_results:
    if not st.session_state.get('ran'):
        st.info("Upload a CSV (or use default parameters) and click **▶ Run Analysis** in the sidebar.")
    else:
        results = st.session_state['results']
        status  = results['design_status']
        util    = results['utilization_ratio']

        # ── Design status banner ───────────────────────────────────────────────
        if status == 'PASS':
            st.markdown(f"""
<div class="result-pass">
  <h2>✅  DESIGN STATUS : PASS</h2>
  <p>Utilisation ratio U = <strong>{util:.4f}</strong> &nbsp;≤&nbsp; 1.0 &nbsp;—&nbsp;
     Section adequate under design loading.</p>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-fail">
  <h2>❌  DESIGN STATUS : FAIL</h2>
  <p>Utilisation ratio U = <strong>{util:.4f}</strong> &nbsp;&gt;&nbsp; 1.0 &nbsp;—&nbsp;
     Section overstressed. Redesign required.</p>
  <p><strong>Recommended actions:</strong>
     increase wall thickness (current {results['wall_thickness']*1000:.0f} mm),
     increase outer diameter (current {results['outer_diameter']:.2f} m),
     or verify rated thrust input ({results['design_thrust']/1e3:.0f} kN).</p>
</div>""", unsafe_allow_html=True)

        # ── Key metrics ────────────────────────────────────────────────────────
        st.markdown("#### Key Metrics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Base Bending Moment",  f"{results['tower_base_bending_moment']/1e6:.3f} MNm")
        c2.metric("Bending Stress σ_b",   f"{results['bending_stress']/1e6:.2f} MPa")
        c3.metric("Axial Stress σ_a",     f"{results['axial_stress']/1e6:.2f} MPa")
        c4.metric("Combined Stress σ_c",  f"{results['combined_stress']/1e6:.2f} MPa",
                  delta=f"U = {util:.3f}",
                  delta_color="normal" if status == 'PASS' else "inverse")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Design Strength f_d",  f"{results['design_strength']/1e6:.2f} MPa",
                  help="f_y / γ_M")
        c6.metric("Tower Self-Weight",    f"{results['tower_self_weight']/1e3:.1f} kN")
        c7.metric("Design Thrust",        f"{results['design_thrust']/1e3:.0f} kN")
        c8.metric("Op. Thrust (mean V)",  f"{results['operating_thrust_mean_speed']/1e3:.1f} kN",
                  help="Thrust at mean wind speed (Ct=0.8). Design uses rated thrust.")

        # ── Full results table ─────────────────────────────────────────────────
        st.markdown("#### Full Results Table")
        rows = {
            "Site Name":               results['site_name'],
            "Mean Wind Speed (m/s)":   f"{results['mean_wind_speed']:.3f}",
            "Turbulence Intensity":    f"{results['turbulence_intensity']:.4f}",
            "Terrain Category":        results['terrain_category'],
            "Rotor Diameter (m)":      f"{results['rotor_diameter']:.1f}",
            "Hub Height (m)":          f"{results['hub_height']:.1f}",
            "Outer Diameter (m)":      f"{results['outer_diameter']:.3f}",
            "Wall Thickness (mm)":     f"{results['wall_thickness']*1000:.1f}",
            "Cross-Section Area (m²)": f"{results['cross_section_area']:.5f}",
            "Section Modulus Z (m³)":  f"{results['section_modulus']:.5f}",
            "Tower Self-Weight (kN)":  f"{results['tower_self_weight']/1e3:.1f}",
            "Base Bending Moment (MNm)":f"{results['tower_base_bending_moment']/1e6:.4f}",
            "Bending Stress (MPa)":    f"{results['bending_stress']/1e6:.2f}",
            "Axial Stress (MPa)":      f"{results['axial_stress']/1e6:.2f}",
            "Combined Stress (MPa)":   f"{results['combined_stress']/1e6:.2f}",
            "Design Strength f_d (MPa)":f"{results['design_strength']/1e6:.2f}",
            "Safety Factor γ_M":       f"{results['safety_factor']:.3f}",
            "Utilisation Ratio U":     f"{results['utilization_ratio']:.4f}",
            "Design Status":           status,
        }
        df_res = pd.DataFrame(rows.items(), columns=["Parameter", "Value"])
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        # ── Download buttons ───────────────────────────────────────────────────
        st.markdown("#### Download Results")
        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button("⬇ Wind Load Plot",    data=st.session_state['png_wind'],
                             file_name="wind_load_profile.png",          mime="image/png")
        dl2.download_button("⬇ Bending Moment Plot", data=st.session_state['png_bm'],
                             file_name="bending_moment_distribution.png", mime="image/png")
        dl3.download_button("⬇ Stress Plot",       data=st.session_state['png_stress'],
                             file_name="stress_distribution.png",         mime="image/png")
        dl4.download_button("⬇ Results CSV",       data=st.session_state['csv_out'],
                             file_name="results_summary.csv",             mime="text/csv")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — PLOTS
# ─────────────────────────────────────────────────────────────────────────────

with tab_plots:
    if not st.session_state.get('ran'):
        st.info("Run the analysis first to see engineering plots.")
    else:
        st.markdown("#### Engineering Plots")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(st.session_state['png_wind'],   caption="Wind Load Profile",
                     use_container_width=True)
        with col2:
            st.image(st.session_state['png_bm'],     caption="Bending Moment Distribution",
                     use_container_width=True)
        with col3:
            st.image(st.session_state['png_stress'], caption="Stress Distribution",
                     use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — INPUT JSON
# ─────────────────────────────────────────────────────────────────────────────

with tab_json:
    st.markdown("#### Generated Input JSON")
    st.caption("This is the exact input passed to the analysis engine. "
               "Download it to rerun via CLI: `python run_analysis.py --input site_input.json`")

    if st.session_state.get('data'):
        json_str = json.dumps(st.session_state['data'], indent=2)
    else:
        # Show example before first run
        example_path = Path(__file__).parent / "site_input.json"
        with open(example_path, "r") as f:
            json_str = f.read()

    st.code(json_str, language="json")
    st.download_button(
        "⬇ Download site_input.json",
        data=json_str.encode(),
        file_name="site_input.json",
        mime="application/json",
    )
