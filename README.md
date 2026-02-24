# Wind Turbine Structural Analysis Tool

**Internal Design Tools | Structural Engineering**
*Preliminary tower & foundation checks for wind turbine sites*

---

## Overview

This tool performs **site-specific wind load calculations** and **preliminary structural integrity checks** for wind turbine towers. It is designed for structural engineers who need a fast, reproducible, and well-documented first-pass assessment before committing to full finite-element analysis.

The tool uses **real SCADA wind data** to derive site-specific wind conditions, and applies simplified but realistic engineering models to check whether a proposed tower cross-section meets its design limit state under the rated aerodynamic thrust load.

**Technology stack:**

| Layer | Technology | Role |
|-------|------------|------|
| Engineering logic | Python (NumPy) / MATLAB | Wind loads, structural checks |
| Data pipeline | Python (Pandas) | SCADA preprocessing, input generation |
| Visualisation | Matplotlib / MATLAB plots | Engineering plots |
| Interface | CLI (`run_analysis.py`) | Single-command analysis run |
| Testing | pytest | Unit tests for all critical calculations |

---

## Engineering Theory

### 1. Wind Speed Profile

Wind speed varies with height according to the **IEC 61400-1 power law**:

```
V(z) = V_hub × (z / H_hub)^α
```

| Terrain Category | Description | α (exponent) |
|-----------------|-------------|--------------|
| I | Open sea, coast | 0.10 |
| II | Agricultural land | 0.15 |
| III | Suburban, forest | 0.20 |
| IV | Urban | 0.30 |

### 2. Dynamic Wind Pressure

```
q(z) = 0.5 × ρ × V(z)²
```

where `ρ` is air density (typically 1.225 kg/m³ at sea level, 15°C).

### 3. Tower Aerodynamic Loading

**Rotor thrust** (point load at hub height):

```
F_thrust = rated_thrust  [from input — design/maximum load]
```

The tool also calculates the **operating thrust** at mean wind speed for reference:

```
F_operating = 0.5 × Ct × ρ × A_rotor × V_mean²
```

where `Ct ≈ 0.8` is a simplified below-rated thrust coefficient.

**Tower shell wind drag** (distributed load, analytical integration):

```
M_drag_base = Cd × D × 0.5ρ × V_hub² × H² / (2α + 2)
```

`Cd = 0.7` for smooth cylinders (ESDU 81017). Tower drag is typically < 1% of thrust moment.

**Total base bending moment:**

```
M_base = F_thrust × H_hub + M_drag
```

### 4. Tower Cross-Section (Circular Hollow Section)

For a CHS with outer diameter D and wall thickness t:

```
d = D - 2t                        (inner diameter)
A = π/4 × (D² - d²)              (cross-sectional area)
I = π/64 × (D⁴ - d⁴)            (second moment of area)
Z = I / (D/2)                     (elastic section modulus)
```

### 5. Stress Calculation (Cantilever Model)

The tower is modelled as a **vertical cantilever beam** fixed at the base.

**Bending stress** (extreme fibre at base):
```
σ_b = M_base / Z
```

**Axial compressive stress** (tower self-weight):
```
σ_a = W_tower / A
W_tower = ρ_steel × A × H × g   (uniform section, ρ_steel = 7850 kg/m³)
```

**Combined stress** (conservative superposition):
```
σ_c = σ_b + σ_a
```

### 6. Utilisation Check

```
f_d = f_y / γ_M           (design strength)
U   = σ_c / f_d            (utilisation ratio)

PASS  if U ≤ 1.0
FAIL  if U > 1.0
```

`γ_M = 1.35` (combined load and resistance factor, representative of IEC 61400-1 DLC 1.x).

---

## SCADA Dataset Usage

### Purpose

SCADA (Supervisory Control and Data Acquisition) data from operating turbines is used to derive **site-specific wind conditions** — specifically mean wind speed and turbulence intensity — for input to the structural analysis.

### Dataset Format

```
Date/Time                    — ISO timestamp (10-minute intervals)
Wind Speed (m/s)             — 10-minute mean wind speed
Wind Direction (°)           — 10-minute mean direction
LV ActivePower (kW)          — Measured active power output
Theoretical_Power_Curve (KWh) — Manufacturer power curve reference
```

This format is compatible with the [Kaggle Wind Turbine SCADA Dataset](https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset).

### Processing Steps

1. **Load** CSV into Pandas DataFrame
2. **Clean** — remove NaN, negative values, physically impossible speeds (> 50 m/s)
3. **Compute**:
   - `V_mean = mean(wind_speed)` — site mean wind speed [m/s]
   - `σ_V    = std(wind_speed)`  — standard deviation [m/s]
   - `TI     = σ_V / V_mean`    — turbulence intensity proxy [-]
4. **Generate** `site_input.json` with SCADA-derived values

> **Important note on TI:** The TI computed from 10-minute SCADA means represents *inter-period wind variability*, not true short-term turbulence intensity. True TI requires sub-10-minute raw data (typically from a met mast IEC 61400-12-1). For structural design, use a met-mast-measured TI (typically 0.08–0.18 for most onshore sites).

### What SCADA Provides vs. What Is Assumed

| Parameter | Source |
|-----------|--------|
| `mean_wind_speed` | ← SCADA data |
| `turbulence_intensity` | ← SCADA data (proxy; verify with met mast) |
| `air_density` | Assumed standard value; adjust for altitude/temperature |
| `terrain_category` | Assumed from site description |
| `rotor_diameter`, `hub_height` | Turbine specification sheet |
| `rated_thrust` | Turbine loads report |
| `outer_diameter`, `wall_thickness` | Tower design drawings |
| `yield_strength`, `youngs_modulus` | Material certificate (EN 10025 S355) |

---

## Installation

```bash
# Clone / copy the repository
cd wind-turbine-structural-tool

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.9+, NumPy, Pandas, Matplotlib, pytest

---

## Quick Start

### Option A — Run with example input (fastest)

```bash
python run_analysis.py --input site_input.json
```

### Option B — Generate input from SCADA data

```bash
# Step 1: Generate synthetic SCADA dataset (or use real data)
python data/generate_scada_data.py

# Step 2: Process SCADA data → site JSON
python python/input_generator.py --scada data/T1.csv --site Bangalore_Site_01

# Step 3: Edit the generated JSON to set actual turbine/tower dimensions
#         (open site_input_Bangalore_Site_01.json in your editor)

# Step 4: Run structural analysis
python run_analysis.py --input site_input_Bangalore_Site_01.json
```

### MATLAB (optional, requires MATLAB R2020b+)

```matlab
% From MATLAB command window, with project root on path:
addpath('matlab/')
run_matlab_analysis('site_input.json', 'output/')
```

---

## Command-Line Interface

```
Usage: python run_analysis.py --input FILE [--output-dir DIR] [--verbose]

Arguments:
  --input FILE       Path to site_input.json (required)
  --output-dir DIR   Directory for outputs (default: output/)
  --verbose          Enable DEBUG logging to console
  --version          Show tool version

Exit codes:
  0 — Analysis complete, PASS
  1 — Analysis complete, FAIL (section overstressed)
  2 — Input validation error (fix JSON and rerun)
  3 — Internal error (see run_log.txt)
```

---

## Input File Reference (`site_input.json`)

```json
{
  "site": {
    "name":                 "Bangalore_Wind_Site_01",
    "mean_wind_speed":      7.6,      // [m/s]    — from SCADA or met mast
    "turbulence_intensity": 0.15,     // [—]      — IEC class B: 0.14–0.18
    "air_density":          1.225,    // [kg/m³]  — sea level; reduce for altitude
    "terrain_category":     "II"      // [—]      — I/II/III/IV (IEC 61400-1)
  },
  "turbine": {
    "rotor_diameter":  130,           // [m]      — from turbine spec sheet
    "hub_height":      120,           // [m]      — from turbine spec sheet
    "rated_thrust":    1200000        // [N]      — from turbine loads report
  },
  "tower": {
    "outer_diameter":  4.5,           // [m]      — base section
    "wall_thickness":  0.035,         // [m]      — 35 mm
    "youngs_modulus":  210e9,         // [Pa]     — structural steel, EN 10025
    "yield_strength":  355e6          // [Pa]     — S355 steel
  },
  "design": {
    "safety_factor":   1.35           // [—]      — combined load/resistance factor
  }
}
```

---

## Output Files

All outputs are written to `output/` (or the directory specified by `--output-dir`).

| File | Description |
|------|-------------|
| `wind_load_profile.png` | Wind speed V(z) and dynamic pressure q(z) vs height |
| `bending_moment_distribution.png` | Bending moment diagram along tower height |
| `stress_distribution.png` | σ_b, σ_a, σ_c vs height with design limit |
| `results_summary.csv` | All key results in tabular form (for Excel/reports) |
| `run_log.txt` | Append-mode log of all analysis runs (traceability) |

### Console Summary Format

```
════════════════════════════════════════════════════════════════════════
  WIND TURBINE STRUCTURAL ANALYSIS  —  Bangalore_Wind_Site_01
════════════════════════════════════════════════════════════════════════

  ◆ SITE CONDITIONS
  ──────────────────────────────────────────────────────────────────────
  Mean Wind Speed ................. 7.60  m/s
  Turbulence Intensity ............ 0.1500  —
  Air Density ..................... 1.225  kg/m³
  Terrain Category ................ II  (IEC)

  ◆ STRUCTURAL ANALYSIS RESULTS
  ──────────────────────────────────────────────────────────────────────
  Design (Rated) Thrust ........... 1200.0  kN
  Tower Base Bending Moment ....... 144.699  MNm
  Maximum Bending Stress .......... 266.08  MPa
  Axial Compressive Stress ........ 9.24  MPa
  Combined Stress σ_c ............. 275.32  MPa

  ◆ DESIGN CHECK  (f_d = f_y / γ_M)
  ──────────────────────────────────────────────────────────────────────
  Safety Factor γ_M ............... 1.350  —
  Design Strength f_d ............. 263.00  MPa
  Utilisation Ratio U ............. 1.0469  —

  ✘  DESIGN STATUS : FAIL  — Section overstressed. Review required.
```

### Interpreting FAIL Results

A FAIL result means the combined stress exceeds the design limit state. Recommended actions:

1. **Increase wall thickness** — larger Z reduces bending stress
2. **Increase outer diameter** — improves both Z (bending) and A (axial) significantly
3. **Verify rated thrust** — confirm the input represents the correct design load case
4. **Apply lower safety factor** — only if full probabilistic analysis justifies it
5. **Use actual tower taper** — uniform section is conservative; tapered tower is lighter

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=python --cov-report=term-missing

# Run only structural calculation tests
pytest tests/test_structural_calcs.py -v

# Run a specific test
pytest tests/test_structural_calcs.py::TestUtilizationCheck::test_pass_when_stress_below_design_limit -v
```

---

## Project Structure

```
wind-turbine-structural-tool/
├── run_analysis.py              ← Main CLI entry point
├── site_input.json              ← Example input (edit for your site)
├── requirements.txt
├── README.md
├── .gitignore
│
├── python/                      ← Python engineering modules
│   ├── structural_calcs.py      ← Wind loads & structural calculations
│   ├── scada_preprocessor.py   ← SCADA data loading & statistics
│   ├── input_generator.py      ← SCADA → site_input.json
│   ├── input_validator.py      ← Input validation
│   └── output_generator.py     ← Plots, CSV, console summary
│
├── matlab/                      ← MATLAB reference implementation
│   ├── run_matlab_analysis.m    ← Main MATLAB script
│   ├── wind_load_calc.m         ← Wind profile and moments
│   ├── structural_check.m       ← Section properties and stresses
│   └── plot_results.m           ← MATLAB plotting functions
│
├── data/
│   └── generate_scada_data.py  ← Synthetic SCADA data generator
│
├── tests/                       ← pytest unit tests
│   ├── test_structural_calcs.py
│   ├── test_input_validator.py
│   └── test_scada_preprocessor.py
│
└── output/                      ← Generated outputs (gitignored)
    ├── wind_load_profile.png
    ├── bending_moment_distribution.png
    ├── stress_distribution.png
    ├── results_summary.csv
    └── run_log.txt
```

---

## Assumptions & Limitations

| Assumption | Impact | Mitigation |
|------------|--------|------------|
| Uniform tower cross-section | Slightly overestimates base stress (conservative) | Use tapered section for detailed design |
| Static analysis — no dynamic amplification | May underestimate fatigue and resonance effects | Apply dynamic amplification factor for full analysis |
| Single load case (rated thrust) | Does not cover all IEC DLCs (1.1, 1.3, 6.1, etc.) | Run all DLCs per IEC 61400-1 for certification |
| Elastic stress check only | No shell buckling, weld, or fatigue check | EN 1993-1-6 shell buckling check recommended |
| Axial = tower self-weight only | Nacelle/rotor weight excluded | Add top-mass contribution if known |
| TI from 10-min SCADA means | Overestimates true turbulence intensity | Replace with met-mast IEC 61400-12-1 measurement |
| Ct = 0.8 for operating thrust | Approximate; varies with wind speed | Use manufacturer Ct curve for accurate loads |

---

## Engineering Standards Referenced

| Standard | Scope |
|----------|-------|
| IEC 61400-1 Ed. 4 | Wind turbine design requirements |
| EN 1993-1-1 | Eurocode 3 — Steel structures (elastic checks) |
| EN 10025-2 | Structural steel material specification (S355) |
| DNV-ST-0126 | Support structures for wind turbines (conceptual) |
| ESDU 81017 | Drag coefficients for cylindrical sections |

---

## Development & Contributing

```bash
# Run tests before committing
pytest tests/ -v

# Check code with flake8 (optional)
pip install flake8
flake8 python/ run_analysis.py --max-line-length 100
```

---

*This tool is an internal design aid for preliminary feasibility studies only. It does not constitute a structural certificate and is not a substitute for full IEC 61400-1 compliant design analysis.*


Deployment Link-> https://windturbinetool-za2qznfrhykvqgk3zku9id.streamlit.app/
