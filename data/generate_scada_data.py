#!/usr/bin/env python3
"""
generate_scada_data.py
----------------------
Generate a synthetic wind turbine SCADA dataset for testing and demonstration.

The synthetic dataset mimics the structure and statistical properties of real
wind turbine SCADA data (format based on: Kaggle "Wind Turbine SCADA Dataset").

Output columns (matching real SCADA format):
    Date/Time                   — 10-minute interval timestamps
    Wind Speed (m/s)            — 10-minute mean wind speed
    Wind Direction (°)          — 10-minute mean wind direction
    LV ActivePower (kW)         — Turbine active power output
    Theoretical_Power_Curve (KWh) — Manufacturer power curve reference

Dataset properties:
    Duration   : 1 full year  (52,560 records × 10-minute intervals)
    Wind regime: Weibull distribution approximating an IEC Class II onshore site
                 with mean wind speed ≈ 7–8 m/s
    Turbine    : Representative 3 MW onshore turbine power curve

NOTE:  This is SYNTHETIC data for demonstration and unit testing only.
       For production analyses, replace T1.csv with real site SCADA data.
       Real data sources: SCADA historian exports, OpenEnergyData, Zenodo datasets.

Usage:
    python data/generate_scada_data.py
    python data/generate_scada_data.py --output data/MyTurbine.csv --seed 99
"""

import sys
import io
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Force UTF-8 stdout on Windows
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except AttributeError:
        pass


# ── Turbine power curve parameters ────────────────────────────────────────────
# Representative 3 MW onshore turbine (approximate)
V_CUT_IN  =  3.0   # m/s   — cut-in wind speed
V_RATED   = 12.0   # m/s   — rated wind speed
V_CUT_OUT = 25.0   # m/s   — cut-out wind speed
P_RATED   = 3000.0 # kW    — rated power

# ── Weibull distribution parameters for wind speed ────────────────────────────
# k=2.5 is representative of many onshore wind sites (IEC Class II)
WEIBULL_K = 2.5
WEIBULL_C = 8.5    # scale parameter [m/s]; gives mean ≈ 7.6 m/s

# ── Dataset duration ──────────────────────────────────────────────────────────
START_DATE  = '2022-01-01 00:00:00'
N_RECORDS   = 365 * 24 * 6        # 52,560 records (1 year at 10-min resolution)
TIME_STEP   = '10min'

# ── Random seed for reproducibility ──────────────────────────────────────────
DEFAULT_SEED = 42


def weibull_wind_speeds(n: int, k: float, c: float, rng: np.random.Generator) -> np.ndarray:
    """
    Generate n wind speeds from a Weibull(k, c) distribution.
    Uses the inverse CDF method: V = c × (-ln(U))^(1/k),  U ~ Uniform(0,1)
    """
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    return c * (-np.log(u)) ** (1.0 / k)


def power_curve(wind_speed: np.ndarray) -> np.ndarray:
    """
    Compute power output from a simplified cubic power curve model.

    P(V):
        0                               if V < V_cut_in  or V > V_cut_out
        P_rated × ((V−V_cut_in) /
                   (V_rated−V_cut_in))^3  if V_cut_in ≤ V < V_rated
        P_rated                         if V_rated ≤ V ≤ V_cut_out

    Returns power in kW.
    """
    V = np.asarray(wind_speed, dtype=float)
    P = np.zeros_like(V)

    # Ramp-up region: cubic relationship
    mask_ramp = (V >= V_CUT_IN) & (V < V_RATED)
    P[mask_ramp] = P_RATED * ((V[mask_ramp] - V_CUT_IN) / (V_RATED - V_CUT_IN)) ** 3

    # Rated region
    mask_rated = (V >= V_RATED) & (V <= V_CUT_OUT)
    P[mask_rated] = P_RATED

    return P


def add_turbine_effects(wind_speeds: np.ndarray, power: np.ndarray,
                        rng: np.random.Generator) -> tuple:
    """
    Add realistic operational effects to a clean wind speed / power dataset:
      - Random 2% downtime (power = 0, wind still measured)
      - Measurement noise on wind speed (± 0.15 m/s std)
      - Power measurement noise (± 5 kW std)
      - Wind direction variability
    """
    ws_noisy   = wind_speeds + rng.normal(0, 0.15, size=len(wind_speeds))
    ws_noisy   = np.maximum(ws_noisy, 0.0)

    pwr_noisy  = power + rng.normal(0, 5.0, size=len(power))
    pwr_noisy  = np.maximum(pwr_noisy, 0.0)

    # Curtailment / downtime periods (2% of records)
    curtail_mask = rng.random(size=len(power)) < 0.02
    pwr_noisy[curtail_mask] = 0.0

    # Wind direction: predominant westerly (270°) with ~60° standard deviation
    wind_dir = (rng.normal(270, 60, size=len(wind_speeds))) % 360

    return ws_noisy, pwr_noisy, wind_dir


def generate_scada_dataset(n_records: int = N_RECORDS,
                           weibull_k: float = WEIBULL_K,
                           weibull_c: float = WEIBULL_C,
                           seed: int = DEFAULT_SEED,
                           start_date: str = START_DATE) -> pd.DataFrame:
    """
    Generate a full synthetic SCADA dataset.

    Parameters
    ----------
    n_records  : int   — Number of 10-minute records
    weibull_k  : float — Weibull shape parameter
    weibull_c  : float — Weibull scale parameter [m/s]
    seed       : int   — Random seed for reproducibility
    start_date : str   — Start timestamp

    Returns
    -------
    pd.DataFrame — Synthetic SCADA dataset
    """
    rng = np.random.default_rng(seed)

    print(f"  Generating {n_records:,} records  "
          f"(Weibull k={weibull_k}, c={weibull_c} m/s, seed={seed}) ...")

    # ── Timestamps ────────────────────────────────────────────────────────────
    timestamps = pd.date_range(start=start_date, periods=n_records, freq=TIME_STEP)

    # ── Wind speeds from Weibull distribution ─────────────────────────────────
    ws_raw = weibull_wind_speeds(n_records, weibull_k, weibull_c, rng)

    # Add a light diurnal cycle (±5% amplitude, peak at 14:00 local time)
    # Convert to numpy arrays explicitly (pandas 2.x datetime accessors return pd.Index)
    hour_of_day     = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    diurnal_factor  = 1.0 + 0.05 * np.sin(2 * np.pi * (hour_of_day - 8) / 24)
    ws_raw          = ws_raw * diurnal_factor

    # Add a light seasonal cycle (±8% amplitude, peak in Jan/Jul depending on hemisphere)
    day_of_year    = timestamps.day_of_year.to_numpy().astype(float)
    seasonal_factor = 1.0 + 0.08 * np.cos(2 * np.pi * day_of_year / 365.25)
    ws_raw          = ws_raw * seasonal_factor

    # Clip to physical range
    ws_raw = np.clip(ws_raw, 0.0, 40.0)

    # ── Theoretical power curve ───────────────────────────────────────────────
    pwr_theoretical = power_curve(ws_raw)

    # ── Add operational effects ───────────────────────────────────────────────
    ws_measured, pwr_measured, wind_dir = add_turbine_effects(ws_raw, pwr_theoretical, rng)

    # ── Assemble DataFrame (matching real SCADA column names) ─────────────────
    df = pd.DataFrame({
        'Date/Time':                       timestamps.strftime('%d %m %Y %H:%M'),
        'Wind Speed (m/s)':                np.round(ws_measured, 3),
        'Wind Direction (°)':              np.round(wind_dir, 1),
        'LV ActivePower (kW)':             np.round(pwr_measured, 3),
        'Theoretical_Power_Curve (KWh)':   np.round(pwr_theoretical, 3),
    })

    # Print summary statistics
    v_mean = ws_measured.mean()
    v_std  = ws_measured.std()
    TI     = v_std / v_mean
    print(f"\n  Dataset statistics:")
    print(f"    Records          : {n_records:,}")
    print(f"    Mean wind speed  : {v_mean:.3f} m/s")
    print(f"    Std wind speed   : {v_std:.3f} m/s")
    print(f"    TI (std/mean)    : {TI:.4f}   <- inter-period variability (not true TI)")
    print(f"    Max wind speed   : {ws_measured.max():.2f} m/s")
    print(f"    Mean power       : {pwr_measured.mean():.1f} kW")
    print(f"    Capacity factor  : {pwr_measured.mean()/P_RATED:.3f}")

    return df


def save_dataset(df: pd.DataFrame, output_path: str) -> None:
    """Save the SCADA DataFrame as a UTF-8 CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n  SCADA dataset saved to: {path}")
    print(f"  ({path.stat().st_size / 1024:.0f} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate synthetic wind turbine SCADA data for testing.',
    )
    parser.add_argument('--output', default='data/T1.csv',
                        help='Output CSV path (default: data/T1.csv)')
    parser.add_argument('--records', type=int, default=N_RECORDS,
                        help=f'Number of records (default: {N_RECORDS} = 1 year at 10 min)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help=f'Random seed (default: {DEFAULT_SEED})')
    parser.add_argument('--weibull-k', type=float, default=WEIBULL_K,
                        help=f'Weibull shape parameter (default: {WEIBULL_K})')
    parser.add_argument('--weibull-c', type=float, default=WEIBULL_C,
                        help=f'Weibull scale [m/s] (default: {WEIBULL_C})')
    args = parser.parse_args()

    print("\n  Synthetic SCADA Data Generator")
    print("  ---------------------------------")

    dataset = generate_scada_dataset(
        n_records  = args.records,
        weibull_k  = args.weibull_k,
        weibull_c  = args.weibull_c,
        seed       = args.seed,
    )
    save_dataset(dataset, args.output)

    print(f"\n  Next steps:")
    print(f"  1. Process SCADA data to generate site JSON:")
    print(f"     python python/input_generator.py --scada {args.output} --site MySite")
    print(f"  2. Edit the generated JSON to set actual turbine/tower dimensions")
    print(f"  3. Run structural analysis:")
    print(f"     python run_analysis.py --input site_input_MySite.json\n")
