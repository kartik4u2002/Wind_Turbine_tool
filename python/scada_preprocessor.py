"""
scada_preprocessor.py
---------------------
Load, validate, and process wind turbine SCADA time-series data.

Expected CSV format (based on Kaggle Wind Turbine SCADA Dataset):
    Date/Time                — ISO-8601 or common datetime string
    Wind Speed (m/s)         — 10-minute mean wind speed
    Wind Direction (°)       — 10-minute mean wind direction
    LV ActivePower (kW)      — Measured active power output
    Theoretical_Power_Curve  — Theoretical power from manufacturer curve [kWh]

Derived quantities:
    mean_wind_speed          — Arithmetic mean of all valid 10-min wind speed values
    std_wind_speed           — Standard deviation of wind speed (inter-period variability)
    turbulence_intensity     — std_wind_speed / mean_wind_speed
                               NOTE: This uses inter-period variability as a proxy for TI.
                               True turbulence intensity requires sub-10-min data.
                               For structural design use site-measured met-mast TI values.
    max_wind_speed           — Maximum recorded wind speed [m/s]
    wind_direction_dominant  — Most frequent wind direction sector [°]
    capacity_factor          — Mean power / rated power (estimated from power curve peak)
    data_availability        — Fraction of non-NaN records

Usage:
    from python.scada_preprocessor import load_and_process_scada
    stats = load_and_process_scada("data/T1.csv")
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Accepted column name aliases (handles slight naming variations in real datasets)
COLUMN_ALIASES: Dict[str, list] = {
    'datetime':         ['Date/Time', 'Datetime', 'timestamp', 'Time', 'date_time'],
    'wind_speed':       ['Wind Speed (m/s)', 'WindSpeed', 'wind_speed', 'Wspd', 'WS_ms'],
    'wind_direction':   ['Wind Direction (°)', 'WindDirection', 'wind_dir', 'Wdir', 'WD_deg'],
    'active_power':     ['LV ActivePower (kW)', 'ActivePower', 'active_power', 'P_kW'],
    'theoretical_power':['Theoretical_Power_Curve (KWh)', 'Theoretical_Power_Curve',
                         'Power_Curve', 'theoretical_power'],
}


def _resolve_column_names(df: pd.DataFrame) -> dict:
    """
    Map expected logical column names to actual column names found in the DataFrame.

    Returns dict: {logical_name: actual_column_name}
    Raises KeyError with helpful message if a required column cannot be found.
    """
    mapping = {}
    for logical, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            if alias in df.columns:
                found = alias
                break
        if found is None and logical in ('wind_speed',):
            # wind_speed is mandatory; others are optional
            raise KeyError(
                f"Required column 'wind_speed' not found in CSV.\n"
                f"Expected one of: {aliases}\n"
                f"Columns found: {list(df.columns)}\n"
                f"Check your CSV file and update COLUMN_ALIASES if needed."
            )
        mapping[logical] = found   # may be None for optional columns
    return mapping


def load_scada_csv(filepath: str) -> pd.DataFrame:
    """
    Load a SCADA CSV file into a DataFrame with basic format validation.

    Parameters
    ----------
    filepath : str — Path to the SCADA CSV file

    Returns
    -------
    pd.DataFrame — Raw, unprocessed data
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"SCADA data file not found: '{filepath}'\n"
            f"Generate synthetic data first:  python data/generate_scada_data.py"
        )
    if path.suffix.lower() != '.csv':
        raise ValueError(f"Expected a .csv file, received: '{path.suffix}'")

    logger.info("Loading SCADA data from: %s", filepath)
    df = pd.read_csv(filepath, low_memory=False)
    logger.info("Raw data shape: %d rows × %d columns", *df.shape)
    return df


def preprocess_scada(df: pd.DataFrame, wind_speed_col: str = None) -> pd.DataFrame:
    """
    Clean and prepare SCADA data for statistical analysis.

    Cleaning steps:
      1. Resolve column name aliases
      2. Parse datetime index
      3. Remove rows with negative or physically impossible wind speeds (> 50 m/s)
      4. Remove rows with negative power (sensor faults)
      5. Remove rows with NaN wind speed
      6. Sort by datetime

    Parameters
    ----------
    df             : pd.DataFrame — Raw SCADA data
    wind_speed_col : str          — Override for wind speed column name

    Returns
    -------
    pd.DataFrame — Cleaned data with standardised column names
    """
    col_map = _resolve_column_names(df)
    ws_col  = wind_speed_col or col_map['wind_speed']

    df = df.copy()
    initial_rows = len(df)

    # ── Convert wind speed to numeric (handle any string artefacts) ───────────
    df[ws_col] = pd.to_numeric(df[ws_col], errors='coerce')

    # ── Parse datetime ────────────────────────────────────────────────────────
    dt_col = col_map.get('datetime')
    if dt_col and dt_col in df.columns:
        df[dt_col] = pd.to_datetime(df[dt_col], errors='coerce')
        df = df.set_index(dt_col).sort_index()

    # ── Remove physically invalid wind speed records ─────────────────────────
    mask_valid = (
        df[ws_col].notna() &
        (df[ws_col] >= 0.0) &
        (df[ws_col] <= 50.0)
    )
    n_dropped = (~mask_valid).sum()
    df = df[mask_valid]

    if n_dropped > 0:
        logger.warning(
            "Removed %d records with invalid wind speed (NaN, negative, or > 50 m/s). "
            "Rows remaining: %d / %d (%.1f%% data availability).",
            n_dropped, len(df), initial_rows, 100 * len(df) / initial_rows,
        )

    # ── Standardise column names for downstream use ───────────────────────────
    # Build rename map for columns not yet created in-place
    rename_map = {
        ws_col: 'wind_speed',
    }
    if col_map.get('wind_direction') and col_map['wind_direction'] in df.columns:
        rename_map[col_map['wind_direction']] = 'wind_direction'
    if col_map.get('theoretical_power') and col_map['theoretical_power'] in df.columns:
        rename_map[col_map['theoretical_power']] = 'theoretical_power'

    df = df.rename(columns=rename_map)

    # Handle active_power AFTER rename to avoid duplicate column name in pandas 2.x
    ap_orig = col_map.get('active_power')
    if ap_orig and ap_orig in df.columns:
        df['active_power'] = pd.to_numeric(df[ap_orig], errors='coerce')
        df.loc[df['active_power'] < 0, 'active_power'] = np.nan
        if ap_orig != 'active_power':
            df = df.drop(columns=[ap_orig])

    logger.info("Preprocessed data: %d valid records (%.1f%% availability)",
                len(df), 100 * len(df) / initial_rows)
    return df


def compute_wind_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute site wind statistics from preprocessed SCADA data.

    Returns
    -------
    dict with:
        mean_wind_speed          [m/s]
        std_wind_speed           [m/s]
        turbulence_intensity     [-]   (std / mean — see module note on TI proxy)
        max_wind_speed           [m/s]
        percentile_50            [m/s] — median
        percentile_90            [m/s] — 90th percentile (high-wind events)
        wind_direction_dominant  [°]   — most frequent direction sector
        capacity_factor          [-]   — mean power fraction (if power data available)
        data_availability        [-]   — fraction of valid records to total records
        record_count             [-]   — number of valid records
        weibull_k                [-]   — estimated Weibull shape parameter
        weibull_c                [m/s] — estimated Weibull scale parameter
    """
    ws = df['wind_speed'].dropna()

    if len(ws) == 0:
        raise ValueError("No valid wind speed data found after preprocessing.")

    mean_ws = float(ws.mean())
    std_ws  = float(ws.std(ddof=1))
    TI      = std_ws / mean_ws if mean_ws > 0 else 0.0

    # ── Wind rose: dominant direction ─────────────────────────────────────────
    dominant_direction = None
    if 'wind_direction' in df.columns:
        wd = df['wind_direction'].dropna()
        if len(wd) > 0:
            # Bin into 16 compass sectors of 22.5°
            sectors    = (wd / 22.5).round() % 16
            dominant_i = int(sectors.value_counts().idxmax())
            dominant_direction = round(dominant_i * 22.5, 1)

    # ── Capacity factor from power data ───────────────────────────────────────
    capacity_factor = None
    if 'active_power' in df.columns:
        pwr = df['active_power'].dropna()
        # Use float() to ensure scalar comparison (pandas 2.x may return Series)
        if len(pwr) > 0 and float(pwr.max()) > 0:
            capacity_factor = float(pwr.mean() / pwr.max())

    # ── Weibull parameter estimation (method of moments) ──────────────────────
    # Shape k estimated from ratio of mean^2 / variance using Gamma function
    # Iterative solution is replaced here by the common approximation:
    # k ≈ (σ / μ)^(-1.086)   (Justus approximation, IEC 61400-1 Annex D)
    if TI > 0:
        k_weibull = (std_ws / mean_ws) ** (-1.086)
        c_weibull = mean_ws / _gamma_approx(1.0 + 1.0 / k_weibull)
    else:
        k_weibull, c_weibull = None, None

    stats = {
        'mean_wind_speed':         round(mean_ws, 3),
        'std_wind_speed':          round(std_ws, 3),
        'turbulence_intensity':    round(TI, 4),
        'max_wind_speed':          round(float(ws.max()), 2),
        'percentile_50':           round(float(ws.quantile(0.50)), 2),
        'percentile_90':           round(float(ws.quantile(0.90)), 2),
        'wind_direction_dominant': dominant_direction,
        'capacity_factor':         round(capacity_factor, 3) if capacity_factor else None,
        'data_availability':       round(len(ws) / max(len(df), 1), 4),
        'record_count':            int(len(ws)),
        'weibull_k':               round(k_weibull, 3) if k_weibull else None,
        'weibull_c':               round(c_weibull, 3) if c_weibull else None,
    }

    logger.info(
        "Wind statistics: V_mean=%.2f m/s, σ=%.2f m/s, TI=%.3f, V_max=%.1f m/s, "
        "Weibull k=%.2f, c=%.2f m/s",
        mean_ws, std_ws, TI, float(ws.max()),
        k_weibull or 0, c_weibull or 0,
    )
    return stats


def _gamma_approx(x: float) -> float:
    """
    Lanczos approximation of the Gamma function Γ(x) for x > 0.
    Used for Weibull parameter estimation (avoids scipy dependency).
    """
    import math
    return math.gamma(x)


def load_and_process_scada(filepath: str) -> Dict[str, Any]:
    """
    Convenience wrapper: load → preprocess → compute statistics.

    Parameters
    ----------
    filepath : str — Path to SCADA CSV file

    Returns
    -------
    dict — wind statistics (see compute_wind_statistics)
    """
    df    = load_scada_csv(filepath)
    df_pp = preprocess_scada(df)
    stats = compute_wind_statistics(df_pp)
    return stats
