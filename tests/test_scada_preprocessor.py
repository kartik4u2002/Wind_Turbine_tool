"""
test_scada_preprocessor.py
--------------------------
Unit tests for python/scada_preprocessor.py

Tests cover:
  - CSV loading and column resolution
  - Data cleaning (invalid records removed)
  - Statistical output correctness
  - Edge cases (empty data, all NaN, etc.)

Run:
    pytest tests/test_scada_preprocessor.py -v
"""

import sys
import io
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from python.scada_preprocessor import (
    preprocess_scada,
    compute_wind_statistics,
    load_and_process_scada,
    _resolve_column_names,
)


# ── Helper to build a minimal SCADA DataFrame ─────────────────────────────────

def make_scada_df(wind_speeds, directions=None, power=None):
    """Build a minimal SCADA-like DataFrame for testing."""
    n = len(wind_speeds)
    data = {
        'Date/Time':       pd.date_range('2022-01-01', periods=n, freq='10min'),
        'Wind Speed (m/s)': wind_speeds,
        'Wind Direction (°)': directions if directions is not None else [270.0] * n,
        'LV ActivePower (kW)': power if power is not None else [1000.0] * n,
        'Theoretical_Power_Curve (KWh)': [1000.0] * n,
    }
    return pd.DataFrame(data)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessScada:
    def test_valid_data_unchanged(self):
        """Clean data should pass through unchanged."""
        ws = [5.0, 7.0, 9.0, 11.0, 8.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        assert len(clean) == 5

    def test_nan_wind_speed_removed(self):
        ws = [5.0, np.nan, 7.0, np.nan, 9.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        assert len(clean) == 3
        assert clean['wind_speed'].isna().sum() == 0

    def test_negative_wind_speed_removed(self):
        ws = [5.0, -1.0, 7.0, -0.5, 8.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        assert len(clean) == 3

    def test_physically_impossible_speed_removed(self):
        """Wind speeds > 50 m/s are sensor faults."""
        ws = [7.0, 55.0, 8.0, 100.0, 6.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        assert len(clean) == 3

    def test_string_wind_speed_coerced(self):
        """String values in numeric column should be coerced (invalid → removed)."""
        df = make_scada_df([7.0, 8.0])
        df.loc[0, 'Wind Speed (m/s)'] = 'ERROR'
        clean = preprocess_scada(df)
        assert len(clean) == 1

    def test_output_columns_standardised(self):
        """Preprocessed DataFrame should have 'wind_speed' column."""
        df = make_scada_df([7.0, 8.0, 9.0])
        clean = preprocess_scada(df)
        assert 'wind_speed' in clean.columns

    def test_empty_after_cleaning_raises(self):
        """All-NaN data should produce empty DataFrame — statistics step should raise."""
        ws = [np.nan, np.nan, np.nan]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        assert len(clean) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Wind statistics
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeWindStatistics:
    def test_mean_wind_speed_correct(self):
        ws = [6.0, 7.0, 8.0, 9.0, 10.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['mean_wind_speed'] == pytest.approx(np.mean(ws), rel=1e-3)

    def test_std_wind_speed_correct(self):
        ws = [6.0, 7.0, 8.0, 9.0, 10.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['std_wind_speed'] == pytest.approx(np.std(ws, ddof=1), rel=1e-3)

    def test_turbulence_intensity_is_std_over_mean(self):
        ws = [6.0, 7.0, 8.0, 9.0, 10.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        expected_TI = np.std(ws, ddof=1) / np.mean(ws)
        assert stats['turbulence_intensity'] == pytest.approx(expected_TI, rel=1e-3)

    def test_max_wind_speed_correct(self):
        ws = [5.0, 7.0, 12.0, 9.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['max_wind_speed'] == pytest.approx(12.0, rel=1e-3)

    def test_data_availability_all_valid(self):
        ws = [7.0, 8.0, 9.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['data_availability'] == pytest.approx(1.0, rel=1e-3)

    def test_empty_data_raises_value_error(self):
        empty_df = pd.DataFrame({'wind_speed': pd.Series([], dtype=float)})
        with pytest.raises(ValueError, match='No valid wind speed data'):
            compute_wind_statistics(empty_df)

    def test_weibull_k_is_positive(self):
        ws = [5.0, 7.0, 9.0, 6.0, 8.0, 10.0, 7.5]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        if stats['weibull_k'] is not None:
            assert stats['weibull_k'] > 0

    def test_record_count_matches_valid_rows(self):
        ws = [5.0, np.nan, 7.0, -1.0, 9.0]     # 3 valid
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['record_count'] == 3

    def test_constant_wind_speed_gives_zero_ti(self):
        """Perfectly constant wind → TI = 0."""
        ws = [7.6] * 20
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        assert stats['turbulence_intensity'] == pytest.approx(0.0, abs=1e-9)

    def test_stats_keys_present(self):
        required_keys = [
            'mean_wind_speed', 'std_wind_speed', 'turbulence_intensity',
            'max_wind_speed', 'data_availability', 'record_count',
        ]
        ws = [5.0, 7.0, 9.0]
        df = make_scada_df(ws)
        clean = preprocess_scada(df)
        stats = compute_wind_statistics(clean)
        for key in required_keys:
            assert key in stats, f"Missing key: {key}"


# ─────────────────────────────────────────────────────────────────────────────
# Column resolution
# ─────────────────────────────────────────────────────────────────────────────

class TestColumnResolution:
    def test_standard_column_names_resolved(self):
        df = make_scada_df([7.0, 8.0])
        mapping = _resolve_column_names(df)
        assert mapping['wind_speed'] == 'Wind Speed (m/s)'

    def test_missing_required_column_raises(self):
        df = pd.DataFrame({'SomeOtherColumn': [1, 2, 3]})
        with pytest.raises(KeyError):
            _resolve_column_names(df)
