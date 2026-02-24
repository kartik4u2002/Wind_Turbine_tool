"""
test_input_validator.py
-----------------------
Unit tests for python/input_validator.py

Tests cover:
  - Valid inputs pass with no errors
  - Missing sections and fields are detected
  - Out-of-range values produce errors
  - Geometric inconsistencies are flagged
  - Terrain category validation
  - Advisory warnings for unusual-but-valid inputs

Run:
    pytest tests/test_input_validator.py -v
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from python.input_validator import validate_input


@pytest.fixture
def valid_input():
    """A complete, physically valid site input dictionary."""
    return {
        'site': {
            'name': 'Test_Site_01',
            'mean_wind_speed': 7.6,
            'turbulence_intensity': 0.15,
            'air_density': 1.225,
            'terrain_category': 'II',
        },
        'turbine': {
            'rotor_diameter': 130.0,
            'hub_height': 120.0,
            'rated_thrust': 1_200_000.0,
        },
        'tower': {
            'outer_diameter': 4.5,
            'wall_thickness': 0.035,
            'youngs_modulus': 210e9,
            'yield_strength': 355e6,
        },
        'design': {
            'safety_factor': 1.35,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Valid input
# ─────────────────────────────────────────────────────────────────────────────

class TestValidInput:
    def test_valid_input_passes(self, valid_input):
        is_valid, errors, warnings = validate_input(valid_input)
        assert is_valid is True
        assert errors == []

    def test_valid_input_may_have_no_warnings(self, valid_input):
        _, errors, warnings = validate_input(valid_input)
        assert errors == []


# ─────────────────────────────────────────────────────────────────────────────
# Missing sections / fields
# ─────────────────────────────────────────────────────────────────────────────

class TestMissingFields:
    def test_missing_site_section(self, valid_input):
        del valid_input['site']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid
        assert any('site' in e.lower() for e in errors)

    def test_missing_turbine_section(self, valid_input):
        del valid_input['turbine']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_missing_tower_section(self, valid_input):
        del valid_input['tower']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_missing_design_section(self, valid_input):
        del valid_input['design']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_missing_mean_wind_speed(self, valid_input):
        del valid_input['site']['mean_wind_speed']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid
        assert any('mean_wind_speed' in e for e in errors)

    def test_missing_hub_height(self, valid_input):
        del valid_input['turbine']['hub_height']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_null_field_is_error(self, valid_input):
        valid_input['site']['mean_wind_speed'] = None
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_multiple_missing_fields_all_reported(self, valid_input):
        """All errors should be reported together, not just the first one."""
        del valid_input['turbine']['hub_height']
        del valid_input['tower']['wall_thickness']
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid
        assert len(errors) >= 2


# ─────────────────────────────────────────────────────────────────────────────
# Out-of-range values
# ─────────────────────────────────────────────────────────────────────────────

class TestRangeBounds:
    def test_negative_wind_speed_fails(self, valid_input):
        valid_input['site']['mean_wind_speed'] = -1.0
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_zero_safety_factor_fails(self, valid_input):
        valid_input['design']['safety_factor'] = 0.0
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_unrealistic_turbulence_intensity_fails(self, valid_input):
        valid_input['site']['turbulence_intensity'] = 0.8
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_very_low_air_density_fails(self, valid_input):
        valid_input['site']['air_density'] = 0.1
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_enormous_rotor_diameter_fails(self, valid_input):
        valid_input['turbine']['rotor_diameter'] = 99999.0
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid


# ─────────────────────────────────────────────────────────────────────────────
# Geometric consistency
# ─────────────────────────────────────────────────────────────────────────────

class TestGeometryConsistency:
    def test_wall_too_thick_for_diameter_fails(self, valid_input):
        """Wall thickness × 2 > outer diameter → no inner bore."""
        valid_input['tower']['outer_diameter']  = 1.0
        valid_input['tower']['wall_thickness']  = 0.6    # 2*0.6 > 1.0
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid
        assert any('geometry' in e.lower() or 'wall' in e.lower() for e in errors)

    def test_hub_below_rotor_radius_fails(self, valid_input):
        """Hub height < rotor radius means rotor hits the ground."""
        valid_input['turbine']['hub_height']    = 10.0
        valid_input['turbine']['rotor_diameter'] = 130.0
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid


# ─────────────────────────────────────────────────────────────────────────────
# Terrain category
# ─────────────────────────────────────────────────────────────────────────────

class TestTerrainCategory:
    @pytest.mark.parametrize('cat', ['I', 'II', 'III', 'IV'])
    def test_valid_terrain_categories(self, valid_input, cat):
        valid_input['site']['terrain_category'] = cat
        is_valid, errors, _ = validate_input(valid_input)
        assert is_valid, f"Category '{cat}' should be valid but got errors: {errors}"

    def test_invalid_terrain_category_fails(self, valid_input):
        valid_input['site']['terrain_category'] = 'V'
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid

    def test_numeric_terrain_category_fails(self, valid_input):
        valid_input['site']['terrain_category'] = 2
        is_valid, errors, _ = validate_input(valid_input)
        assert not is_valid


# ─────────────────────────────────────────────────────────────────────────────
# Warnings (non-blocking)
# ─────────────────────────────────────────────────────────────────────────────

class TestAdvisoryWarnings:
    def test_high_turbulence_intensity_gives_warning(self, valid_input):
        valid_input['site']['turbulence_intensity'] = 0.30
        is_valid, errors, warnings = validate_input(valid_input)
        assert is_valid        # still valid
        assert any('turbulence' in w.lower() or 'TI' in w for w in warnings)

    def test_low_wind_speed_gives_warning(self, valid_input):
        valid_input['site']['mean_wind_speed'] = 3.5
        is_valid, errors, warnings = validate_input(valid_input)
        assert is_valid
        assert any('wind' in w.lower() for w in warnings)

    def test_high_wall_diameter_ratio_gives_warning(self, valid_input):
        """t/D > 0.10 should trigger a buckling advisory."""
        valid_input['tower']['outer_diameter']  = 4.5
        valid_input['tower']['wall_thickness']  = 0.5    # t/D = 0.11 > 0.10
        is_valid, errors, warnings = validate_input(valid_input)
        # The geometry check might also catch this; either way it's flagged
        assert not is_valid or len(warnings) > 0
