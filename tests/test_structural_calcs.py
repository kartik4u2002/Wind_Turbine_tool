"""
test_structural_calcs.py
------------------------
Unit tests for python/structural_calcs.py

Tests verify:
  - Numerical correctness of engineering calculations against hand-computed values
  - Edge cases (zero heights, extreme inputs, invalid geometry)
  - Physical consistency (e.g., stress increases with load)
  - End-to-end analysis pipeline

Run:
    pytest tests/test_structural_calcs.py -v
    pytest tests/ -v --tb=short
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from python.structural_calcs import (
    get_terrain_exponent,
    wind_speed_profile,
    wind_pressure_profile,
    tower_cross_section,
    tower_self_weight,
    bending_moment_distribution,
    distributed_drag_moment_at_base,
    total_base_bending_moment,
    calculate_stresses,
    utilization_check,
    run_full_analysis,
)


# ── Test fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def standard_site():
    return {
        'name': 'Test_Site',
        'mean_wind_speed': 7.6,
        'turbulence_intensity': 0.15,
        'air_density': 1.225,
        'terrain_category': 'II',
    }

@pytest.fixture
def standard_turbine():
    return {
        'rotor_diameter': 130.0,
        'hub_height': 120.0,
        'rated_thrust': 1_200_000.0,
    }

@pytest.fixture
def standard_tower():
    return {
        'outer_diameter': 4.5,
        'wall_thickness': 0.035,
        'youngs_modulus': 210e9,
        'yield_strength': 355e6,
    }

@pytest.fixture
def standard_design():
    return {'safety_factor': 1.35}


# ─────────────────────────────────────────────────────────────────────────────
# 1. TERRAIN EXPONENT
# ─────────────────────────────────────────────────────────────────────────────

class TestTerrainExponent:
    def test_category_II_returns_0_15(self):
        assert get_terrain_exponent('II') == pytest.approx(0.15)

    def test_category_I_returns_0_10(self):
        assert get_terrain_exponent('I') == pytest.approx(0.10)

    def test_category_III_returns_0_20(self):
        assert get_terrain_exponent('III') == pytest.approx(0.20)

    def test_category_IV_returns_0_30(self):
        assert get_terrain_exponent('IV') == pytest.approx(0.30)

    def test_lowercase_category_accepted(self):
        """Category matching should be case-insensitive."""
        assert get_terrain_exponent('ii') == pytest.approx(0.15)

    def test_unknown_category_defaults_to_II(self):
        """Unknown category should default to II (alpha=0.15) with a warning."""
        alpha = get_terrain_exponent('X')
        assert alpha == pytest.approx(0.15)


# ─────────────────────────────────────────────────────────────────────────────
# 2. WIND SPEED PROFILE
# ─────────────────────────────────────────────────────────────────────────────

class TestWindSpeedProfile:
    def test_hub_height_equals_v_hub(self):
        """Wind speed at hub height must equal the reference speed."""
        z = np.array([120.0])
        v = wind_speed_profile(7.6, 120.0, z, 'II')
        assert v[0] == pytest.approx(7.6, rel=1e-6)

    def test_speed_increases_with_height(self):
        """Wind speed should increase monotonically with height (power law)."""
        heights = np.array([10.0, 50.0, 100.0, 120.0])
        v = wind_speed_profile(7.6, 120.0, heights, 'II')
        assert np.all(np.diff(v) > 0)

    def test_power_law_formula(self):
        """Verify V(z) = V_hub * (z/H)^alpha analytically."""
        v_hub, H, alpha = 8.0, 100.0, 0.15
        z = 50.0
        expected = v_hub * (z / H) ** alpha
        result = wind_speed_profile(v_hub, H, np.array([z]), 'II')[0]
        assert result == pytest.approx(expected, rel=1e-6)

    def test_zero_height_clamped(self):
        """Zero height should be clamped to avoid zero/negative power."""
        v = wind_speed_profile(7.6, 120.0, np.array([0.0]), 'II')
        assert np.isfinite(v[0])
        assert v[0] > 0

    def test_higher_terrain_category_gives_lower_speed_below_hub(self):
        """Rougher terrain (higher alpha) → steeper profile → lower speed below hub."""
        z_low = np.array([20.0])
        v_open    = wind_speed_profile(7.6, 120.0, z_low, 'I')
        v_suburban = wind_speed_profile(7.6, 120.0, z_low, 'III')
        assert v_open[0] > v_suburban[0]


# ─────────────────────────────────────────────────────────────────────────────
# 3. TOWER CROSS-SECTION
# ─────────────────────────────────────────────────────────────────────────────

class TestTowerCrossSection:
    def test_known_geometry(self):
        """
        Hand-computed values for D=4.5m, t=0.035m.
        d  = 4.5 - 2*0.035 = 4.430 m
        A  = pi/4 * (4.5^2 - 4.43^2) = 0.49087 m^2  (approx)
        I  = pi/64 * (4.5^4 - 4.43^4)               (approx 1.224 m^4)
        Z  = I / 2.25                                 (approx 0.544 m^3)
        """
        D, t = 4.5, 0.035
        props = tower_cross_section(D, t)

        assert props['inner_diameter'] == pytest.approx(4.43, abs=1e-6)
        assert props['area'] == pytest.approx(np.pi / 4 * (4.5**2 - 4.43**2), rel=1e-4)
        assert props['moment_of_inertia'] == pytest.approx(
            np.pi / 64 * (4.5**4 - 4.43**4), rel=1e-4
        )
        assert props['section_modulus'] == pytest.approx(
            props['moment_of_inertia'] / 2.25, rel=1e-6
        )

    def test_invalid_wall_thickness_raises(self):
        """Wall thickness ≥ D/2 must raise ValueError."""
        with pytest.raises(ValueError):
            tower_cross_section(outer_diameter=4.5, wall_thickness=3.0)

    def test_area_positive(self):
        props = tower_cross_section(4.5, 0.035)
        assert props['area'] > 0

    def test_section_modulus_equals_I_over_half_D(self):
        D, t = 4.5, 0.035
        props = tower_cross_section(D, t)
        assert props['section_modulus'] == pytest.approx(
            props['moment_of_inertia'] / (D / 2), rel=1e-9
        )

    def test_thicker_wall_increases_area_and_modulus(self):
        p1 = tower_cross_section(4.5, 0.025)
        p2 = tower_cross_section(4.5, 0.050)
        assert p2['area'] > p1['area']
        assert p2['section_modulus'] > p1['section_modulus']


# ─────────────────────────────────────────────────────────────────────────────
# 4. TOWER SELF-WEIGHT
# ─────────────────────────────────────────────────────────────────────────────

class TestTowerSelfWeight:
    def test_known_value(self):
        """
        W = rho * A * H * g  with rho=7850, A≈0.49087, H=120, g=9.81
        ≈ 7850 * 0.49087 * 120 * 9.81 ≈ 4,532,000 N
        """
        W = tower_self_weight(4.5, 0.035, 120.0)
        assert W == pytest.approx(4.532e6, rel=0.01)   # within 1%

    def test_weight_positive(self):
        W = tower_self_weight(4.5, 0.035, 120.0)
        assert W > 0

    def test_taller_tower_weighs_more(self):
        W1 = tower_self_weight(4.5, 0.035, 100.0)
        W2 = tower_self_weight(4.5, 0.035, 120.0)
        assert W2 > W1

    def test_thicker_wall_weighs_more(self):
        W1 = tower_self_weight(4.5, 0.030, 120.0)
        W2 = tower_self_weight(4.5, 0.045, 120.0)
        assert W2 > W1


# ─────────────────────────────────────────────────────────────────────────────
# 5. BENDING MOMENT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────

class TestBendingMomentDistribution:
    def test_maximum_at_base(self):
        """Maximum bending moment must occur at ground (z=0)."""
        heights = np.linspace(0, 120, 100)
        M = bending_moment_distribution(1.2e6, 120.0, heights)
        assert M[0] == pytest.approx(1.2e6 * 120.0, rel=1e-6)

    def test_zero_at_hub(self):
        """Bending moment at hub height must be zero (no lever arm)."""
        heights = np.array([120.0])
        M = bending_moment_distribution(1.2e6, 120.0, heights)
        assert M[0] == pytest.approx(0.0, abs=1.0)

    def test_monotonically_decreasing(self):
        """M must decrease from base to hub."""
        heights = np.linspace(0, 120, 50)
        M = bending_moment_distribution(1.2e6, 120.0, heights)
        assert np.all(np.diff(M) <= 0)

    def test_linearity(self):
        """M(z) = F*(H-z) is linear — mid-height moment = M_base/2."""
        F, H = 1.2e6, 120.0
        M_base = bending_moment_distribution(F, H, np.array([0.0]))[0]
        M_mid  = bending_moment_distribution(F, H, np.array([H / 2]))[0]
        assert M_mid == pytest.approx(M_base / 2, rel=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# 6. STRESS CALCULATIONS
# ─────────────────────────────────────────────────────────────────────────────

class TestCalculateStresses:
    def setup_method(self):
        self.section = tower_cross_section(4.5, 0.035)

    def test_bending_stress_formula(self):
        """sigma_b = M / Z"""
        M = 144e6  # N·m
        stresses = calculate_stresses(M, 0.0, self.section)
        expected = M / self.section['section_modulus']
        assert stresses['bending_stress'] == pytest.approx(expected, rel=1e-6)

    def test_axial_stress_formula(self):
        """sigma_a = F / A"""
        F = 4.5e6  # N
        stresses = calculate_stresses(0.0, F, self.section)
        expected = F / self.section['area']
        assert stresses['axial_stress'] == pytest.approx(expected, rel=1e-6)

    def test_combined_stress_is_sum(self):
        """sigma_c = sigma_b + sigma_a"""
        M, F = 100e6, 5e6
        stresses = calculate_stresses(M, F, self.section)
        assert stresses['combined_stress'] == pytest.approx(
            stresses['bending_stress'] + stresses['axial_stress'], rel=1e-9
        )

    def test_zero_load_gives_zero_stress(self):
        stresses = calculate_stresses(0.0, 0.0, self.section)
        assert stresses['combined_stress'] == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 7. UTILISATION CHECK
# ─────────────────────────────────────────────────────────────────────────────

class TestUtilizationCheck:
    def test_pass_when_stress_below_design_limit(self):
        f_y = 355e6
        gamma_M = 1.35
        f_d = f_y / gamma_M        # 263 MPa
        result = utilization_check(250e6, f_y, gamma_M)
        assert result['status'] == 'PASS'
        assert result['utilization_ratio'] < 1.0

    def test_fail_when_stress_exceeds_design_limit(self):
        result = utilization_check(300e6, 355e6, 1.35)
        assert result['status'] == 'FAIL'
        assert result['utilization_ratio'] > 1.0

    def test_exactly_at_limit_passes(self):
        """U = 1.0 exactly should be PASS (limit state exactly met)."""
        f_y, gamma_M = 355e6, 1.35
        f_d = f_y / gamma_M
        result = utilization_check(f_d, f_y, gamma_M)
        assert result['status'] == 'PASS'
        assert result['utilization_ratio'] == pytest.approx(1.0, rel=1e-6)

    def test_design_strength_formula(self):
        f_y, gamma_M = 355e6, 1.35
        result = utilization_check(200e6, f_y, gamma_M)
        assert result['design_strength'] == pytest.approx(f_y / gamma_M, rel=1e-9)

    def test_utilisation_formula(self):
        sigma_c, f_y, gamma_M = 200e6, 355e6, 1.35
        result = utilization_check(sigma_c, f_y, gamma_M)
        expected_U = sigma_c / (f_y / gamma_M)
        assert result['utilization_ratio'] == pytest.approx(expected_U, rel=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# 8. END-TO-END PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class TestFullAnalysis:
    def test_pipeline_runs_without_error(self, standard_site, standard_turbine,
                                         standard_tower, standard_design):
        """Full analysis pipeline must complete without exceptions."""
        results = run_full_analysis(
            standard_site, standard_turbine, standard_tower, standard_design
        )
        assert results is not None

    def test_results_contain_required_keys(self, standard_site, standard_turbine,
                                            standard_tower, standard_design):
        results = run_full_analysis(
            standard_site, standard_turbine, standard_tower, standard_design
        )
        required_keys = [
            'tower_base_bending_moment', 'bending_stress', 'axial_stress',
            'combined_stress', 'utilization_ratio', 'design_status',
            'heights', 'wind_speed_profile', 'bending_moment_profile',
        ]
        for key in required_keys:
            assert key in results, f"Missing key: {key}"

    def test_status_is_pass_or_fail(self, standard_site, standard_turbine,
                                     standard_tower, standard_design):
        results = run_full_analysis(
            standard_site, standard_turbine, standard_tower, standard_design
        )
        assert results['design_status'] in ('PASS', 'FAIL')

    def test_higher_thrust_gives_higher_moment(self, standard_site, standard_design):
        """Doubling thrust must increase base bending moment."""
        tower = {'outer_diameter': 4.5, 'wall_thickness': 0.035,
                 'youngs_modulus': 210e9, 'yield_strength': 355e6}
        turbine_low  = {'rotor_diameter': 130, 'hub_height': 120, 'rated_thrust': 600e3}
        turbine_high = {'rotor_diameter': 130, 'hub_height': 120, 'rated_thrust': 1200e3}

        r1 = run_full_analysis(standard_site, turbine_low,  tower, standard_design)
        r2 = run_full_analysis(standard_site, turbine_high, tower, standard_design)

        assert r2['tower_base_bending_moment'] > r1['tower_base_bending_moment']
        assert r2['utilization_ratio'] > r1['utilization_ratio']

    def test_thicker_wall_reduces_utilization(self, standard_site, standard_turbine,
                                               standard_design):
        """Increasing wall thickness must reduce utilisation (larger Z and A)."""
        tower_thin  = {'outer_diameter': 4.5, 'wall_thickness': 0.025,
                       'youngs_modulus': 210e9, 'yield_strength': 355e6}
        tower_thick = {'outer_diameter': 4.5, 'wall_thickness': 0.055,
                       'youngs_modulus': 210e9, 'yield_strength': 355e6}

        r1 = run_full_analysis(standard_site, standard_turbine, tower_thin,  standard_design)
        r2 = run_full_analysis(standard_site, standard_turbine, tower_thick, standard_design)

        assert r2['utilization_ratio'] < r1['utilization_ratio']

    def test_base_moment_is_highest_in_profile(self, standard_site, standard_turbine,
                                                standard_tower, standard_design):
        """Bending moment at z=0 must be maximum in the distribution."""
        results = run_full_analysis(
            standard_site, standard_turbine, standard_tower, standard_design
        )
        M_profile = results['bending_moment_profile']
        assert M_profile[0] == pytest.approx(M_profile.max(), rel=1e-6)

    def test_profiles_have_correct_length(self, standard_site, standard_turbine,
                                           standard_tower, standard_design):
        results = run_full_analysis(
            standard_site, standard_turbine, standard_tower, standard_design
        )
        n = len(results['heights'])
        assert len(results['wind_speed_profile'])   == n
        assert len(results['bending_moment_profile']) == n
        assert len(results['combined_stress_profile']) == n
