"""
input_validator.py
------------------
Validate site_input.json before analysis runs.

Design philosophy:
  - Check is performed BEFORE any engineering calculation.
  - Every detected error is collected and reported together (not early-exit on first
    error) so that engineers can fix all issues in one pass.
  - Error messages are written for engineers — plain English, no Python tracebacks.
  - Physical plausibility bounds are based on practical wind turbine ranges and are
    clearly documented.

Usage:
    from python.input_validator import validate_input
    is_valid, errors, warnings = validate_input(data)
"""

import logging
from typing import Tuple, List

logger = logging.getLogger(__name__)

# ── Physical plausibility bounds ──────────────────────────────────────────────
# Based on practical ranges for onshore/offshore commercial wind turbines.
# Exceeding these bounds does NOT necessarily mean the input is wrong,
# but triggers a warning prompting the engineer to double-check.

BOUNDS = {
    # Site
    'mean_wind_speed':      (1.0,   25.0,   'm/s',   'error'),
    'turbulence_intensity': (0.01,  0.60,   '—',     'error'),
    'air_density':          (0.90,  1.35,   'kg/m³', 'error'),

    # Turbine
    'rotor_diameter':       (20.0,  300.0,  'm',     'error'),
    'hub_height':           (20.0,  250.0,  'm',     'error'),
    'rated_thrust':         (10e3,  10e6,   'N',     'error'),

    # Tower
    'outer_diameter':       (1.0,   12.0,   'm',     'error'),
    'wall_thickness':       (0.005, 0.100,  'm',     'error'),
    'youngs_modulus':       (150e9, 230e9,  'Pa',    'warning'),
    'yield_strength':       (100e6, 700e6,  'Pa',    'warning'),

    # Design
    'safety_factor':        (1.0,   3.0,    '—',     'error'),
}

VALID_TERRAIN_CATEGORIES = {'I', 'II', 'III', 'IV'}

REQUIRED_STRUCTURE = {
    'site':    ['name', 'mean_wind_speed', 'turbulence_intensity', 'air_density',
                'terrain_category'],
    'turbine': ['rotor_diameter', 'hub_height', 'rated_thrust'],
    'tower':   ['outer_diameter', 'wall_thickness', 'youngs_modulus', 'yield_strength'],
    'design':  ['safety_factor'],
}


def validate_input(data: dict) -> Tuple[bool, List[str], List[str]]:
    """
    Validate the contents of a site_input.json dictionary.

    Parameters
    ----------
    data : dict — Parsed contents of site_input.json

    Returns
    -------
    is_valid : bool         — True only if zero errors (warnings are allowed)
    errors   : List[str]    — List of error messages (analysis blocked until resolved)
    warnings : List[str]    — List of advisory messages (analysis proceeds, but review)
    """
    errors:   List[str] = []
    warnings: List[str] = []

    # ── 1. Check top-level sections ──────────────────────────────────────────
    for section in REQUIRED_STRUCTURE:
        if section not in data:
            errors.append(
                f"Missing section: '{section}'. "
                f"Expected sections: {list(REQUIRED_STRUCTURE.keys())}."
            )

    # ── 2. Check required fields within each section ─────────────────────────
    for section, fields in REQUIRED_STRUCTURE.items():
        if section not in data:
            continue
        sec_data = data[section]
        for field in fields:
            if field not in sec_data:
                errors.append(
                    f"Missing field: '{section}.{field}'. "
                    f"This value is required for the analysis."
                )
            elif sec_data[field] is None:
                errors.append(
                    f"Null value: '{section}.{field}' is null/None. "
                    f"Please provide a valid numeric value."
                )

    # Stop here if structure is broken — numeric checks need fields to exist
    if errors:
        return False, errors, warnings

    # ── 3. Numeric type checks ────────────────────────────────────────────────
    numeric_fields = {
        'site':    ['mean_wind_speed', 'turbulence_intensity', 'air_density'],
        'turbine': ['rotor_diameter', 'hub_height', 'rated_thrust'],
        'tower':   ['outer_diameter', 'wall_thickness', 'youngs_modulus', 'yield_strength'],
        'design':  ['safety_factor'],
    }
    for section, fields in numeric_fields.items():
        for field in fields:
            val = data[section].get(field)
            if val is not None and not isinstance(val, (int, float)):
                errors.append(
                    f"Type error: '{section}.{field}' = {val!r} is not a number. "
                    f"Expected a numeric value."
                )

    # ── 4. Terrain category check ─────────────────────────────────────────────
    tc = str(data['site'].get('terrain_category', '')).strip().upper()
    if tc not in VALID_TERRAIN_CATEGORIES:
        errors.append(
            f"Invalid terrain_category: '{tc}'. "
            f"Must be one of: {sorted(VALID_TERRAIN_CATEGORIES)}. "
            f"(I=open sea/coast, II=agricultural, III=suburban, IV=urban)"
        )

    # ── 5. Site name check ────────────────────────────────────────────────────
    site_name = data['site'].get('name', '')
    if not isinstance(site_name, str) or len(site_name.strip()) == 0:
        errors.append("'site.name' must be a non-empty string (e.g. 'Bangalore_Site_01').")

    # Return if type errors exist (bounds checks need numeric values)
    if errors:
        return False, errors, warnings

    # ── 6. Physical plausibility bounds ──────────────────────────────────────
    field_to_section = {
        'mean_wind_speed':      'site',
        'turbulence_intensity': 'site',
        'air_density':          'site',
        'rotor_diameter':       'turbine',
        'hub_height':           'turbine',
        'rated_thrust':         'turbine',
        'outer_diameter':       'tower',
        'wall_thickness':       'tower',
        'youngs_modulus':       'tower',
        'yield_strength':       'tower',
        'safety_factor':        'design',
    }
    for field, (lo, hi, unit, severity) in BOUNDS.items():
        section = field_to_section[field]
        val = data[section].get(field)
        if val is None:
            continue
        if not (lo <= float(val) <= hi):
            msg = (
                f"'{section}.{field}' = {val} {unit} is outside the expected range "
                f"[{lo}, {hi}] {unit}. Verify the value and units."
            )
            if severity == 'error':
                errors.append(msg)
            else:
                warnings.append(f"[Advisory] {msg}")

    # ── 7. Geometric consistency ──────────────────────────────────────────────
    D_out  = float(data['tower']['outer_diameter'])
    t_wall = float(data['tower']['wall_thickness'])
    d_in   = D_out - 2.0 * t_wall

    if d_in <= 0.0:
        errors.append(
            f"Tower geometry invalid: wall thickness ({t_wall*1000:.1f} mm) × 2 "
            f"exceeds outer diameter ({D_out*1000:.0f} mm). No inner bore possible."
        )
    elif t_wall / D_out > 0.10:
        warnings.append(
            f"[Advisory] Wall-to-diameter ratio t/D = {t_wall/D_out:.3f} > 0.10. "
            f"Shell buckling may govern; verify with a specialist stability check."
        )

    # Hub height > rotor radius (tower must fit under hub without rotor hitting ground)
    hub_h    = float(data['turbine']['hub_height'])
    D_rotor  = float(data['turbine']['rotor_diameter'])
    if hub_h < D_rotor / 2.0:
        errors.append(
            f"Hub height ({hub_h} m) is less than rotor radius ({D_rotor/2.0} m). "
            f"The rotor would intersect the ground — check turbine dimensions."
        )

    # ── 8. Advisory checks ────────────────────────────────────────────────────
    v_mean = float(data['site']['mean_wind_speed'])
    TI     = float(data['site']['turbulence_intensity'])
    if TI > 0.25:
        warnings.append(
            f"[Advisory] Turbulence intensity {TI:.3f} > 0.25 is unusually high. "
            f"Confirm this is a site-measured TI, not wind speed variability from "
            f"a Weibull distribution."
        )
    if v_mean < 4.0:
        warnings.append(
            f"[Advisory] Mean wind speed {v_mean:.2f} m/s is low for a viable wind "
            f"energy site (typical threshold ≥ 6 m/s)."
        )

    is_valid = len(errors) == 0

    if is_valid:
        logger.info("Input validation passed. %d advisory warning(s).", len(warnings))
    else:
        logger.error("Input validation FAILED. %d error(s), %d warning(s).",
                     len(errors), len(warnings))

    return is_valid, errors, warnings
