"""
structural_calcs.py
-------------------
Core structural engineering calculations for wind turbine tower assessment.

The tower is modelled as a vertical cantilever beam with:
  - Point load at hub height  : rotor thrust (design/rated thrust)
  - Distributed drag load     : wind pressure acting on the cylindrical tower shell
  - Axial compression         : tower self-weight (uniform cross-section assumption)

Cross-section model:
  Circular Hollow Section (CHS) — constant diameter along full height (simplified).
  Real towers are tapered; this gives conservative (slightly higher) base stresses.

Engineering standards referenced (simplified, NOT full code compliance):
  - IEC 61400-1 Ed. 4 : Wind turbine design requirements (wind profiles, load cases)
  - EN 1993-1-1       : Eurocode 3 — Steel structures, elastic cross-section checks
  - DNV-ST-0126       : Support structures for wind turbines (conceptual reference)

Limitations / Assumptions (clearly stated for review):
  - Static analysis only — no dynamic amplification factor applied
  - Uniform cross-section — ignores taper, welds, stiffeners
  - Axial load = tower self-weight only — nacelle/rotor mass NOT included (conservative
    underestimate of axial; engineer should add top-mass if known)
  - Thrust treated as quasi-static point load (no fatigue, no gust dynamics)
  - Power-law wind profile used (IEC 61400-1 compatible but simplified)
  - Material checked elastically — no local buckling or shell stability check
"""

import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# ── Physical constants ────────────────────────────────────────────────────────
STEEL_DENSITY_KG_M3 = 7850          # kg/m³  (structural steel)
GRAVITY_M_S2        = 9.81          # m/s²
Cd_TOWER            = 0.7           # Drag coefficient for cylindrical tower
                                    # (ESDU 81017; conservative for smooth cylinders)

# ── IEC 61400-1 terrain roughness exponents (power-law profile) ──────────────
TERRAIN_EXPONENTS = {
    'I':   0.10,   # Open sea, coastal with no significant obstacles
    'II':  0.15,   # Agricultural land, scattered buildings  ← typical onshore
    'III': 0.20,   # Suburban terrain, forests, obstacles 8-15 m tall
    'IV':  0.30,   # Urban areas, large obstacles > 15 m tall
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. WIND PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def get_terrain_exponent(terrain_category: str) -> float:
    """
    Return wind profile power-law exponent (alpha) for the given terrain category.

    Parameters
    ----------
    terrain_category : str  — One of 'I', 'II', 'III', 'IV'

    Returns
    -------
    float  — Power-law exponent alpha (dimensionless)
    """
    alpha = TERRAIN_EXPONENTS.get(terrain_category.strip().upper())
    if alpha is None:
        logger.warning(
            "Terrain category '%s' not recognised. Defaulting to 'II' (alpha=0.15). "
            "Valid categories: I, II, III, IV.", terrain_category
        )
        alpha = TERRAIN_EXPONENTS['II']
    return alpha


def wind_speed_profile(v_hub: float, hub_height: float,
                       heights: np.ndarray, terrain_category: str = 'II') -> np.ndarray:
    """
    Compute wind speed at arbitrary heights using the IEC power-law profile.

    V(z) = V_hub × (z / H_hub)^alpha

    Parameters
    ----------
    v_hub            : float      — Mean wind speed at hub height [m/s]
    hub_height       : float      — Hub height above ground [m]
    heights          : np.ndarray — Evaluation heights [m]
    terrain_category : str        — Terrain roughness category

    Returns
    -------
    np.ndarray — Wind speed at each height [m/s]
    """
    alpha = get_terrain_exponent(terrain_category)
    z = np.maximum(heights, 1.0)          # clamp to 1 m to avoid zero/negative
    return v_hub * (z / hub_height) ** alpha


def wind_pressure_profile(v_hub: float, hub_height: float,
                          heights: np.ndarray, air_density: float,
                          terrain_category: str = 'II') -> np.ndarray:
    """
    Compute dynamic wind pressure at each height.

    q(z) = 0.5 × ρ × V(z)²

    Returns
    -------
    np.ndarray — Wind pressure [Pa = N/m²]
    """
    v_z = wind_speed_profile(v_hub, hub_height, heights, terrain_category)
    return 0.5 * air_density * v_z ** 2


# ─────────────────────────────────────────────────────────────────────────────
# 2. TOWER CROSS-SECTION GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def tower_cross_section(outer_diameter: float, wall_thickness: float) -> dict:
    """
    Compute geometric section properties for a Circular Hollow Section (CHS).

    Cross-section properties:
      A = π/4 × (D² − d²)           [m²]   — cross-sectional area
      I = π/64 × (D⁴ − d⁴)          [m⁴]   — second moment of area about neutral axis
      Z = I / (D/2)                  [m³]   — elastic section modulus (extreme fibre)

    Parameters
    ----------
    outer_diameter : float — Tower outer diameter [m]
    wall_thickness : float — Shell wall thickness [m]

    Returns
    -------
    dict with keys: area, inner_diameter, moment_of_inertia, section_modulus
    """
    D = outer_diameter
    t = wall_thickness
    d = D - 2.0 * t

    if d <= 0.0:
        raise ValueError(
            f"Invalid geometry: wall thickness ({t*1000:.1f} mm) leaves no inner bore "
            f"for outer diameter ({D*1000:.0f} mm). Check tower dimensions."
        )
    if t / D > 0.15:
        logger.warning(
            "Wall-to-diameter ratio t/D = %.3f > 0.15. Shell buckling effects may be "
            "significant; this tool performs only cross-section yielding checks.", t / D
        )

    area               = np.pi / 4.0  * (D**2 - d**2)
    moment_of_inertia  = np.pi / 64.0 * (D**4 - d**4)
    section_modulus    = moment_of_inertia / (D / 2.0)

    logger.debug(
        "CHS properties: D=%.3f m, t=%.3f m, A=%.4f m², I=%.4f m⁴, Z=%.4f m³",
        D, t, area, moment_of_inertia, section_modulus,
    )
    return {
        'area':              area,
        'inner_diameter':    d,
        'moment_of_inertia': moment_of_inertia,
        'section_modulus':   section_modulus,
    }


def tower_self_weight(outer_diameter: float, wall_thickness: float,
                      hub_height: float,
                      steel_density: float = STEEL_DENSITY_KG_M3) -> float:
    """
    Estimate tower self-weight assuming a uniform cross-section.

    Limitation: Real towers taper; this slightly overestimates the actual weight
    (conservative for axial stress at the base).

    Returns
    -------
    float — Tower self-weight [N]
    """
    props  = tower_cross_section(outer_diameter, wall_thickness)
    volume = props['area'] * hub_height
    mass   = steel_density * volume
    weight = mass * GRAVITY_M_S2
    logger.debug(
        "Tower self-weight: %.3f MN  (mass: %.1f t, volume: %.2f m³)",
        weight / 1e6, mass / 1e3, volume,
    )
    return weight


# ─────────────────────────────────────────────────────────────────────────────
# 3. LOAD CALCULATIONS
# ─────────────────────────────────────────────────────────────────────────────

def bending_moment_distribution(thrust_force: float, hub_height: float,
                                heights: np.ndarray) -> np.ndarray:
    """
    Bending moment along tower height from rotor thrust (point load model).

    Cantilever beam with tip load F at hub height H:
        M(z) = F × (H − z)    for  0 ≤ z ≤ H
        M(z) = 0               for  z > H

    Parameters
    ----------
    thrust_force : float      — Design rotor thrust [N]
    hub_height   : float      — Hub height [m]
    heights      : np.ndarray — Heights at which to evaluate [m]

    Returns
    -------
    np.ndarray — Bending moment [N·m]
    """
    moments = thrust_force * (hub_height - heights)
    return np.maximum(moments, 0.0)


def distributed_drag_moment_at_base(v_hub: float, hub_height: float,
                                    outer_diameter: float, air_density: float,
                                    terrain_category: str = 'II') -> float:
    """
    Analytical bending moment at tower base from distributed wind drag on the
    cylindrical tower shell.

    Derivation (power-law wind profile, uniform diameter D):
        w(z) = Cd × D × q(z) = Cd × D × 0.5ρ × V_hub² × (z/H)^(2α)
        M_drag = ∫₀ᴴ w(z)·z dz
               = Cd·D·0.5ρ·V_hub²/H^(2α) × ∫₀ᴴ z^(2α+1) dz
               = Cd·D·0.5ρ·V_hub²·H² / (2α + 2)

    This contribution is typically < 1% of the thrust moment but is included
    for completeness.

    Returns
    -------
    float — Base bending moment from tower wind drag [N·m]
    """
    alpha = get_terrain_exponent(terrain_category)
    q_hub = 0.5 * air_density * v_hub ** 2
    M_drag = Cd_TOWER * outer_diameter * q_hub * hub_height ** 2 / (2.0 * alpha + 2.0)
    logger.debug("Tower shell drag moment at base: %.3f MNm", M_drag / 1e6)
    return M_drag


def total_base_bending_moment(thrust_force: float, hub_height: float,
                              v_hub: float, outer_diameter: float,
                              air_density: float,
                              terrain_category: str = 'II') -> float:
    """
    Total bending moment at tower base = thrust moment + tower drag moment.

    M_total = F_thrust × H_hub  +  M_tower_drag

    Returns
    -------
    float — Total bending moment at tower base [N·m]
    """
    M_thrust = thrust_force * hub_height
    M_drag   = distributed_drag_moment_at_base(
                   v_hub, hub_height, outer_diameter, air_density, terrain_category)
    M_total  = M_thrust + M_drag
    logger.info(
        "Base moments: M_thrust=%.2f MNm, M_drag=%.3f MNm, M_total=%.2f MNm",
        M_thrust / 1e6, M_drag / 1e6, M_total / 1e6,
    )
    return M_total


# ─────────────────────────────────────────────────────────────────────────────
# 4. STRESS CALCULATIONS
# ─────────────────────────────────────────────────────────────────────────────

def calculate_stresses(bending_moment: float, axial_force: float,
                       section_props: dict) -> dict:
    """
    Elastic stress calculation at a tower cross-section.

    Bending stress (extreme fibre):   σ_b = M / Z        (max tension one side,
                                                           max compression other)
    Axial (compressive) stress:       σ_a = F_axial / A
    Combined (conservative):          σ_c = σ_b + σ_a    (worst-case superposition)

    Note: this assumes the bending and axial stresses are co-directional at the
    compression side — the standard conservative approach for preliminary design.

    Parameters
    ----------
    bending_moment : float — Applied bending moment [N·m]
    axial_force    : float — Applied axial compressive force [N]
    section_props  : dict  — Output of tower_cross_section()

    Returns
    -------
    dict — bending_stress, axial_stress, combined_stress  [Pa]
    """
    sigma_b = bending_moment / section_props['section_modulus']
    sigma_a = axial_force    / section_props['area']
    sigma_c = sigma_b + sigma_a

    logger.info(
        "Stresses — Bending: %.2f MPa, Axial: %.2f MPa, Combined: %.2f MPa",
        sigma_b / 1e6, sigma_a / 1e6, sigma_c / 1e6,
    )
    return {
        'bending_stress':  sigma_b,
        'axial_stress':    sigma_a,
        'combined_stress': sigma_c,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. UTILISATION CHECK
# ─────────────────────────────────────────────────────────────────────────────

def utilization_check(combined_stress: float, yield_strength: float,
                      safety_factor: float) -> dict:
    """
    Evaluate structural utilisation ratio against the design limit state.

    Design strength (resistance):  f_d = f_y / γ_M
    Utilisation ratio:             U   = σ_combined / f_d

    PASS  if U ≤ 1.0  (section adequate)
    FAIL  if U > 1.0  (section overstressed — redesign required)

    In IEC / Eurocode practice γ_M is typically 1.1 (steel resistance) combined
    with a load partial factor; here γ_M = design['safety_factor'] from input
    (which captures both load and resistance factors as a single combined value).

    Parameters
    ----------
    combined_stress : float — Maximum combined stress [Pa]
    yield_strength  : float — Material yield strength f_y [Pa]
    safety_factor   : float — Combined partial safety factor γ_M (e.g. 1.35)

    Returns
    -------
    dict — design_strength [Pa], utilization_ratio [-], status ['PASS'/'FAIL']
    """
    design_strength   = yield_strength / safety_factor
    utilization_ratio = combined_stress / design_strength
    status            = 'PASS' if utilization_ratio <= 1.0 else 'FAIL'

    logger.info(
        "Utilisation: %.3f  →  %s  (design strength: %.1f MPa)",
        utilization_ratio, status, design_strength / 1e6,
    )
    return {
        'design_strength':   design_strength,
        'utilization_ratio': utilization_ratio,
        'status':            status,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. FULL ANALYSIS PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_full_analysis(site: dict, turbine: dict, tower: dict, design: dict) -> dict:
    """
    Execute the complete preliminary structural analysis pipeline.

    Load hierarchy used in this tool:
      Design thrust  =  rated_thrust from input  (maximum aerodynamic load;
                        conservative for preliminary checks)

    For a full IEC 61400-1 compliant analysis, multiple design load cases
    (DLC 1.1, 1.3, 6.1, etc.) would be evaluated.

    Parameters
    ----------
    site    : dict — site section of site_input.json
    turbine : dict — turbine section
    tower   : dict — tower section
    design  : dict — design section

    Returns
    -------
    dict — all results needed for reporting and plotting
    """
    # ── Unpack inputs ─────────────────────────────────────────────────────────
    v_mean        = float(site['mean_wind_speed'])
    rho           = float(site['air_density'])
    terrain       = str(site['terrain_category'])
    TI            = float(site['turbulence_intensity'])

    hub_height    = float(turbine['hub_height'])
    D_rotor       = float(turbine['rotor_diameter'])
    F_rated       = float(turbine['rated_thrust'])

    D_out         = float(tower['outer_diameter'])
    t_wall        = float(tower['wall_thickness'])
    f_y           = float(tower['yield_strength'])

    gamma_M       = float(design['safety_factor'])

    # ── Height discretisation (0 → hub height) ────────────────────────────────
    N_PTS   = 100
    heights = np.linspace(0.0, hub_height, N_PTS)

    # ── Wind profiles ─────────────────────────────────────────────────────────
    v_profile = wind_speed_profile(v_mean, hub_height, heights, terrain)
    q_profile = wind_pressure_profile(v_mean, hub_height, heights, rho, terrain)

    # ── Rotor swept area and operating thrust at mean wind speed ──────────────
    A_rotor      = np.pi / 4.0 * D_rotor ** 2
    Ct_operating = 0.8                                   # typical below-rated Ct
    F_operating  = 0.5 * Ct_operating * rho * A_rotor * v_mean ** 2

    # ── Design thrust (rated = maximum aerodynamic load) ──────────────────────
    F_design = F_rated
    logger.info(
        "Thrust: F_design (rated)=%.1f kN, F_operating (mean speed)=%.1f kN",
        F_design / 1e3, F_operating / 1e3,
    )

    # ── Tower cross-section properties ────────────────────────────────────────
    section = tower_cross_section(D_out, t_wall)

    # ── Axial force: tower self-weight (conservative uniform section) ─────────
    W_tower = tower_self_weight(D_out, t_wall, hub_height)

    # ── Bending moment distributions along tower height ───────────────────────
    M_profile = bending_moment_distribution(F_design, hub_height, heights)

    # ── Total bending moment at tower base ────────────────────────────────────
    M_base = total_base_bending_moment(
        F_design, hub_height, v_mean, D_out, rho, terrain
    )

    # ── Stresses at tower base (most critical cross-section) ──────────────────
    stresses = calculate_stresses(M_base, W_tower, section)

    # ── Utilisation check ─────────────────────────────────────────────────────
    check = utilization_check(stresses['combined_stress'], f_y, gamma_M)

    # ── Stress profiles along tower height (for plotting) ─────────────────────
    sigma_b_profile = M_profile / section['section_modulus']

    # Axial stress: weight of tower above height z → linearly reduces to zero at top
    remaining_fraction    = np.maximum((hub_height - heights) / hub_height, 0.0)
    sigma_a_profile       = (W_tower * remaining_fraction) / section['area']
    sigma_combined_profile = sigma_b_profile + sigma_a_profile

    # ── Assemble results dict ─────────────────────────────────────────────────
    results = {
        # Site metadata
        'site_name':               site['name'],
        'mean_wind_speed':         v_mean,
        'turbulence_intensity':    TI,
        'terrain_category':        terrain,
        'air_density':             rho,

        # Turbine / geometry
        'hub_height':              hub_height,
        'rotor_diameter':          D_rotor,
        'rotor_swept_area':        A_rotor,
        'outer_diameter':          D_out,
        'wall_thickness':          t_wall,
        'yield_strength':          f_y,
        'safety_factor':           gamma_M,

        # Loads
        'design_thrust':                F_design,
        'operating_thrust_mean_speed':  F_operating,
        'tower_self_weight':            W_tower,

        # Cross-section
        'cross_section_area':       section['area'],
        'section_modulus':          section['section_modulus'],
        'moment_of_inertia':        section['moment_of_inertia'],
        'inner_diameter':           section['inner_diameter'],

        # Base results
        'tower_base_bending_moment': M_base,
        'bending_stress':            stresses['bending_stress'],
        'axial_stress':              stresses['axial_stress'],
        'combined_stress':           stresses['combined_stress'],

        # Design check
        'design_strength':    check['design_strength'],
        'utilization_ratio':  check['utilization_ratio'],
        'design_status':      check['status'],

        # Height profiles (numpy arrays)
        'heights':                   heights,
        'wind_speed_profile':        v_profile,
        'wind_pressure_profile':     q_profile,
        'bending_moment_profile':    M_profile,
        'bending_stress_profile':    sigma_b_profile,
        'axial_stress_profile':      sigma_a_profile,
        'combined_stress_profile':   sigma_combined_profile,
    }
    return results
