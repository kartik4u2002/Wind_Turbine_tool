"""
input_generator.py
------------------
Generate a site_input.json file from processed SCADA wind statistics.

The generated file contains:
  - Wind conditions derived from measured SCADA data  (mean speed, TI)
  - Turbine and tower properties that are ASSUMED standard engineering values
    and MUST be edited by the engineer for their specific turbine/site.

Workflow:
    1. Run data/generate_scada_data.py  → data/T1.csv
    2. Run this module                  → auto-generated site_input_<site>.json
    3. Engineer edits turbine/tower sections to reflect their actual design
    4. Run python run_analysis.py --input site_input_<site>.json

Usage:
    python python/input_generator.py --scada data/T1.csv --site MyWindSite
    OR programmatically:
        from python.input_generator import generate_from_scada
        generate_from_scada("data/T1.csv", "MyWindSite")
"""

import json
import logging
import argparse
from pathlib import Path
from typing import Optional

from python.scada_preprocessor import load_and_process_scada

logger = logging.getLogger(__name__)

# ── Default turbine/tower assumptions (engineer must verify for their design) ─
# Values representative of a modern 3–4 MW onshore turbine (e.g. Siemens Gamesa
# SG 3.4-132 class). Replace with your turbine's actual specification sheet values.

DEFAULT_TURBINE = {
    "rotor_diameter":  130.0,      # [m]    — typical onshore 3 MW class
    "hub_height":      120.0,      # [m]    — typical for IEC Class II site
    "rated_thrust":    1_200_000,  # [N]    — design thrust (from turbine loads report)
}

DEFAULT_TOWER = {
    "outer_diameter":  4.5,        # [m]    — base section outer diameter
    "wall_thickness":  0.035,      # [m]    — base section wall thickness (35 mm)
    "youngs_modulus":  210e9,      # [Pa]   — structural steel (EN 10025)
    "yield_strength":  355e6,      # [Pa]   — S355 steel (EN 10025-2)
}

DEFAULT_DESIGN = {
    "safety_factor":   1.35,       # [-]    — combined load/resistance factor
                                   #          (IEC 61400-1 DLC 1.x partial factors)
}

DEFAULT_TERRAIN = "II"             # Agricultural/open land (IEC terrain category)
DEFAULT_AIR_DENSITY = 1.225        # [kg/m³] — standard sea-level air density


def build_input_dict(site_name: str, scada_stats: dict,
                     terrain_category: Optional[str] = None,
                     air_density: Optional[float] = None) -> dict:
    """
    Assemble a site_input.json dictionary from SCADA statistics + defaults.

    Parameters
    ----------
    site_name        : str   — Identifier for the wind site
    scada_stats      : dict  — Output of scada_preprocessor.compute_wind_statistics()
    terrain_category : str   — Override terrain category (default: 'II')
    air_density      : float — Override air density [kg/m³] (default: 1.225)

    Returns
    -------
    dict — structured site_input.json content
    """
    # SCADA-derived wind conditions
    mean_ws = scada_stats['mean_wind_speed']
    TI      = scada_stats['turbulence_intensity']

    # Warn if TI seems to reflect inter-period variability, not true turbulence
    if TI > 0.25:
        logger.warning(
            "TI = %.3f derived from SCADA 10-min means is likely wind speed variability "
            "(not true turbulence intensity). For structural design, replace with a "
            "site-measured met-mast TI value (typically 0.08–0.18 for most sites).",
            TI,
        )

    return {
        "site": {
            "name":                  site_name,
            "mean_wind_speed":       round(mean_ws, 3),
            "turbulence_intensity":  round(TI, 4),
            "air_density":           air_density if air_density else DEFAULT_AIR_DENSITY,
            "terrain_category":      terrain_category if terrain_category else DEFAULT_TERRAIN,
            "_note_wind": (
                "mean_wind_speed and turbulence_intensity are derived from SCADA data. "
                "air_density and terrain_category are assumed standard values — "
                "update for your site."
            ),
        },
        "turbine": {
            **DEFAULT_TURBINE,
            "_note_turbine": (
                "ASSUMED values for a 3 MW onshore turbine. "
                "Replace with values from your turbine's specification sheet."
            ),
        },
        "tower": {
            **DEFAULT_TOWER,
            "_note_tower": (
                "ASSUMED standard S355 steel tower dimensions. "
                "Replace with actual tower design dimensions and material certificate."
            ),
        },
        "design": {
            **DEFAULT_DESIGN,
            "_note_design": (
                "safety_factor = 1.35 is representative of IEC 61400-1 partial factors "
                "for normal design load cases. Verify with project-specific fatigue and "
                "extreme load analysis."
            ),
        },
        "_metadata": {
            "generated_by":        "wind-turbine-structural-tool / input_generator.py",
            "scada_record_count":  scada_stats.get('record_count'),
            "scada_data_avail":    scada_stats.get('data_availability'),
            "weibull_k":           scada_stats.get('weibull_k'),
            "weibull_c":           scada_stats.get('weibull_c'),
            "wind_speed_max":      scada_stats.get('max_wind_speed'),
            "dominant_direction":  scada_stats.get('wind_direction_dominant'),
        },
    }


def save_input_json(data: dict, output_path: str) -> None:
    """
    Serialise the input dictionary to a formatted JSON file.

    Parameters
    ----------
    data        : dict — Input dictionary (from build_input_dict)
    output_path : str  — File path to write (will overwrite if exists)
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    logger.info("Site input file written to: %s", path)
    print(f"  Generated: {path}")


def generate_from_scada(scada_filepath: str, site_name: str,
                        output_path: Optional[str] = None,
                        terrain_category: Optional[str] = None,
                        air_density: Optional[float] = None) -> str:
    """
    End-to-end: process SCADA data → write site_input JSON file.

    Parameters
    ----------
    scada_filepath   : str   — Path to SCADA CSV file
    site_name        : str   — Name for the site (used in filename and JSON)
    output_path      : str   — Custom output path (default: site_input_<site_name>.json)
    terrain_category : str   — Terrain category override
    air_density      : float — Air density override [kg/m³]

    Returns
    -------
    str — Path to generated JSON file
    """
    logger.info("Processing SCADA data from: %s", scada_filepath)
    stats = load_and_process_scada(scada_filepath)

    data = build_input_dict(site_name, stats, terrain_category, air_density)

    if output_path is None:
        safe_name   = "".join(c if c.isalnum() or c in '._-' else '_' for c in site_name)
        output_path = f"site_input_{safe_name}.json"

    save_input_json(data, output_path)
    return output_path


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s  [%(levelname)s]  %(message)s')

    parser = argparse.ArgumentParser(
        description='Generate site_input.json from SCADA wind data.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python python/input_generator.py --scada data/T1.csv "
            "--site Bangalore_Site_01\n"
            "  python python/input_generator.py --scada data/T1.csv "
            "--site OffshoreNorth --terrain I --density 1.27"
        ),
    )
    parser.add_argument('--scada',   required=True,
                        help='Path to SCADA CSV file')
    parser.add_argument('--site',    required=True,
                        help='Site identifier (used in output filename)')
    parser.add_argument('--output',  default=None,
                        help='Output JSON path (default: site_input_<site>.json)')
    parser.add_argument('--terrain', default=None,
                        choices=['I', 'II', 'III', 'IV'],
                        help='IEC terrain category (default: II)')
    parser.add_argument('--density', type=float, default=None,
                        help='Air density [kg/m³] (default: 1.225)')
    args = parser.parse_args()

    out = generate_from_scada(
        scada_filepath   = args.scada,
        site_name        = args.site,
        output_path      = args.output,
        terrain_category = args.terrain,
        air_density      = args.density,
    )
    print(f"\nSite input file ready for analysis:\n  python run_analysis.py --input {out}")
