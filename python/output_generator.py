"""
output_generator.py
-------------------
Generate all output artefacts from completed structural analysis results:
  1. Console summary   — formatted table printed to stdout
  2. wind_load_profile.png          — wind speed and pressure vs height
  3. bending_moment_distribution.png — bending moment along tower height
  4. stress_distribution.png        — stress components vs height
  5. results_summary.csv            — all key results in tabular form
  6. run_log.txt                    — append-mode analysis run log

Design note: Matplotlib is used with a non-interactive backend ('Agg') so the
tool runs headlessly on CI servers and remote Linux machines without a display.
"""

import os
import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')                             # headless backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

logger = logging.getLogger(__name__)

# ── Plot style (engineer-appropriate: clean, B&W-friendly) ────────────────────
STYLE = {
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'axes.edgecolor':    '#333333',
    'axes.grid':         True,
    'grid.color':        '#dddddd',
    'grid.linestyle':    '--',
    'grid.linewidth':    0.7,
    'font.family':       'sans-serif',
    'font.size':         10,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'lines.linewidth':   2.0,
}

# Corporate colour palette
C_BLUE   = '#004B8D'    # primary line
C_ORANGE = '#E87722'    # secondary / highlight
C_GREEN  = '#00884B'    # PASS indicator
C_RED    = '#CC0000'    # FAIL indicator
C_GREY   = '#666666'    # annotations


def _set_style():
    plt.rcParams.update(STYLE)


def _save_fig(fig: plt.Figure, filepath: str) -> None:
    """Save figure and close to free memory."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info("Saved: %s", filepath)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1: Wind load profile
# ─────────────────────────────────────────────────────────────────────────────

def plot_wind_load_profile(results: dict, output_dir: str) -> str:
    """
    Plot wind speed and dynamic pressure profiles vs height.

    Two-panel figure:
      Left  — V(z) wind speed profile with power-law reference
      Right — q(z) dynamic pressure profile
    """
    _set_style()
    heights = results['heights']
    v_prof  = results['wind_speed_profile']
    q_prof  = results['wind_pressure_profile']
    hub_h   = results['hub_height']
    v_mean  = results['mean_wind_speed']
    terrain = results['terrain_category']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    fig.suptitle(
        f"Wind Load Profile — {results['site_name']}\n"
        f"V̄_hub = {v_mean:.2f} m/s  |  Terrain Category {terrain}",
        fontsize=11, fontweight='bold',
    )

    # ── Left: wind speed ──────────────────────────────────────────────────────
    ax1.plot(v_prof, heights, color=C_BLUE, lw=2.5, label='V(z) power-law')
    ax1.axhline(hub_h, color=C_ORANGE, lw=1.2, ls='--', label=f'Hub height ({hub_h:.0f} m)')
    ax1.axvline(v_mean, color=C_GREY, lw=1.0, ls=':', label=f'V̄ = {v_mean:.2f} m/s')
    ax1.set_xlabel('Wind Speed  [m/s]')
    ax1.set_ylabel('Height above ground  [m]')
    ax1.set_title('Wind Speed Profile')
    ax1.legend(fontsize=8)
    ax1.set_xlim(left=0)
    ax1.set_ylim(0, hub_h * 1.05)

    # ── Right: dynamic pressure ───────────────────────────────────────────────
    ax2.plot(q_prof, heights, color=C_ORANGE, lw=2.5)
    ax2.axhline(hub_h, color=C_ORANGE, lw=1.2, ls='--', label=f'Hub height')
    ax2.set_xlabel('Dynamic Pressure  q(z)  [Pa]')
    ax2.set_title('Dynamic Pressure Profile')
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.0f}'))
    ax2.set_xlim(left=0)

    # ── Annotation: power-law formula ─────────────────────────────────────────
    from python.structural_calcs import get_terrain_exponent
    alpha = get_terrain_exponent(terrain)
    fig.text(
        0.5, 0.01,
        f'Power-law profile:  V(z) = V_hub × (z / H_hub)^α  |  α = {alpha:.2f}',
        ha='center', va='bottom', fontsize=8, color=C_GREY,
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = os.path.join(output_dir, 'wind_load_profile.png')
    _save_fig(fig, out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2: Bending moment distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_bending_moment(results: dict, output_dir: str) -> str:
    """
    Plot bending moment along the tower height (cantilever diagram).
    """
    _set_style()
    heights  = results['heights']
    M_prof   = results['bending_moment_profile']
    M_base   = results['tower_base_bending_moment']
    hub_h    = results['hub_height']
    F_design = results['design_thrust']

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.suptitle(
        f"Bending Moment Distribution — {results['site_name']}\n"
        f"Design Thrust: {F_design/1e3:.0f} kN  |  Tower Base Moment: {M_base/1e6:.2f} MNm",
        fontsize=11, fontweight='bold',
    )

    ax.plot(M_prof / 1e6, heights, color=C_BLUE, lw=2.5)
    ax.fill_betweenx(heights, M_prof / 1e6, 0, alpha=0.12, color=C_BLUE)

    # Highlight base moment
    ax.axhline(0, color=C_RED, lw=1.5, ls='--', label=f'Base: {M_base/1e6:.2f} MNm')
    ax.axhline(hub_h, color=C_ORANGE, lw=1.2, ls='--',
               label=f'Hub height ({hub_h:.0f} m)')
    ax.axvline(M_base / 1e6, color=C_RED, lw=1.0, ls=':')

    # Annotate base moment
    ax.annotate(
        f'M_base = {M_base/1e6:.2f} MNm',
        xy=(M_base / 1e6, 2),
        xytext=(M_base / 1e6 * 0.65, hub_h * 0.15),
        fontsize=9, color=C_RED,
        arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2),
    )

    ax.set_xlabel('Bending Moment  [MNm]')
    ax.set_ylabel('Height above ground  [m]')
    ax.set_title('Cantilever Bending Moment Diagram\n(Rotor Thrust as Point Load at Hub)')
    ax.legend(fontsize=9)
    ax.set_xlim(left=0)
    ax.set_ylim(0, hub_h * 1.05)

    fig.text(
        0.5, 0.01,
        'M(z) = F_thrust × (H_hub − z)  |  Point-load cantilever model',
        ha='center', fontsize=8, color=C_GREY,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = os.path.join(output_dir, 'bending_moment_distribution.png')
    _save_fig(fig, out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3: Stress distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_stress_distribution(results: dict, output_dir: str) -> str:
    """
    Plot bending, axial, and combined stress distributions along tower height.
    Includes design limit and utilisation envelope.
    """
    _set_style()
    heights     = results['heights']
    sig_b       = results['bending_stress_profile']   / 1e6   # → MPa
    sig_a       = results['axial_stress_profile']     / 1e6
    sig_c       = results['combined_stress_profile']  / 1e6
    f_d         = results['design_strength']          / 1e6
    f_y         = results['yield_strength']           / 1e6
    hub_h       = results['hub_height']
    status      = results['design_status']
    util        = results['utilization_ratio']

    status_colour = C_GREEN if status == 'PASS' else C_RED

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.suptitle(
        f"Stress Distribution — {results['site_name']}\n"
        f"Utilisation Ratio: {util:.3f}  |  "
        f"Design Status: {status}",
        fontsize=11, fontweight='bold', color=status_colour,
    )

    ax.plot(sig_b, heights, color=C_BLUE,   lw=2.0, label='Bending stress  σ_b')
    ax.plot(sig_a, heights, color=C_ORANGE, lw=2.0, ls='--', label='Axial stress  σ_a')
    ax.plot(sig_c, heights, color='#222222', lw=2.5, label='Combined stress  σ_c')

    # Design limit
    ax.axvline(f_d, color=status_colour, lw=1.8, ls='-.', label=f'Design limit  f_d = {f_d:.1f} MPa')
    ax.axvline(f_y, color=C_GREY,        lw=1.2, ls=':',  label=f'Yield strength  f_y = {f_y:.0f} MPa')

    # Hub height reference
    ax.axhline(hub_h, color=C_GREY, lw=1.0, ls='--')
    ax.text(sig_c.max() * 0.02, hub_h + hub_h * 0.01,
            f'Hub ({hub_h:.0f} m)', fontsize=8, color=C_GREY)

    # Annotate base stresses
    ax.annotate(
        f'σ_c_base = {sig_c[0]:.1f} MPa',
        xy=(sig_c[0], heights[0]),
        xytext=(sig_c[0] * 0.55, hub_h * 0.12),
        fontsize=9, color='#222222',
        arrowprops=dict(arrowstyle='->', color='#222222', lw=1.0),
    )

    ax.set_xlabel('Stress  [MPa]')
    ax.set_ylabel('Height above ground  [m]')
    ax.set_title('Stress Profile  (Bending + Axial)')
    ax.legend(fontsize=9, loc='lower right')
    ax.set_xlim(left=0)
    ax.set_ylim(0, hub_h * 1.05)

    # Status badge
    fig.text(
        0.85, 0.88, f'  {status}  ', fontsize=13, fontweight='bold',
        color='white', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.4', facecolor=status_colour, alpha=0.9),
        transform=fig.transFigure,
    )

    fig.text(
        0.5, 0.01,
        f'γ_M = {results["safety_factor"]}  |  f_d = f_y / γ_M = {f_d:.1f} MPa  |  '
        f'U = σ_c / f_d = {util:.3f}',
        ha='center', fontsize=8, color=C_GREY,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out = os.path.join(output_dir, 'stress_distribution.png')
    _save_fig(fig, out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# CSV SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def save_results_csv(results: dict, output_dir: str) -> str:
    """
    Write key results to a flat CSV file for downstream use (e.g. Excel, reports).
    """
    rows = [
        # Category, Parameter, Value, Unit
        ('Site',     'Site Name',                results['site_name'],             '—'),
        ('Site',     'Mean Wind Speed',          f"{results['mean_wind_speed']:.3f}", 'm/s'),
        ('Site',     'Turbulence Intensity',     f"{results['turbulence_intensity']:.4f}", '—'),
        ('Site',     'Air Density',              f"{results['air_density']:.3f}",  'kg/m³'),
        ('Site',     'Terrain Category',         results['terrain_category'],      '—'),
        ('Turbine',  'Rotor Diameter',           f"{results['rotor_diameter']:.1f}", 'm'),
        ('Turbine',  'Hub Height',               f"{results['hub_height']:.1f}",   'm'),
        ('Turbine',  'Rotor Swept Area',         f"{results['rotor_swept_area']:.1f}", 'm²'),
        ('Turbine',  'Design (Rated) Thrust',    f"{results['design_thrust']/1e3:.1f}", 'kN'),
        ('Turbine',  'Operating Thrust (mean V)',f"{results['operating_thrust_mean_speed']/1e3:.1f}", 'kN'),
        ('Tower',    'Outer Diameter',           f"{results['outer_diameter']:.3f}", 'm'),
        ('Tower',    'Wall Thickness',           f"{results['wall_thickness']*1000:.1f}", 'mm'),
        ('Tower',    'Inner Diameter',           f"{results['inner_diameter']:.4f}", 'm'),
        ('Tower',    'Cross-Section Area',       f"{results['cross_section_area']:.5f}", 'm²'),
        ('Tower',    'Section Modulus',          f"{results['section_modulus']:.5f}", 'm³'),
        ('Tower',    'Moment of Inertia',        f"{results['moment_of_inertia']:.5f}", 'm⁴'),
        ('Tower',    'Self-Weight',              f"{results['tower_self_weight']/1e3:.1f}", 'kN'),
        ('Tower',    'Yield Strength',           f"{results['yield_strength']/1e6:.1f}", 'MPa'),
        ('Results',  'Tower Base Bending Moment',f"{results['tower_base_bending_moment']/1e6:.3f}", 'MNm'),
        ('Results',  'Bending Stress (base)',    f"{results['bending_stress']/1e6:.2f}", 'MPa'),
        ('Results',  'Axial Stress (base)',      f"{results['axial_stress']/1e6:.2f}", 'MPa'),
        ('Results',  'Combined Stress (base)',   f"{results['combined_stress']/1e6:.2f}", 'MPa'),
        ('Check',    'Safety Factor (γ_M)',      f"{results['safety_factor']:.3f}", '—'),
        ('Check',    'Design Strength f_d',      f"{results['design_strength']/1e6:.2f}", 'MPa'),
        ('Check',    'Utilisation Ratio',        f"{results['utilization_ratio']:.4f}", '—'),
        ('Check',    'Design Status',            results['design_status'],         '—'),
    ]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out = os.path.join(output_dir, 'results_summary.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Category', 'Parameter', 'Value', 'Unit'])
        writer.writerows(rows)

    logger.info("Saved: %s", out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# RUN LOG
# ─────────────────────────────────────────────────────────────────────────────

def append_run_log(results: dict, input_file: str, output_dir: str) -> str:
    """
    Append a one-line run record to run_log.txt for traceability.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out = os.path.join(output_dir, 'run_log.txt')
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = (
        f"{timestamp} | "
        f"input={input_file} | "
        f"site={results['site_name']} | "
        f"V_mean={results['mean_wind_speed']:.2f}m/s | "
        f"M_base={results['tower_base_bending_moment']/1e6:.3f}MNm | "
        f"sigma_b={results['bending_stress']/1e6:.2f}MPa | "
        f"sigma_a={results['axial_stress']/1e6:.2f}MPa | "
        f"U={results['utilization_ratio']:.4f} | "
        f"STATUS={results['design_status']}\n"
    )
    with open(out, 'a', encoding='utf-8') as f:
        f.write(line)
    logger.info("Run appended to: %s", out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# CONSOLE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def print_console_summary(results: dict) -> None:
    """
    Print a formatted engineering summary to stdout.
    """
    status  = results['design_status']
    util    = results['utilization_ratio']

    # ANSI colours (degrade gracefully on terminals without support)
    try:
        import sys
        if sys.platform == 'win32':
            raise ImportError
        RESET  = '\033[0m'
        BOLD   = '\033[1m'
        GREEN  = '\033[32m'
        RED    = '\033[31m'
        YELLOW = '\033[33m'
        CYAN   = '\033[36m'
    except ImportError:
        RESET = BOLD = GREEN = RED = YELLOW = CYAN = ''

    status_colour = GREEN if status == 'PASS' else RED

    W = 72
    SEP = '─' * W

    def row(label, value, unit=''):
        lbl = f"  {label}"
        val = f"{value}  {unit}".rstrip()
        dots = '.' * max(1, W - len(lbl) - len(val) - 4)
        return f"{lbl} {dots} {val}"

    lines = [
        '',
        BOLD + '═' * W + RESET,
        BOLD + f"  WIND TURBINE STRUCTURAL ANALYSIS  —  {results['site_name']}".center(W) + RESET,
        BOLD + '═' * W + RESET,
        '',
        BOLD + CYAN + '  ◆ SITE CONDITIONS' + RESET,
        SEP,
        row('Mean Wind Speed',        f"{results['mean_wind_speed']:.2f}",       'm/s'),
        row('Turbulence Intensity',   f"{results['turbulence_intensity']:.4f}",  '—'),
        row('Air Density',            f"{results['air_density']:.3f}",           'kg/m³'),
        row('Terrain Category',       results['terrain_category'],               '(IEC)'),
        '',
        BOLD + CYAN + '  ◆ TURBINE & TOWER PROPERTIES' + RESET,
        SEP,
        row('Rotor Diameter',         f"{results['rotor_diameter']:.1f}",        'm'),
        row('Hub Height',             f"{results['hub_height']:.1f}",            'm'),
        row('Tower Outer Diameter',   f"{results['outer_diameter']:.3f}",        'm'),
        row('Wall Thickness',         f"{results['wall_thickness']*1000:.1f}",   'mm'),
        row('Cross-Section Area',     f"{results['cross_section_area']:.5f}",    'm²'),
        row('Section Modulus Z',      f"{results['section_modulus']:.5f}",       'm³'),
        row('Yield Strength f_y',     f"{results['yield_strength']/1e6:.0f}",    'MPa'),
        '',
        BOLD + CYAN + '  ◆ STRUCTURAL ANALYSIS RESULTS' + RESET,
        SEP,
        row('Design (Rated) Thrust',  f"{results['design_thrust']/1e3:.1f}",     'kN'),
        row('Tower Self-Weight',      f"{results['tower_self_weight']/1e3:.1f}", 'kN'),
        row('Tower Base Bending Moment', f"{results['tower_base_bending_moment']/1e6:.3f}", 'MNm'),
        '',
        row('Maximum Bending Stress', f"{results['bending_stress']/1e6:.2f}",   'MPa'),
        row('Axial Compressive Stress',f"{results['axial_stress']/1e6:.2f}",    'MPa'),
        row('Combined Stress σ_c',    f"{results['combined_stress']/1e6:.2f}",  'MPa'),
        '',
        BOLD + CYAN + '  ◆ DESIGN CHECK  (f_d = f_y / γ_M)' + RESET,
        SEP,
        row('Safety Factor γ_M',      f"{results['safety_factor']:.3f}",        '—'),
        row('Design Strength f_d',    f"{results['design_strength']/1e6:.2f}",  'MPa'),
        row('Utilisation Ratio U',    f"{util:.4f}",                            '—'),
        '',
        BOLD + status_colour +
        f"  {'✔  DESIGN STATUS : PASS' if status == 'PASS' else '✘  DESIGN STATUS : FAIL  — Section overstressed. Review required.'}".center(W)
        + RESET,
        '',
    ]

    if status == 'FAIL':
        lines += [
            YELLOW + '  Recommended actions:' + RESET,
            '    1. Increase tower wall thickness  (current: '
            f"{results['wall_thickness']*1000:.0f} mm)",
            '    2. Increase tower outer diameter  (current: '
            f"{results['outer_diameter']:.2f} m)",
            '    3. Verify rated thrust value in input JSON',
            '    4. Reduce safety factor only if load analysis justifies it',
            '',
        ]

    lines.append(BOLD + '═' * W + RESET)
    lines.append('')

    print('\n'.join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# ALL-IN-ONE WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_outputs(results: dict, output_dir: str,
                         input_file: str = 'site_input.json') -> dict:
    """
    Generate all output files and print console summary.

    Returns dict with paths to each output file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    output_paths = {}

    output_paths['wind_load_profile']            = plot_wind_load_profile(results, output_dir)
    output_paths['bending_moment_distribution']  = plot_bending_moment(results, output_dir)
    output_paths['stress_distribution']          = plot_stress_distribution(results, output_dir)
    output_paths['results_summary_csv']          = save_results_csv(results, output_dir)
    output_paths['run_log']                      = append_run_log(results, input_file, output_dir)

    print_console_summary(results)

    print(f"\n  Output files written to: {output_dir}/")
    for name, path in output_paths.items():
        print(f"    → {path}")
    print()

    return output_paths
