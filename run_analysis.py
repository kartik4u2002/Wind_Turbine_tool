#!/usr/bin/env python3
"""
run_analysis.py
---------------
Main entry point for the Wind Turbine Structural Analysis Tool.

Usage:
    python run_analysis.py --input site_input.json
    python run_analysis.py --input site_input.json --output-dir results/
    python run_analysis.py --input site_input.json --verbose

Exit codes:
    0 — Analysis completed, design PASS
    1 — Analysis completed, design FAIL  (check output for details)
    2 — Input validation error           (fix JSON and rerun)
    3 — Internal error                   (see run_log.txt)
"""

import sys
import io
import json

# ── Force UTF-8 stdout on Windows to support Unicode console output ──────────
# Windows terminals default to CP1252 which cannot encode box-drawing characters.
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except AttributeError:
        pass  # already wrapped or in a non-standard environment
import logging
import argparse
from datetime import datetime
from pathlib import Path

# ── Tool version ───────────────────────────────────────────────────────────────
__version__ = '1.0.0'
TOOL_NAME   = 'Wind Turbine Structural Analysis Tool'

# ── Add project root to path so sub-packages resolve correctly ────────────────
sys.path.insert(0, str(Path(__file__).parent))

from python.input_validator  import validate_input
from python.structural_calcs import run_full_analysis
from python.output_generator  import generate_all_outputs


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool, log_dir: str = 'output') -> None:
    """
    Configure root logger:
      - Console handler : INFO (or DEBUG if --verbose)
      - File handler    : DEBUG (always, for traceability)
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / 'run_log.txt'

    level_console = logging.DEBUG if verbose else logging.INFO

    # Root logger
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level_console)
    ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))

    # File handler (append mode — each run adds its session)
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s | %(name)-35s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    ))

    root.addHandler(ch)
    root.addHandler(fh)

    logging.info("=" * 70)
    logging.info("RUN START  %s  |  v%s", datetime.now().isoformat(timespec='seconds'),
                 __version__)
    logging.info("=" * 70)


logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# INPUT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_input_json(filepath: str) -> dict:
    """
    Load and parse a site_input.json file.

    Raises clear messages for common engineer mistakes (file not found,
    bad JSON syntax, wrong encoding).
    """
    path = Path(filepath)
    if not path.exists():
        print(f"\n  ERROR: Input file not found: '{filepath}'")
        print(f"  Hint : Check the path. Example: python run_analysis.py --input site_input.json\n")
        sys.exit(2)

    if path.suffix.lower() != '.json':
        print(f"\n  ERROR: Expected a .json input file, got: '{path.suffix}'")
        print(f"  Hint : Provide the site JSON file, e.g. --input site_input.json\n")
        sys.exit(2)

    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"\n  ERROR: Could not parse '{filepath}' — invalid JSON syntax.")
        print(f"  Detail: {e}")
        print(f"  Hint  : Use a JSON validator (e.g. https://jsonlint.com) to find the error.\n")
        sys.exit(2)
    except UnicodeDecodeError:
        print(f"\n  ERROR: '{filepath}' contains non-UTF-8 characters.")
        print(f"  Hint : Save the file as UTF-8 in your text editor.\n")
        sys.exit(2)

    logger.info("Loaded input file: %s", filepath)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# CLI ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='run_analysis.py',
        description=(
            f'{TOOL_NAME}  v{__version__}\n\n'
            'Performs site-specific wind load calculations and preliminary structural\n'
            'integrity checks for wind turbine towers using a cantilever beam model.\n\n'
            'Inputs  : JSON site configuration file\n'
            'Outputs : Console summary, plots (PNG), CSV results, run log'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Examples:\n'
            '  python run_analysis.py --input site_input.json\n'
            '  python run_analysis.py --input site_input.json --output-dir results/\n'
            '  python run_analysis.py --input site_input.json --verbose\n\n'
            'Generate SCADA-based input:\n'
            '  python data/generate_scada_data.py\n'
            '  python python/input_generator.py --scada data/T1.csv --site MySite\n'
        ),
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        metavar='FILE',
        help='Path to site_input.json (required)',
    )
    parser.add_argument(
        '--output-dir', '-o',
        default='output',
        metavar='DIR',
        help='Directory for output files (default: output/)',
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable DEBUG-level logging to console',
    )
    parser.add_argument(
        '--version', action='version',
        version=f'%(prog)s {__version__}',
    )
    return parser


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    """
    Run the analysis pipeline.

    Returns
    -------
    int — exit code  (0=PASS, 1=FAIL design, 2=input error, 3=internal error)
    """
    # ── Parse arguments ───────────────────────────────────────────────────────
    args   = build_parser().parse_args()
    setup_logging(args.verbose, args.output_dir)

    print(f"\n  {TOOL_NAME}  v{__version__}")
    print(f"  {'─' * (len(TOOL_NAME) + len(__version__) + 3)}")
    print(f"  Input file  : {args.input}")
    print(f"  Output dir  : {args.output_dir}/")
    print(f"  Timestamp   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── Load input ────────────────────────────────────────────────────────────
    print("  [1/4] Loading and validating input ...", flush=True)
    logger.info("Step 1: Load input JSON")

    try:
        data = load_input_json(args.input)
    except SystemExit:
        raise
    except Exception as exc:
        logger.exception("Unexpected error loading input")
        print(f"\n  INTERNAL ERROR: {exc}\n  See run_log.txt for details.\n")
        return 3

    # ── Validate inputs ───────────────────────────────────────────────────────
    logger.info("Step 2: Validate inputs")

    try:
        is_valid, errors, warnings = validate_input(data)
    except Exception as exc:
        logger.exception("Unexpected error during validation")
        print(f"\n  INTERNAL ERROR during validation: {exc}\n")
        return 3

    # Print warnings (non-blocking)
    for w in warnings:
        print(f"  ⚠  {w}")
        logger.warning(w)

    # Print errors (blocking)
    if not is_valid:
        print(f"\n  ✘  Input validation FAILED — {len(errors)} error(s) found:\n")
        for i, err in enumerate(errors, 1):
            print(f"  [{i}] {err}")
        print(
            f"\n  Fix the above issues in '{args.input}' and rerun the analysis.\n"
        )
        logger.error("Input validation failed with %d error(s).", len(errors))
        return 2

    print(f"  ✔  Validation passed"
          + (f"  ({len(warnings)} advisory warning(s) — see above)" if warnings else ""))

    # ── Run structural analysis ───────────────────────────────────────────────
    print("\n  [2/4] Running structural analysis ...", flush=True)
    logger.info("Step 3: Run structural analysis")

    try:
        results = run_full_analysis(
            site    = data['site'],
            turbine = data['turbine'],
            tower   = data['tower'],
            design  = data['design'],
        )
    except Exception as exc:
        logger.exception("Error during structural analysis")
        print(f"\n  INTERNAL ERROR during analysis: {exc}")
        print(f"  Please check your input values and consult run_log.txt.\n")
        return 3

    logger.info("Analysis complete. Utilisation = %.4f  Status = %s",
                results['utilization_ratio'], results['design_status'])

    # ── Generate outputs ──────────────────────────────────────────────────────
    print("\n  [3/4] Generating output files ...", flush=True)
    logger.info("Step 4: Generate outputs")

    try:
        generate_all_outputs(results, args.output_dir, input_file=args.input)
    except Exception as exc:
        logger.exception("Error during output generation")
        print(f"\n  WARNING: Output generation error: {exc}")
        print(f"  Analysis results are still valid — check run_log.txt.\n")
        # Non-fatal: still report exit code from design status

    # ── Final status ──────────────────────────────────────────────────────────
    print("  [4/4] Analysis complete.\n")
    logger.info("RUN END — status=%s", results['design_status'])

    return 0 if results['design_status'] == 'PASS' else 1


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    sys.exit(main())
