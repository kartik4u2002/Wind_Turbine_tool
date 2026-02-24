%RUN_MATLAB_ANALYSIS  Main MATLAB script for wind turbine tower structural analysis.
%
%  Reads site_input.json from the project root (or a specified path),
%  runs wind load and structural calculations, prints a summary, and
%  generates plots.
%
%  All engineering logic is implemented in the companion MATLAB functions:
%    wind_load_calc.m    — wind profile, pressure, moments
%    structural_check.m  — section properties, stresses, utilisation
%    plot_results.m      — engineering plots
%
%  Prerequisites:
%    - MATLAB R2020b or later (uses jsondecode, exportgraphics)
%    - Add the matlab/ directory to MATLAB path, or run from project root
%
%  Usage:
%    run_matlab_analysis            % uses site_input.json in current directory
%    run_matlab_analysis('path/to/custom_input.json')
%
%  Author:  Wind Turbine Structural Analysis Tool  v1.0
%  Date:    2026

function run_matlab_analysis(input_file, output_dir)

    if nargin < 1
        input_file = 'site_input.json';
    end
    if nargin < 2
        output_dir = 'output';
    end

    fprintf('\n%s\n', repmat('=', 1, 65));
    fprintf('  Wind Turbine Structural Analysis Tool  |  MATLAB Engine\n');
    fprintf('%s\n\n', repmat('=', 1, 65));

    % ── Load and parse input JSON ─────────────────────────────────────────────
    fprintf('  Loading input: %s\n', input_file);
    if ~isfile(input_file)
        error('run_matlab_analysis:fileNotFound', ...
              "Input file not found: '%s'", input_file);
    end

    raw  = fileread(input_file);
    data = jsondecode(raw);

    % ── Map JSON to structs ───────────────────────────────────────────────────
    site    = data.site;
    turbine = data.turbine;
    tower   = data.tower;
    design  = data.design;

    % Attach hub_height to tower struct (needed by structural_check)
    tower.hub_height = turbine.hub_height;

    % ── Run wind load calculations ────────────────────────────────────────────
    fprintf('  Running wind load calculations ...\n');
    wind_res = wind_load_calc(site, turbine, tower);

    % ── Run structural check ──────────────────────────────────────────────────
    fprintf('  Running structural check ...\n');
    check = structural_check(tower, wind_res, design);

    % ── Console summary ───────────────────────────────────────────────────────
    fprintf('\n%s\n', repmat('-', 1, 65));
    fprintf('  RESULTS SUMMARY\n');
    fprintf('%s\n', repmat('-', 1, 65));
    fprintf('  Site                  : %s\n',  site.name);
    fprintf('  Mean Wind Speed       : %.2f m/s\n', site.mean_wind_speed);
    fprintf('  Turbulence Intensity  : %.4f\n',     site.turbulence_intensity);
    fprintf('%s\n', repmat('-', 1, 65));
    fprintf('  Tower Base BM         : %.3f MNm\n', wind_res.M_base_total/1e6);
    fprintf('  Bending Stress        : %.2f MPa\n', check.sigma_b/1e6);
    fprintf('  Axial Stress          : %.2f MPa\n', check.sigma_a/1e6);
    fprintf('  Combined Stress       : %.2f MPa\n', check.sigma_c/1e6);
    fprintf('  Design Strength f_d   : %.2f MPa\n', check.f_d/1e6);
    fprintf('  Utilisation Ratio     : %.4f\n',     check.utilization);

    if strcmp(check.status, 'PASS')
        fprintf('  DESIGN STATUS         : PASS  ✔\n');
    else
        fprintf('  DESIGN STATUS         : FAIL  ✘  (review required)\n');
    end
    fprintf('%s\n\n', repmat('-', 1, 65));

    % ── Generate plots ────────────────────────────────────────────────────────
    fprintf('  Generating plots ...\n');
    plot_results(wind_res, check, site.name, output_dir);

    fprintf('\n  Analysis complete. Output files in: %s/\n\n', output_dir);
end
