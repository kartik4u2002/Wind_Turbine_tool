function check = structural_check(tower, wind_results, design)
%STRUCTURAL_CHECK  Preliminary structural integrity check for tower cross-section.
%
%  Models the tower as a cantilever beam and evaluates:
%    - Cross-section properties (CHS: Circular Hollow Section)
%    - Tower self-weight (uniform cross-section assumption)
%    - Bending stress at base:  sigma_b = M_base / Z
%    - Axial stress at base:    sigma_a = W_tower / A
%    - Combined stress:         sigma_c = sigma_b + sigma_a  (conservative)
%    - Utilisation ratio:       U = sigma_c / (f_y / gamma_M)
%
%  Usage:
%    check = structural_check(tower, wind_results, design);
%
%  Inputs:
%    tower        - struct with fields: outer_diameter, wall_thickness,
%                   youngs_modulus, yield_strength, hub_height
%    wind_results - output of wind_load_calc()
%    design       - struct with fields: safety_factor
%
%  Output check struct:
%    section       - CHS geometric properties
%    W_tower       - tower self-weight [N]
%    sigma_b       - bending stress at base [Pa]
%    sigma_a       - axial compressive stress at base [Pa]
%    sigma_c       - combined stress at base [Pa]
%    f_d           - design strength = f_y / gamma_M [Pa]
%    utilization   - utilisation ratio U [-]
%    status        - 'PASS' or 'FAIL'
%    sigma_b_prof  - bending stress profile along height [Pa]
%    sigma_a_prof  - axial stress profile along height [Pa]
%    sigma_c_prof  - combined stress profile along height [Pa]
%
%  Author:  Wind Turbine Structural Analysis Tool  v1.0

    % ── CHS cross-section properties ──────────────────────────────────────────
    D = tower.outer_diameter;
    t = tower.wall_thickness;
    d = D - 2*t;     % inner diameter [m]

    if d <= 0
        error('structural_check:invalidGeometry', ...
              ['Wall thickness (%.1f mm) × 2 exceeds outer diameter (%.0f mm). ' ...
               'Check tower dimensions.'], t*1000, D*1000);
    end

    A = pi/4 * (D^2 - d^2);           % cross-sectional area [m^2]
    I = pi/64 * (D^4 - d^4);          % second moment of area [m^4]
    Z = I / (D/2);                     % elastic section modulus [m^3]

    section.outer_diameter  = D;
    section.inner_diameter  = d;
    section.wall_thickness  = t;
    section.area            = A;
    section.moment_of_inertia = I;
    section.section_modulus = Z;

    % ── Tower self-weight (uniform cross-section, conservative) ───────────────
    rho_steel  = 7850;     % kg/m^3
    g          = 9.81;     % m/s^2
    H          = tower.hub_height;
    W_tower    = rho_steel * A * H * g;    % [N]

    % ── Stresses at tower base ────────────────────────────────────────────────
    M_base  = wind_results.M_base_total;
    sigma_b = M_base / Z;                  % bending stress [Pa]
    sigma_a = W_tower / A;                 % axial compressive stress [Pa]
    sigma_c = sigma_b + sigma_a;           % combined (conservative) [Pa]

    % ── Design check ──────────────────────────────────────────────────────────
    gamma_M  = design.safety_factor;
    f_y      = tower.yield_strength;
    f_d      = f_y / gamma_M;             % design strength [Pa]
    U        = sigma_c / f_d;             % utilisation ratio

    if U <= 1.0
        status = 'PASS';
    else
        status = 'FAIL';
    end

    % ── Stress profiles along tower height ────────────────────────────────────
    heights = wind_results.heights;
    M_prof  = wind_results.M_profile;

    sigma_b_prof = M_prof / Z;                                          % [Pa]
    remaining    = max((H - heights) / H, 0);
    sigma_a_prof = (W_tower * remaining) / A;                           % [Pa]
    sigma_c_prof = sigma_b_prof + sigma_a_prof;                         % [Pa]

    % ── Assemble output ────────────────────────────────────────────────────────
    check.section       = section;
    check.W_tower       = W_tower;
    check.sigma_b       = sigma_b;
    check.sigma_a       = sigma_a;
    check.sigma_c       = sigma_c;
    check.f_d           = f_d;
    check.utilization   = U;
    check.status        = status;
    check.sigma_b_prof  = sigma_b_prof;
    check.sigma_a_prof  = sigma_a_prof;
    check.sigma_c_prof  = sigma_c_prof;

    fprintf('\n  Structural Check Results:\n');
    fprintf('    Section:    D=%.3f m, t=%.1f mm, A=%.5f m^2, Z=%.5f m^3\n', ...
            D, t*1000, A, Z);
    fprintf('    Tower wt:   %.3f MN\n', W_tower/1e6);
    fprintf('    sigma_b:    %.2f MPa\n', sigma_b/1e6);
    fprintf('    sigma_a:    %.2f MPa\n', sigma_a/1e6);
    fprintf('    sigma_c:    %.2f MPa\n', sigma_c/1e6);
    fprintf('    f_d:        %.2f MPa  (f_y/gamma_M = %.0f/%.2f)\n', ...
            f_d/1e6, f_y/1e6, gamma_M);
    fprintf('    U:          %.4f\n', U);
    fprintf('    STATUS:     %s\n', status);
end
