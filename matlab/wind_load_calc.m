function results = wind_load_calc(site, turbine, tower)
%WIND_LOAD_CALC  Wind load calculations for wind turbine tower.
%
%  Implements the same engineering models as python/structural_calcs.py.
%  This MATLAB version is provided for engineers who prefer to verify or
%  extend the calculations in a MATLAB environment (e.g. Simulink, FAST/OpenFAST
%  co-simulation, or in-house MATLAB design tools).
%
%  Usage:
%    site    = struct('mean_wind_speed', 7.6, 'air_density', 1.225, ...
%                     'terrain_category', 'II', 'turbulence_intensity', 0.15);
%    turbine = struct('rotor_diameter', 130, 'hub_height', 120, ...
%                     'rated_thrust', 1.2e6);
%    tower   = struct('outer_diameter', 4.5, 'wall_thickness', 0.035, ...
%                     'youngs_modulus', 210e9, 'yield_strength', 355e6);
%    results = wind_load_calc(site, turbine, tower);
%
%  Engineering model:
%    - Power-law wind speed profile (IEC 61400-1)
%    - Dynamic pressure: q(z) = 0.5 * rho * V(z)^2
%    - Rotor thrust as design point load at hub height
%    - Distributed drag on cylindrical tower shell (analytical integration)
%
%  Author:  Wind Turbine Structural Analysis Tool  v1.0
%  Date:    2026
%  Ref:     IEC 61400-1 Ed.4; EN 1993-1-1

    % ── Terrain roughness exponent (power-law, IEC 61400-1) ──────────────────
    alpha = terrain_exponent(site.terrain_category);

    % ── Discretise height from 0 to hub height ────────────────────────────────
    N       = 100;
    heights = linspace(0, turbine.hub_height, N);   % [m]

    % Avoid zero height for profile computation
    z_eval  = max(heights, 1.0);

    % ── Wind speed profile V(z) = V_hub * (z/H)^alpha ────────────────────────
    V_profile = site.mean_wind_speed * (z_eval / turbine.hub_height).^alpha;   % [m/s]

    % ── Dynamic pressure profile q(z) = 0.5 * rho * V(z)^2 ──────────────────
    q_profile = 0.5 * site.air_density * V_profile.^2;                         % [Pa]

    % ── Rotor swept area ──────────────────────────────────────────────────────
    A_rotor = pi / 4 * turbine.rotor_diameter^2;                               % [m^2]

    % ── Operating thrust at mean wind speed (for reference only) ─────────────
    Ct_operating = 0.8;      % typical below-rated thrust coefficient
    F_operating  = 0.5 * Ct_operating * site.air_density * A_rotor ...
                   * site.mean_wind_speed^2;                                    % [N]

    % ── Design thrust (rated = maximum aerodynamic load) ─────────────────────
    F_design = turbine.rated_thrust;                                            % [N]

    % ── Bending moment distribution M(z) = F * (H - z) ───────────────────────
    M_profile = F_design * (turbine.hub_height - heights);                      % [Nm]
    M_profile = max(M_profile, 0);

    % ── Tower drag moment (analytical integration) ────────────────────────────
    % M_drag = Cd * D * 0.5*rho*V_hub^2 * H^2 / (2*alpha+2)
    Cd_tower = 0.7;
    q_hub    = 0.5 * site.air_density * site.mean_wind_speed^2;
    M_drag   = Cd_tower * tower.outer_diameter * q_hub ...
               * turbine.hub_height^2 / (2*alpha + 2);                         % [Nm]

    % ── Total base bending moment ─────────────────────────────────────────────
    M_base_thrust = F_design * turbine.hub_height;                              % [Nm]
    M_base_total  = M_base_thrust + M_drag;                                     % [Nm]

    % ── Assemble results structure ────────────────────────────────────────────
    results.heights         = heights;
    results.V_profile       = V_profile;
    results.q_profile       = q_profile;
    results.M_profile       = M_profile;
    results.A_rotor         = A_rotor;
    results.F_design        = F_design;
    results.F_operating     = F_operating;
    results.M_base_thrust   = M_base_thrust;
    results.M_drag          = M_drag;
    results.M_base_total    = M_base_total;
    results.alpha           = alpha;

    fprintf('  Wind Load Calc:\n');
    fprintf('    Design thrust    : %.1f kN\n', F_design/1e3);
    fprintf('    M_base (thrust)  : %.3f MNm\n', M_base_thrust/1e6);
    fprintf('    M_base (drag)    : %.4f MNm\n', M_drag/1e6);
    fprintf('    M_base (total)   : %.3f MNm\n', M_base_total/1e6);
end


function alpha = terrain_exponent(category)
%TERRAIN_EXPONENT  IEC 61400-1 power-law roughness exponent.
    switch upper(strtrim(category))
        case 'I',   alpha = 0.10;
        case 'II',  alpha = 0.15;
        case 'III', alpha = 0.20;
        case 'IV',  alpha = 0.30;
        otherwise
            warning('wind_load_calc:unknownTerrain', ...
                    "Unknown terrain category '%s'. Using II (alpha=0.15).", category);
            alpha = 0.15;
    end
end
