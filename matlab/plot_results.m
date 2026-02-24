function plot_results(wind_results, check_results, site_name, output_dir)
%PLOT_RESULTS  Generate engineering result plots for wind turbine tower analysis.
%
%  Creates three figures:
%    1. wind_load_profile.png          - Wind speed and pressure vs height
%    2. bending_moment_distribution.png - Bending moment along tower height
%    3. stress_distribution.png        - Stress components vs height
%
%  Usage:
%    plot_results(wind_results, check_results, 'Bangalore_Site_01', 'output/')
%
%  Author:  Wind Turbine Structural Analysis Tool  v1.0

    if nargin < 4
        output_dir = 'output';
    end
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end

    heights  = wind_results.heights;
    hub_h    = max(heights);

    % Corporate colour palette
    c_blue   = [0, 75, 141]   / 255;
    c_orange = [232, 119, 34] / 255;
    c_green  = [0, 136, 75]   / 255;
    c_red    = [204, 0, 0]    / 255;
    c_grey   = [100, 100, 100]/ 255;

    status_colour = c_green;
    if strcmp(check_results.status, 'FAIL')
        status_colour = c_red;
    end

    % ── FIGURE 1: Wind Load Profile ───────────────────────────────────────────
    fig1 = figure('Name', 'Wind Load Profile', 'Visible', 'off');
    set(fig1, 'Units', 'centimeters', 'Position', [0 0 25 16]);

    subplot(1,2,1);
    plot(wind_results.V_profile, heights, 'Color', c_blue, 'LineWidth', 2); hold on;
    yline(hub_h, '--', 'Color', c_orange, 'LineWidth', 1.5, ...
          'Label', sprintf('Hub (%.0fm)', hub_h));
    xlabel('Wind Speed  [m/s]');
    ylabel('Height above ground  [m]');
    title('Wind Speed Profile  V(z)');
    grid on; box on;
    xlim([0 max(wind_results.V_profile)*1.1]);
    ylim([0 hub_h*1.05]);

    subplot(1,2,2);
    plot(wind_results.q_profile, heights, 'Color', c_orange, 'LineWidth', 2); hold on;
    yline(hub_h, '--', 'Color', c_orange, 'LineWidth', 1.5);
    xlabel('Dynamic Pressure  [Pa]');
    title('Dynamic Pressure  q(z)');
    grid on; box on;
    ylim([0 hub_h*1.05]);

    sgtitle(sprintf('Wind Load Profile — %s\nV_{hub} = %.2f m/s', ...
            site_name, wind_results.V_profile(end)), ...
            'FontSize', 12, 'FontWeight', 'bold');

    exportgraphics(fig1, fullfile(output_dir, 'wind_load_profile.png'), ...
                   'Resolution', 150);
    fprintf('  Saved: %s/wind_load_profile.png\n', output_dir);
    close(fig1);

    % ── FIGURE 2: Bending Moment Distribution ────────────────────────────────
    fig2 = figure('Name', 'Bending Moment', 'Visible', 'off');
    set(fig2, 'Units', 'centimeters', 'Position', [0 0 16 18]);

    M_MNm = wind_results.M_profile / 1e6;
    M_base_MNm = wind_results.M_base_total / 1e6;

    area(M_MNm, heights, 'FaceColor', c_blue, 'FaceAlpha', 0.15, ...
         'EdgeColor', c_blue, 'LineWidth', 2.5);
    hold on;
    yline(hub_h, '--', 'Color', c_orange, 'LineWidth', 1.5);
    xline(M_base_MNm, ':', 'Color', c_red, 'LineWidth', 1.2, ...
          'Label', sprintf('M_{base}=%.2f MNm', M_base_MNm));

    xlabel('Bending Moment  [MNm]');
    ylabel('Height above ground  [m]');
    title(sprintf('Bending Moment Distribution\nM_{base} = %.3f MNm', M_base_MNm));
    grid on; box on;
    xlim([0 M_base_MNm * 1.15]);
    ylim([0 hub_h * 1.05]);

    sgtitle(sprintf('Cantilever BM Diagram — %s', site_name), ...
            'FontSize', 11, 'FontWeight', 'bold');

    exportgraphics(fig2, fullfile(output_dir, 'bending_moment_distribution.png'), ...
                   'Resolution', 150);
    fprintf('  Saved: %s/bending_moment_distribution.png\n', output_dir);
    close(fig2);

    % ── FIGURE 3: Stress Distribution ────────────────────────────────────────
    fig3 = figure('Name', 'Stress Distribution', 'Visible', 'off');
    set(fig3, 'Units', 'centimeters', 'Position', [0 0 18 18]);

    sig_b = check_results.sigma_b_prof / 1e6;
    sig_a = check_results.sigma_a_prof / 1e6;
    sig_c = check_results.sigma_c_prof / 1e6;
    f_d   = check_results.f_d          / 1e6;
    f_y   = check_results.section.outer_diameter;    % placeholder — f_y from tower struct

    plot(sig_b, heights, 'Color', c_blue,   'LineWidth', 2.0, ...
         'DisplayName', '\sigma_b  Bending');  hold on;
    plot(sig_a, heights, '--', 'Color', c_orange, 'LineWidth', 2.0, ...
         'DisplayName', '\sigma_a  Axial');
    plot(sig_c, heights, 'Color', [0.1 0.1 0.1], 'LineWidth', 2.5, ...
         'DisplayName', '\sigma_c  Combined');
    xline(f_d, '-.', 'Color', status_colour, 'LineWidth', 1.8, ...
          'Label', sprintf('f_d = %.1f MPa', f_d), 'LabelVerticalAlignment', 'top');

    xlabel('Stress  [MPa]');
    ylabel('Height above ground  [m]');
    title(sprintf('Stress Profile  |  U = %.3f  |  %s', ...
          check_results.utilization, check_results.status), ...
          'Color', status_colour, 'FontWeight', 'bold');
    legend('Location', 'SouthEast');
    grid on; box on;
    xlim([0, max(sig_c) * 1.15]);
    ylim([0, hub_h * 1.05]);

    sgtitle(sprintf('Stress Distribution — %s', site_name), ...
            'FontSize', 11, 'FontWeight', 'bold');

    exportgraphics(fig3, fullfile(output_dir, 'stress_distribution.png'), ...
                   'Resolution', 150);
    fprintf('  Saved: %s/stress_distribution.png\n', output_dir);
    close(fig3);
end
