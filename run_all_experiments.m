function outputs = run_all_experiments(mode, sections)
%RUN_ALL_EXPERIMENTS Reproducible experiments for the Grassmann barycenter paper.
%
% outputs = run_all_experiments("quick") runs a lightweight verification.
% outputs = run_all_experiments("full") runs the settings used in the paper.
% outputs = run_all_experiments("quick", "scalability") runs selected sections.

if nargin == 0
    mode = "quick";
end
if nargin < 2
    sections = "all";
end
mode = string(mode);
if ~ismember(mode, ["quick", "full"])
    error('mode must be "quick" or "full".');
end
sections = string(sections);

root = fileparts(mfilename('fullpath'));
result_dir = fullfile(root, 'results');
figure_dir = fullfile(root, 'figures');
if ~exist(result_dir, 'dir'), mkdir(result_dir); end
if ~exist(figure_dir, 'dir'), mkdir(figure_dir); end

rng(20260610, 'twister');
fprintf('Running Grassmann barycenter experiments in %s mode.\n', mode);

outputs = struct();
if should_run_section(sections, "distance_bounds")
    outputs.distance_bounds = experiment_distance_bounds(mode, figure_dir, result_dir);
end
if should_run_section(sections, "local_spectrum")
    outputs.local_spectrum = experiment_local_spectrum(mode, figure_dir, result_dir);
end
if should_run_section(sections, "hybrid")
    outputs.hybrid = experiment_hybrid(mode, figure_dir, result_dir);
end
if should_run_section(sections, "retraction")
    outputs.retraction = experiment_retraction(mode, figure_dir, result_dir);
end
if should_run_section(sections, "scalability")
    outputs.scalability = experiment_scalability(mode, figure_dir, result_dir);
end
if should_run_section(sections, "solver_benchmark")
    outputs.solver_benchmark = experiment_solver_benchmark(mode, figure_dir, result_dir);
end
if should_run_section(sections, "expanded_scalability")
    outputs.expanded_scalability = experiment_expanded_scalability(mode, figure_dir, result_dir);
end
if should_run_section(sections, "application_subspaces")
    outputs.application_subspaces = experiment_application_subspaces(mode, figure_dir, result_dir);
end

save(fullfile(result_dir, 'experiment_results.mat'), 'outputs', '-v7.3');
fprintf('All experiments completed. Results: %s\n', result_dir);
end

function tf = should_run_section(sections, name)
tf = any(sections == "all") || any(sections == name);
end

function out = experiment_distance_bounds(mode, figure_dir, result_dir)
fprintf('\n[1/8] Distance bounds and local asymptotics\n');
if mode == "quick"
    p_values = [2, 5, 10];
    radii = linspace(0.02, 0.85, 35);
    trials = 80;
else
    p_values = [2, 5, 10, 20, 50];
    radii = linspace(0.01, 0.95, 80);
    trials = 500;
end

rows = [];
max_global_violation = 0;
max_local_violation = 0;
max_envelope_violation = 0;
for p = p_values
    for dc = radii
        for t = 1:trials
            weights = rand(p, 1);
            weights = weights / norm(weights);
            s = dc * weights;
            theta = asin(s);
            dg = norm(theta);
            exact_local_upper = asin(dc);
            isotropic_value = sqrt(p) * asin(dc / sqrt(p));
            max_global_violation = max(max_global_violation, ...
                max([dc - dg, dg - (pi/2)*dc, 0]));
            max_local_violation = max(max_local_violation, dg - exact_local_upper);
            max_envelope_violation = max(max_envelope_violation, ...
                max([isotropic_value - dg, dg - exact_local_upper, 0]));
            rows(end+1, :) = [p, dc, dg, exact_local_upper, isotropic_value]; %#ok<AGROW>
        end
    end
end

T = array2table(rows, 'VariableNames', ...
    {'p', 'd_c', 'd_g', 'asin_upper', 'isotropic_exact'});
writetable(T, fullfile(result_dir, 'distance_bounds.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1050 420]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
plot(radii, radii, 'k-', 'LineWidth', 1.5, 'DisplayName', 'd_c'); hold on;
plot(radii, asin(radii), 'r-', 'LineWidth', 1.8, 'DisplayName', 'asin(d_c)');
plot(radii, (pi/2)*radii, 'k--', 'LineWidth', 1.2, ...
    'DisplayName', '(\pi/2)d_c');
for p = p_values
    plot(radii, sqrt(p)*asin(radii/sqrt(p)), 'LineWidth', 1.2, ...
        'DisplayName', sprintf('isotropic, p=%d', p));
end
xlabel('Chordal distance d_c'); ylabel('Distance value');
title('Exact and asymptotic distance comparisons'); grid on; legend('Location', 'northwest');

nexttile;
for p = p_values
    exact_iso = sqrt(p)*asin(radii/sqrt(p));
    cubic_iso = radii .* (1 + radii.^2/(6*p));
    rel = abs(exact_iso - cubic_iso) ./ exact_iso;
    loglog(radii, rel, 'LineWidth', 1.5, 'DisplayName', sprintf('p=%d', p)); hold on;
end
xlabel('d_c'); ylabel('Relative truncation error');
title('Isotropic cubic approximation'); grid on; legend('Location', 'southeast');
exportgraphics(f, fullfile(figure_dir, 'distance_bounds.pdf'), 'ContentType', 'vector');
close(f);

out = struct('max_global_violation', max_global_violation, ...
    'max_local_violation', max_local_violation, ...
    'max_envelope_violation', max_envelope_violation, 'samples', height(T));
fprintf('  Maximum bound violation: %.3e\n', ...
    max([max_global_violation, max_local_violation, max_envelope_violation]));
end

function out = experiment_local_spectrum(mode, figure_dir, result_dir)
fprintf('\n[2/8] Local Hessian spectrum and optimal fixed step\n');
if mode == "quick"
    n = 16; p = 3; N = 20; sigma = 0.35; scan_iter = 18;
else
    n = 24; p = 4; N = 50; sigma = 0.45; scan_iter = 30;
end
[center, data] = generate_data(n, p, N, sigma, false);
X_a2 = chordal_mean(data);
[X_star, base_info] = solve_mean(X_a2, data, ...
    struct('alpha', 1, 'max_iter', 300, 'tol', 1e-12, ...
    'map', "exp", 'backtracking', true));

[H, lambda] = explicit_hessian(X_star, data, 2e-5);
lambda_min = min(lambda);
lambda_max = max(lambda);
alpha_opt = 2 / (lambda_min + lambda_max);
alpha_crit = 2 / lambda_max;
rho_opt = (lambda_max - lambda_min) / (lambda_max + lambda_min);

direction = tangent_random(X_star);
X0 = grassmann_exp(X_star, 0.08 * direction / norm(direction, 'fro'));
alpha_grid = linspace(max(0.15, 0.35*alpha_opt), min(1.05*alpha_crit, 2.8), 45);
final_residual = nan(size(alpha_grid));
observed_rate = nan(size(alpha_grid));
for j = 1:numel(alpha_grid)
    [~, info] = solve_mean(X0, data, ...
        struct('alpha', alpha_grid(j), 'max_iter', scan_iter, 'tol', 0, ...
        'map', "exp", 'backtracking', false));
    final_residual(j) = info.residual(end);
    observed_rate(j) = tail_rate(info.residual);
end
[~, idx] = min(observed_rate);
alpha_observed = alpha_grid(idx);

T = table(alpha_grid(:), final_residual(:), observed_rate(:), ...
    'VariableNames', {'alpha', 'final_residual', 'observed_rate'});
writetable(T, fullfile(result_dir, 'local_spectrum_scan.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1050 420]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
plot(lambda, 'o-', 'LineWidth', 1.2, 'MarkerSize', 3); grid on;
xlabel('Eigenvalue index'); ylabel('\lambda');
title(sprintf('Projected finite-difference Hessian, d=%d', numel(lambda)));
nexttile;
semilogy(alpha_grid, final_residual, 'o-', 'LineWidth', 1.3, 'MarkerSize', 3); hold on;
xline(alpha_opt, 'r--', 'LineWidth', 1.6, 'Label', '\alpha_{opt}');
xline(alpha_crit, 'k:', 'LineWidth', 1.5, 'Label', '\alpha_{crit}');
xlabel('\alpha'); ylabel('Final gradient norm'); grid on;
title('Fixed-step local scan');
exportgraphics(f, fullfile(figure_dir, 'local_spectrum.pdf'), 'ContentType', 'vector');
close(f);

out = struct('n', n, 'p', p, 'N', N, 'sigma', sigma, ...
    'lambda_min', lambda_min, 'lambda_max', lambda_max, ...
    'alpha_opt', alpha_opt, 'alpha_crit', alpha_crit, ...
    'rho_opt', rho_opt, 'alpha_observed', alpha_observed, ...
    'hessian_symmetry_error', norm(H-H', 'fro')/max(norm(H, 'fro'), eps), ...
    'reference_iterations', base_info.iterations, ...
    'center_distance', grassmann_distance(center, X_star));
save(fullfile(result_dir, 'local_spectrum_summary.mat'), '-struct', 'out');
fprintf('  Spectrum [%.6f, %.6f], alpha_opt %.6f, observed %.6f\n', ...
    lambda_min, lambda_max, alpha_opt, alpha_observed);
end

function out = experiment_hybrid(mode, figure_dir, result_dir)
fprintf('\n[3/8] Hybrid initialization and safeguarded acceleration\n');
if mode == "quick"
    n = 20; p = 3; N = 25; sigmas = [0.25, 0.45]; repeats = 3;
else
    n = 35; p = 5; N = 60; sigmas = [0.20, 0.35, 0.50, 0.65]; repeats = 50;
end

rows = [];
representative = repmat(struct('name', "", 'residual', []), 4, 1);
for sidx = 1:numel(sigmas)
    sigma = sigmas(sidx);
    for rep = 1:repeats
        [~, data] = generate_data(n, p, N, sigma, true);
        Xcold = orth(randn(n, p));
        Xa2 = chordal_mean(data);
        [Xref, ~] = solve_mean(Xa2, data, ...
            struct('alpha', 1, 'max_iter', 400, 'tol', 1e-12, ...
            'map', "exp", 'backtracking', true));
        lambda = sampled_spectrum(Xref, data, 3e-5, 12);
        alpha_opt = 2 / (min(lambda) + max(lambda));
        alpha_opt = min(alpha_opt, 1.8);

        configs = {
            'random start', Xcold, 1.0, false;
            'random start spectral', Xcold, alpha_opt, false;
            'A2 baseline', Xa2, 1.0, false;
            'A2 spectral Armijo', Xa2, alpha_opt, true
        };
        for c = 1:size(configs, 1)
            tic;
            [Xsol, info] = solve_mean(configs{c,2}, data, ...
                struct('alpha', configs{c,3}, 'max_iter', 180, 'tol', 1e-9, ...
                'map', "qr", 'backtracking', configs{c,4}));
            elapsed = toc;
            rows(end+1, :) = [sigma, rep, c, alpha_opt, info.iterations, ...
                info.residual(end), grassmann_distance(Xsol, Xref), elapsed, ...
                double(info.converged)]; %#ok<AGROW>
            if rep == 1 && sidx == numel(sigmas)
                representative(c).name = configs{c,1};
                representative(c).residual = info.residual;
            end
        end
    end
end
T = array2table(rows, 'VariableNames', {'sigma', 'repeat', 'method_id', ...
    'alpha_opt', 'iterations', 'final_residual', 'distance_to_reference', ...
    'time_seconds', 'converged'});
names = ["random start", "random start spectral", "A2 baseline", "A2 spectral Armijo"];
T.method = names(T.method_id)';
writetable(T, fullfile(result_dir, 'hybrid_results.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 720 460]);
for c = 1:numel(representative)
    semilogy(0:numel(representative(c).residual)-1, representative(c).residual, ...
        'LineWidth', 1.6, 'DisplayName', representative(c).name); hold on;
end
xlabel('Iteration'); ylabel('Gradient norm'); grid on;
title(sprintf('Representative high-dispersion run, \\sigma=%.2f', sigmas(end)));
legend('Location', 'southwest');
exportgraphics(f, fullfile(figure_dir, 'hybrid_convergence.pdf'), 'ContentType', 'vector');
close(f);

out = struct();
out.settings = struct('n', n, 'p', p, 'N', N, 'sigmas', sigmas, 'repeats', repeats);
out.summary = groupsummary(T, {'sigma', 'method'}, {'mean', 'std'}, ...
    {'iterations', 'final_residual', 'distance_to_reference', 'time_seconds', 'converged'});
writetable(out.summary, fullfile(result_dir, 'hybrid_summary.csv'));
end

function out = experiment_retraction(mode, figure_dir, result_dir)
fprintf('\n[4/8] Exponential map versus QR retraction\n');
rng(20260614, 'twister');
if mode == "quick"
    n = 30; p = 4; N = 30;
else
    n = 70; p = 8; N = 80;
end
[~, data] = generate_data(n, p, N, 0.4, false);
X0 = chordal_mean(data);
maps = ["exp", "qr"];
rows = zeros(2, 4);
histories = cell(2, 1);
for j = 1:2
    tic;
    [X, info] = solve_mean(X0, data, ...
        struct('alpha', 1.35, 'max_iter', 80, 'tol', 1e-10, ...
        'map', maps(j), 'backtracking', true));
    elapsed = toc;
    orth_error = norm(X'*X-eye(p), 'fro');
    rows(j, :) = [info.iterations, info.residual(end), orth_error, elapsed];
    histories{j} = info.residual;
end
T = array2table(rows, 'VariableNames', ...
    {'iterations', 'final_residual', 'orthogonality_error', 'time_seconds'});
T.map = maps';
writetable(T, fullfile(result_dir, 'retraction_comparison.csv'));

max_len = max(cellfun(@numel, histories));
H = nan(max_len, numel(maps));
for j = 1:numel(maps)
    H(1:numel(histories{j}), j) = histories{j}(:);
end
iter = (0:max_len-1)';
history_table = array2table([iter, H], 'VariableNames', {'iteration', 'exp_residual', 'qr_residual'});
writetable(history_table, fullfile(result_dir, 'retraction_histories.csv'));

common_len = min(numel(histories{1}), numel(histories{2}));
residual_difference = abs(histories{1}(1:common_len) - histories{2}(1:common_len));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 980 410]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile; hold on;
exp_color = [0.0000 0.2745 0.5451];
qr_color = [0.8500 0.3250 0.0980];
semilogy(0:numel(histories{1})-1, histories{1}, '-', ...
    'Color', exp_color, 'LineWidth', 2.0, 'DisplayName', 'exponential map');
semilogy(0:numel(histories{2})-1, histories{2}, 's', ...
    'Color', qr_color, 'LineStyle', 'none', 'LineWidth', 1.2, ...
    'MarkerSize', 5, 'MarkerFaceColor', 'w', 'DisplayName', 'QR retraction');
xlabel('Iteration'); ylabel('Gradient norm (log scale)'); grid on;
set(gca, 'YMinorGrid', 'on');
all_residuals = [histories{1}(:); histories{2}(:)];
ylim([0.5*min(all_residuals), 2*max(all_residuals)]);
title('Residual trajectories (semilog-y)');
legend('Location', 'southwest');

nexttile;
diff_floor = 1e-16;
semilogy(0:common_len-1, max(residual_difference, diff_floor), 'o-', ...
    'Color', [0.2000 0.2000 0.2000], 'LineWidth', 1.3, ...
    'MarkerSize', 4, 'MarkerFaceColor', [0.2000 0.2000 0.2000]);
hold on;
yline(1e-12, ':', '10^{-12}', 'Color', [0.4500 0.4500 0.4500], ...
    'LabelHorizontalAlignment', 'left', 'LabelVerticalAlignment', 'bottom');
xlabel('Iteration'); ylabel('|r_{exp} - r_{qr}|');
grid on; set(gca, 'YMinorGrid', 'on');
ylim([diff_floor, max(1e-10, 5*max(residual_difference))]);
title('Residual difference (numerical scale)');
exportgraphics(f, fullfile(figure_dir, 'retraction_comparison.pdf'), 'ContentType', 'vector');
close(f);
out = T;
end

function out = experiment_scalability(mode, figure_dir, result_dir)
fprintf('\n[5/8] Scalability\n');
rng(20260615, 'twister');
if mode == "quick"
    n_values = [20, 40, 80, 160, 320, 640, 1000]; p = 3; N = 20; repeats = 2;
else
    n_values = [160, 320, 640, 1000, 1500]; p = 5; N = 50; repeats = 50;
end
rows = [];
for n = n_values
    for rep = 1:repeats
        [~, data] = generate_data(n, p, N, 0.35, true);
        Xcold = orth(randn(n, p));
        Xa2 = chordal_mean(data);
        configs = {'random start', Xcold, 1.0; 'A2 start', Xa2, 1.05};
        for c = 1:2
            tic;
            [~, info] = solve_mean(configs{c,2}, data, ...
                struct('alpha', configs{c,3}, 'max_iter', 120, 'tol', 1e-8, ...
                'map', "qr", 'backtracking', true));
            elapsed = toc;
            rows(end+1, :) = [n, p*(n-p), rep, c, info.iterations, ...
                info.residual(end), elapsed]; %#ok<AGROW>
        end
    end
end
T = array2table(rows, 'VariableNames', {'n', 'dimension', 'repeat', ...
    'method_id', 'iterations', 'final_residual', 'time_seconds'});
names = ["random start", "A2 start"];
T.method = names(T.method_id)';
writetable(T, fullfile(result_dir, 'scalability.csv'));
S = groupsummary(T, {'n', 'dimension', 'method'}, {'mean', 'std'}, ...
    {'iterations', 'time_seconds'});

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 980 420]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile; hold on;
for c = 1:2
    mask = S.method == names(c);
    errorbar(S.dimension(mask), S.mean_time_seconds(mask), S.std_time_seconds(mask), ...
        'o-', 'LineWidth', 1.6, 'CapSize', 6, 'DisplayName', names(c));
end
xlabel('Manifold dimension p(n-p)');
ylabel('Mean time (s)');
grid on;
legend('Location', 'northwest');
title('Runtime scaling');
nexttile; hold on;
for c = 1:2
    mask = S.method == names(c);
    errorbar(S.dimension(mask), S.mean_iterations(mask), S.std_iterations(mask), ...
        's--', 'LineWidth', 1.6, 'CapSize', 6, 'DisplayName', names(c));
end
xlabel('Manifold dimension p(n-p)');
ylabel('Mean iterations');
grid on;
legend('Location', 'northwest');
title('Iteration counts');
exportgraphics(f, fullfile(figure_dir, 'scalability.pdf'), 'ContentType', 'vector');
close(f);
out = S;
writetable(S, fullfile(result_dir, 'scalability_summary.csv'));
end

function out = experiment_solver_benchmark(mode, figure_dir, result_dir)
fprintf('\n[6/8] Competitive solver benchmark\n');
rng(20260616, 'twister');
if mode == "quick"
    n = 30; p = 4; N = 35; sigmas = [0.30, 0.55]; repeats = 3; multi_starts = 3;
    max_iter = 120; tol = 1e-8;
else
    n = 80; p = 8; N = 100; sigmas = [0.25, 0.45, 0.65]; repeats = 50; multi_starts = 5;
    max_iter = 250; tol = 1e-9;
end

methods = ["RGD-Armijo", "RCG", "RLBFGS", "RTR", "A2-RGD", "A2-Armijo", "random multi-start"];
if manopt_available()
    methods = [methods, "Manopt-CG", "Manopt-TR"];
end

rows = {};
for sidx = 1:numel(sigmas)
    sigma = sigmas(sidx);
    for rep = 1:repeats
        [~, data] = generate_data(n, p, N, sigma, true);
        Xa2 = chordal_mean(data);
        Xcold = orth(randn(n, p));
        [Xref, ~] = solve_mean(Xa2, data, struct('alpha', 1, 'max_iter', 500, ...
            'tol', 1e-12, 'map', "exp", 'backtracking', true));
        lambda = sampled_spectrum(Xref, data, 3e-5, min(16, p*(n-p)));
        alpha_opt = min(2 / (min(lambda) + max(lambda)), 1.8);

        for midx = 1:numel(methods)
            method = methods(midx);
            tic;
            switch method
                case "RGD-Armijo"
                    [Xsol, info] = solve_mean(Xcold, data, struct('alpha', 1, ...
                        'max_iter', max_iter, 'tol', tol, 'map', "qr", 'backtracking', true));
                case "RCG"
                    [Xsol, info] = solve_rcg(Xcold, data, default_solver_opts(max_iter, tol));
                case "RLBFGS"
                    opts = default_solver_opts(max_iter, tol); opts.memory = 7;
                    [Xsol, info] = solve_rlbfgs(Xcold, data, opts);
                case "RTR"
                    opts = default_solver_opts(max_iter, tol); opts.delta0 = 0.25; opts.delta_max = 2.0;
                    [Xsol, info] = solve_rtr(Xcold, data, opts);
                case "A2-RGD"
                    [Xsol, info] = solve_mean(Xa2, data, struct('alpha', 1, ...
                        'max_iter', max_iter, 'tol', tol, 'map', "qr", 'backtracking', true));
                case "A2-Armijo"
                    [Xsol, info] = solve_mean(Xa2, data, struct('alpha', alpha_opt, ...
                        'max_iter', max_iter, 'tol', tol, 'map', "qr", 'backtracking', true));
                case "random multi-start"
                    [Xsol, info] = solve_multistart(data, multi_starts, max_iter, tol);
                case "Manopt-CG"
                    [Xsol, info] = solve_manopt_wrapper(data, Xcold, "cg", max_iter, tol);
                case "Manopt-TR"
                    [Xsol, info] = solve_manopt_wrapper(data, Xcold, "tr", max_iter, tol);
                otherwise
                    error('Unknown benchmark method %s.', method);
            end
            elapsed = toc;
            rows(end+1, :) = {sigma, rep, char(method), info.iterations, ...
                info.residual(end), objective_gradient_value(Xsol, data), ...
                grassmann_distance(Xsol, Xref), elapsed, double(info.converged)}; %#ok<AGROW>
        end
    end
end

T = cell2table(rows, 'VariableNames', {'sigma', 'repeat', 'method', ...
    'iterations', 'final_residual', 'objective', 'distance_to_reference', ...
    'time_seconds', 'converged'});
T = normalize_result_table(T, ...
    {'sigma', 'repeat', 'iterations', 'final_residual', 'objective', ...
     'distance_to_reference', 'time_seconds', 'converged'}, {'method'});
writetable(T, fullfile(result_dir, 'solver_benchmark.csv'));
S = groupsummary(T, {'sigma', 'method'}, {'mean', 'std'}, ...
    {'iterations', 'final_residual', 'objective', 'distance_to_reference', 'time_seconds', 'converged'});
writetable(S, fullfile(result_dir, 'solver_benchmark_summary.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1050 460]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile;
boxchart(categorical(T.method), T.iterations); grid on;
ylabel('Iterations'); title('Solver iteration distribution');
nexttile;
boxchart(categorical(T.method), T.time_seconds); grid on;
ylabel('Time (s)'); title('Solver time distribution');
exportgraphics(f, fullfile(figure_dir, 'solver_benchmark_boxplots.pdf'), 'ContentType', 'vector');
close(f);

out = struct('settings', struct('n', n, 'p', p, 'N', N, 'sigmas', sigmas, ...
    'repeats', repeats, 'multi_starts', multi_starts), 'results', T, 'summary', S);
end

function out = experiment_expanded_scalability(mode, figure_dir, result_dir)
fprintf('\n[7/8] Expanded scalability over n, p, and N\n');
rng(20260617, 'twister');
if mode == "quick"
    configs = [80 5 40; 120 8 40; 120 5 100];
    repeats = 2; max_iter = 100; tol = 1e-7;
else
    configs = [160 5 100; 320 5 100; 640 5 100; 1000 5 100; ...
               320 10 100; 320 20 100; 320 10 250; 320 10 500];
    repeats = 50; max_iter = 180; tol = 1e-8;
end

rows = {};
for cidx = 1:size(configs, 1)
    n = configs(cidx, 1); p = configs(cidx, 2); N = configs(cidx, 3);
    for rep = 1:repeats
        [~, data] = generate_data(n, p, N, 0.35, true);
        Xcold = orth(randn(n, p));
        Xa2 = chordal_mean(data);
        cases = {"Random-start RGD", Xcold, 1.0; "A2-RGD", Xa2, 1.0};
        for j = 1:size(cases, 1)
            tic;
            [~, info] = solve_mean(cases{j,2}, data, struct('alpha', cases{j,3}, ...
                'max_iter', max_iter, 'tol', tol, 'map', "qr", 'backtracking', true));
            elapsed = toc;
            rows(end+1, :) = {n, p, N, p*(n-p), rep, cases{j,1}, ...
                info.iterations, info.residual(end), elapsed, double(info.converged)}; %#ok<AGROW>
        end
    end
end

T = cell2table(rows, 'VariableNames', {'n', 'p', 'N', 'dimension', 'repeat', ...
    'method', 'iterations', 'final_residual', 'time_seconds', 'converged'});
T = normalize_result_table(T, ...
    {'n', 'p', 'N', 'dimension', 'repeat', 'iterations', ...
     'final_residual', 'time_seconds', 'converged'}, {'method'});
writetable(T, fullfile(result_dir, 'expanded_scalability.csv'));
S = groupsummary(T, {'n', 'p', 'N', 'dimension', 'method'}, {'mean', 'std'}, ...
    {'iterations', 'final_residual', 'time_seconds', 'converged'});
writetable(S, fullfile(result_dir, 'expanded_scalability_summary.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1050 430]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
nexttile; hold on;
for method = unique(string(T.method))'
    mask = string(S.method) == method;
    scatter(S.dimension(mask), S.mean_time_seconds(mask), 55, 'filled', ...
        'DisplayName', method);
end
xlabel('Grassmann dimension p(n-p)'); ylabel('Mean time (s)');
title('Time scaling'); grid on; legend('Location', 'northwest');
nexttile; hold on;
for method = unique(string(T.method))'
    mask = string(S.method) == method;
    scatter(S.N(mask), S.mean_time_seconds(mask), 55, 'filled', ...
        'DisplayName', method);
end
xlabel('Sample count N'); ylabel('Mean time (s)');
title('Sample-size scaling'); grid on; legend('Location', 'northwest');
exportgraphics(f, fullfile(figure_dir, 'expanded_scalability.pdf'), 'ContentType', 'vector');
close(f);

out = struct('settings', struct('configs', configs, 'repeats', repeats), ...
    'results', T, 'summary', S);
end

function out = experiment_application_subspaces(mode, figure_dir, result_dir)
fprintf('\n[8/8] Model-reduction subspace averaging\n');
rng(20260618, 'twister');
if mode == "quick"
    n = 120; p = 6; N = 24; repeats = 2;
else
    n = 300; p = 10; N = 80; repeats = 50;
end

data_file = fullfile(fileparts(mfilename('fullpath')), 'data', 'application_subspaces.mat');
if exist(data_file, 'file')
    loaded = load(data_file);
    if isfield(loaded, 'subspaces')
        base_data = loaded.subspaces;
        source = "external-mat";
    else
        error('application_subspaces.mat must contain variable subspaces of size n-by-p-by-N.');
    end
else
    base_data = model_reduction_subspaces(n, p, N);
    source = "generated-heat-equation-snapshots";
end

rows = {};
for rep = 1:repeats
    data = jitter_subspaces(base_data, 0.025);
    Xcold = orth(randn(size(data,1), size(data,2)));
    Xa2 = chordal_mean(data);
    methods = {"Random-start RGD", Xcold; "A2-RGD", Xa2; "A2-RCG", Xa2; "A2-LBFGS", Xa2};
    for j = 1:size(methods, 1)
        tic;
        switch methods{j,1}
            case "Random-start RGD"
                [Xsol, info] = solve_mean(methods{j,2}, data, struct('alpha', 1, ...
                    'max_iter', 200, 'tol', 1e-8, 'map', "qr", 'backtracking', true));
            case "A2-RGD"
                [Xsol, info] = solve_mean(methods{j,2}, data, struct('alpha', 1, ...
                    'max_iter', 200, 'tol', 1e-8, 'map', "qr", 'backtracking', true));
            case "A2-RCG"
                [Xsol, info] = solve_rcg(methods{j,2}, data, default_solver_opts(200, 1e-8));
            case "A2-LBFGS"
                opts = default_solver_opts(200, 1e-8); opts.memory = 7;
                [Xsol, info] = solve_rlbfgs(methods{j,2}, data, opts);
        end
        elapsed = toc;
        rows(end+1, :) = {char(source), rep, methods{j,1}, info.iterations, ...
            info.residual(end), objective_gradient_value(Xsol, data), elapsed, ...
            double(info.converged)}; %#ok<AGROW>
    end
end

T = cell2table(rows, 'VariableNames', {'source', 'repeat', 'method', ...
    'iterations', 'final_residual', 'objective', 'time_seconds', 'converged'});
T = normalize_result_table(T, ...
    {'repeat', 'iterations', 'final_residual', 'objective', 'time_seconds', ...
     'converged'}, {'source', 'method'});
writetable(T, fullfile(result_dir, 'application_subspaces.csv'));
S = groupsummary(T, {'source', 'method'}, {'mean', 'std'}, ...
    {'iterations', 'final_residual', 'objective', 'time_seconds', 'converged'});
writetable(S, fullfile(result_dir, 'application_subspaces_summary.csv'));

f = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 760 430]);
boxchart(categorical(T.method), T.time_seconds); grid on;
ylabel('Time (s)'); title(sprintf('Model-reduction subspaces (%s)', source));
exportgraphics(f, fullfile(figure_dir, 'application_subspaces_boxplot.pdf'), 'ContentType', 'vector');
close(f);

out = struct('source', source, 'results', T, 'summary', S);
end

function [center, data] = generate_data(n, p, N, sigma, anisotropic)
center = orth(randn(n, p));
data = zeros(n, p, N);
for i = 1:N
    Z = tangent_random(center);
    if anisotropic
        scales = linspace(1, 0.15, p);
        Z = Z * diag(scales);
    end
    Z = Z / max(norm(Z, 'fro'), eps);
    radius = sigma * (0.65 + 0.7*rand);
    data(:,:,i) = grassmann_exp(center, radius * Z);
end
end

function V = tangent_random(X)
V = randn(size(X));
V = V - X*(X'*V);
end

function Y = grassmann_exp(X, V)
[U, S, W] = svd(V, 'econ');
s = diag(S);
Y = X*W*diag(cos(s))*W' + U*diag(sin(s))*W';
[Y, ~] = qr(Y, 0);
end

function Y = grassmann_qr(X, V)
[Y, R] = qr(X + V, 0);
d = sign(diag(R)); d(d == 0) = 1;
Y = Y * diag(d);
end

function V = grassmann_log(X, Y)
M = X' * Y;
if rcond(M) < 1e-12
    error('Logarithm is too close to the cut locus.');
end
Z = (Y - X*M) / M;
[U, S, W] = svd(Z, 'econ');
V = U * diag(atan(diag(S))) * W';
V = V - X*(X'*V);
end

function d = grassmann_distance(X, Y)
s = svd(X' * Y);
theta = acos(min(max(s, 0), 1));
d = norm(theta);
end

function [J, G] = objective_gradient(X, data)
[~, ~, N] = size(data);
sum_log = zeros(size(X));
sum_sq = 0;
for i = 1:N
    V = grassmann_log(X, data(:,:,i));
    sum_log = sum_log + V;
    sum_sq = sum_sq + norm(V, 'fro')^2;
end
J = sum_sq / (2*N);
G = -sum_log / N;
end

function X = chordal_mean(data)
[n, p, N] = size(data);
P = zeros(n);
for i = 1:N
    P = P + data(:,:,i)*data(:,:,i)';
end
P = (P + P')/(2*N);
[V, D] = eig(P, 'vector');
[~, idx] = sort(D, 'descend');
X = V(:, idx(1:p));
end

function [X, info] = solve_mean(X, data, opts)
residual = nan(opts.max_iter+1, 1);
objective = nan(opts.max_iter+1, 1);
accepted_alpha = nan(opts.max_iter, 1);
[objective(1), G] = objective_gradient(X, data);
residual(1) = norm(G, 'fro');
converged = residual(1) <= opts.tol;
k = 0;
while ~converged && k < opts.max_iter
    k = k + 1;
    alpha = opts.alpha;
    descent = -G;
    if opts.backtracking
        slope = norm(G, 'fro')^2;
        while alpha > 1e-8
            Xt = apply_map(X, alpha*descent, opts.map);
            Jt = objective_gradient(Xt, data);
            if Jt <= objective(k) - 1e-4*alpha*slope
                break;
            end
            alpha = 0.5*alpha;
        end
    end
    X = apply_map(X, alpha*descent, opts.map);
    accepted_alpha(k) = alpha;
    [objective(k+1), G] = objective_gradient(X, data);
    residual(k+1) = norm(G, 'fro');
    converged = residual(k+1) <= opts.tol;
    if ~isfinite(residual(k+1)) || residual(k+1) > 1e6
        break;
    end
end
info = struct('iterations', k, 'converged', converged, ...
    'residual', residual(1:k+1), 'objective', objective(1:k+1), ...
    'accepted_alpha', accepted_alpha(1:k));
end

function opts = default_solver_opts(max_iter, tol)
opts = struct('max_iter', max_iter, 'tol', tol, 'map', "qr", ...
    'alpha0', 1.0, 'c1', 1e-4, 'tau', 0.5, 'memory', 7, ...
    'delta0', 0.25, 'delta_max', 2.0, 'fd_step', 2e-5);
end

function [X, info] = solve_rcg(X, data, opts)
[J, G] = objective_gradient(X, data);
D = -G;
residual = nan(opts.max_iter+1, 1);
objective = nan(opts.max_iter+1, 1);
residual(1) = norm(G, 'fro'); objective(1) = J;
k = 0; converged = residual(1) <= opts.tol;
while ~converged && k < opts.max_iter
    k = k + 1;
    if inner_product(G, D) >= -1e-12 * max(inner_product(G, G), eps)
        D = -G;
    end
    alpha = armijo_direction(X, data, J, G, D, opts.alpha0, opts);
    Xnew = apply_map(X, alpha*D, opts.map);
    [Jnew, Gnew] = objective_gradient(Xnew, data);
    Gt = project_tangent(Xnew, G);
    Dt = project_tangent(Xnew, D);
    y = Gnew - Gt;
    beta = max(0, inner_product(Gnew, y) / max(inner_product(G, G), eps));
    D = -Gnew + beta * Dt;
    X = Xnew; J = Jnew; G = Gnew;
    residual(k+1) = norm(G, 'fro'); objective(k+1) = J;
    converged = residual(k+1) <= opts.tol;
end
info = struct('iterations', k, 'converged', converged, ...
    'residual', residual(1:k+1), 'objective', objective(1:k+1));
end

function [X, info] = solve_rlbfgs(X, data, opts)
[J, G] = objective_gradient(X, data);
S = {}; Y = {}; RHO = [];
residual = nan(opts.max_iter+1, 1);
objective = nan(opts.max_iter+1, 1);
residual(1) = norm(G, 'fro'); objective(1) = J;
k = 0; converged = residual(1) <= opts.tol;
while ~converged && k < opts.max_iter
    k = k + 1;
    D = -lbfgs_apply_inverse(G, S, Y, RHO);
    if inner_product(G, D) >= -1e-12 * max(inner_product(G, G), eps)
        D = -G;
        S = {}; Y = {}; RHO = [];
    end
    alpha = armijo_direction(X, data, J, G, D, opts.alpha0, opts);
    step = alpha * D;
    Xnew = apply_map(X, step, opts.map);
    [Jnew, Gnew] = objective_gradient(Xnew, data);
    S = cellfun(@(V) project_tangent(Xnew, V), S, 'UniformOutput', false);
    Y = cellfun(@(V) project_tangent(Xnew, V), Y, 'UniformOutput', false);
    snew = project_tangent(Xnew, step);
    ynew = Gnew - project_tangent(Xnew, G);
    sy = inner_product(snew, ynew);
    if sy > 1e-12 * max(norm(snew, 'fro') * norm(ynew, 'fro'), eps)
        S{end+1} = snew; %#ok<AGROW>
        Y{end+1} = ynew; %#ok<AGROW>
        RHO(end+1) = 1 / sy; %#ok<AGROW>
        if numel(S) > opts.memory
            S = S(2:end); Y = Y(2:end); RHO = RHO(2:end);
        end
    end
    X = Xnew; J = Jnew; G = Gnew;
    residual(k+1) = norm(G, 'fro'); objective(k+1) = J;
    converged = residual(k+1) <= opts.tol;
end
info = struct('iterations', k, 'converged', converged, ...
    'residual', residual(1:k+1), 'objective', objective(1:k+1));
end

function [X, info] = solve_rtr(X, data, opts)
delta = opts.delta0;
[J, G] = objective_gradient(X, data);
residual = nan(opts.max_iter+1, 1);
objective = nan(opts.max_iter+1, 1);
residual(1) = norm(G, 'fro'); objective(1) = J;
k = 0; converged = residual(1) <= opts.tol;
while ~converged && k < opts.max_iter
    k = k + 1;
    eta = truncated_cg(X, data, G, delta, opts);
    Heta = hessian_vector(X, data, eta, opts.fd_step);
    predicted = -inner_product(G, eta) - 0.5 * inner_product(eta, Heta);
    if predicted <= 0 || ~isfinite(predicted)
        eta = -min(delta / max(norm(G, 'fro'), eps), 1) * G;
        Heta = hessian_vector(X, data, eta, opts.fd_step);
        predicted = -inner_product(G, eta) - 0.5 * inner_product(eta, Heta);
    end
    Xtrial = apply_map(X, eta, opts.map);
    [Jtrial, Gtrial] = objective_gradient(Xtrial, data);
    rho = (J - Jtrial) / max(predicted, eps);
    if rho < 0.25
        delta = 0.25 * delta;
    elseif rho > 0.75 && abs(norm(eta, 'fro') - delta) <= 1e-8
        delta = min(2 * delta, opts.delta_max);
    end
    if rho > 0.1
        X = Xtrial; J = Jtrial; G = Gtrial;
    end
    residual(k+1) = norm(G, 'fro'); objective(k+1) = J;
    converged = residual(k+1) <= opts.tol;
end
info = struct('iterations', k, 'converged', converged, ...
    'residual', residual(1:k+1), 'objective', objective(1:k+1));
end

function eta = truncated_cg(X, data, G, delta, opts)
eta = zeros(size(G));
r = G;
d = -r;
rr = inner_product(r, r);
for j = 1:50
    Hd = hessian_vector(X, data, d, opts.fd_step);
    dHd = inner_product(d, Hd);
    if dHd <= 0
        eta = boundary_step(eta, d, delta);
        return;
    end
    alpha = rr / max(dHd, eps);
    eta_next = eta + alpha * d;
    if norm(eta_next, 'fro') >= delta
        eta = boundary_step(eta, d, delta);
        return;
    end
    eta = eta_next;
    r = r + alpha * Hd;
    rr_next = inner_product(r, r);
    if sqrt(rr_next) <= min(0.5, sqrt(norm(G, 'fro'))) * norm(G, 'fro')
        return;
    end
    beta = rr_next / max(rr, eps);
    d = -r + beta * d;
    rr = rr_next;
end
end

function eta = boundary_step(eta, d, delta)
a = inner_product(d, d);
b = 2 * inner_product(eta, d);
c = inner_product(eta, eta) - delta^2;
tau = (-b + sqrt(max(b^2 - 4*a*c, 0))) / max(2*a, eps);
eta = eta + tau * d;
end

function D = lbfgs_apply_inverse(G, S, Y, RHO)
q = G;
m = numel(S);
alpha = zeros(m, 1);
for i = m:-1:1
    alpha(i) = RHO(i) * inner_product(S{i}, q);
    q = q - alpha(i) * Y{i};
end
if m > 0
    sy = inner_product(S{m}, Y{m});
    yy = inner_product(Y{m}, Y{m});
    gamma = sy / max(yy, eps);
else
    gamma = 1;
end
r = gamma * q;
for i = 1:m
    beta = RHO(i) * inner_product(Y{i}, r);
    r = r + S{i} * (alpha(i) - beta);
end
D = r;
end

function [Xbest, info_best] = solve_multistart(data, starts, max_iter, tol)
best_obj = inf; Xbest = []; info_best = [];
for s = 1:starts
    X0 = orth(randn(size(data,1), size(data,2)));
    [X, info] = solve_mean(X0, data, struct('alpha', 1, 'max_iter', max_iter, ...
        'tol', tol, 'map', "qr", 'backtracking', true));
    obj = objective_gradient_value(X, data);
    if obj < best_obj
        best_obj = obj; Xbest = X; info_best = info;
    end
end
end

function [X, info] = solve_manopt_wrapper(data, X0, method, max_iter, tol)
if ~manopt_available()
    error('Manopt is not available on the MATLAB path.');
end
[n, p, ~] = size(data);
problem.M = grassmannfactory(n, p);
problem.cost = @(X) objective_gradient_value(X, data);
problem.egrad = @(X) objective_gradient_egrad(X, data);
options.maxiter = max_iter;
options.tolgradnorm = tol;
options.verbosity = 0;
switch method
    case "cg"
        [X, ~, stats] = conjugategradient(problem, X0, options);
    case "tr"
        [X, ~, stats] = trustregions(problem, X0, options);
    otherwise
        error('Unknown Manopt method.');
end
[~, G] = objective_gradient(X, data);
residual = arrayfun(@(s) getfield_with_default(s, 'gradnorm', NaN), stats(:)); %#ok<GFLD>
if isempty(residual) || all(isnan(residual))
    residual = norm(G, 'fro');
end
info = struct('iterations', numel(stats)-1, 'converged', norm(G, 'fro') <= tol, ...
    'residual', residual(:), 'objective', []);
end

function tf = manopt_available()
tf = exist('grassmannfactory', 'file') == 2 && ...
     exist('conjugategradient', 'file') == 2 && ...
     exist('trustregions', 'file') == 2;
end

function alpha = armijo_direction(X, data, J, G, D, alpha0, opts)
alpha = alpha0;
slope = -inner_product(G, D);
if slope <= 0
    alpha = 0;
    return;
end
while alpha > 1e-10
    Xt = apply_map(X, alpha*D, opts.map);
    Jt = objective_gradient_value(Xt, data);
    if Jt <= J - opts.c1 * alpha * slope
        return;
    end
    alpha = opts.tau * alpha;
end
end

function Hv = hessian_vector(X, data, V, fd_step)
Xp = grassmann_exp(X, fd_step * V);
Xm = grassmann_exp(X, -fd_step * V);
[~, Gp] = objective_gradient(Xp, data);
[~, Gm] = objective_gradient(Xm, data);
Hv = (project_tangent(X, Gp) - project_tangent(X, Gm)) / (2 * fd_step);
Hv = project_tangent(X, Hv);
end

function J = objective_gradient_value(X, data)
[J, ~] = objective_gradient(X, data);
end

function E = objective_gradient_egrad(X, data)
[~, G] = objective_gradient(X, data);
E = G;
end

function val = getfield_with_default(s, name, default)
if isfield(s, name)
    val = s.(name);
else
    val = default;
end
end

function T = normalize_result_table(T, numeric_vars, string_vars)
for j = 1:numel(numeric_vars)
    name = numeric_vars{j};
    if iscell(T.(name))
        T.(name) = cell2mat(T.(name));
    end
end
for j = 1:numel(string_vars)
    name = string_vars{j};
    if iscell(T.(name))
        T.(name) = string(T.(name));
    else
        T.(name) = string(T.(name));
    end
end
end

function Y = apply_map(X, V, map_name)
if map_name == "exp"
    Y = grassmann_exp(X, V);
elseif map_name == "qr"
    Y = grassmann_qr(X, V);
else
    error('Unknown map.');
end
end

function [H, lambda] = explicit_hessian(X, data, fd_step)
[n, p] = size(X);
[Xperp, ~] = qr(null(X'), 0);
q = n-p;
d = q*p;
H = zeros(d);
for j = 1:d
    E = zeros(q, p);
    E(j) = 1;
    V = Xperp*E;
    Xp = grassmann_exp(X, fd_step*V);
    Xm = grassmann_exp(X, -fd_step*V);
    [~, Gp] = objective_gradient(Xp, data);
    [~, Gm] = objective_gradient(Xm, data);
    Hv = (project_tangent(X, Gp) - project_tangent(X, Gm))/(2*fd_step);
    H(:, j) = reshape(Xperp'*Hv, [], 1);
end
H = (H + H')/2;
lambda = sort(eig(H));
end

function lambda = sampled_spectrum(X, data, fd_step, samples)
lambda = zeros(samples, 1);
for j = 1:samples
    V = tangent_random(X);
    V = V / norm(V, 'fro');
    Xp = grassmann_exp(X, fd_step*V);
    Xm = grassmann_exp(X, -fd_step*V);
    [~, Gp] = objective_gradient(Xp, data);
    [~, Gm] = objective_gradient(Xm, data);
    Hv = (project_tangent(X, Gp) - project_tangent(X, Gm))/(2*fd_step);
    lambda(j) = sum(V.*Hv, 'all');
end
lambda = sort(lambda);
end

function V = project_tangent(X, Z)
V = Z - X*(X'*Z);
end

function v = inner_product(A, B)
v = sum(A .* B, 'all');
end

function data = model_reduction_subspaces(n, p, N)
grid = linspace(0, 1, n)';
modes = zeros(n, max(3*p, p+6));
for j = 1:size(modes, 2)
    modes(:, j) = sin(pi*j*grid) + 0.25*cos(pi*(j+1)*grid);
end
[Q, ~] = qr(modes, 0);
data = zeros(n, p, N);
for i = 1:N
    t = (i-1) / max(N-1, 1);
    coeff = zeros(size(Q,2), p);
    for j = 1:p
        coeff(j, j) = 1;
        coeff(p+j, j) = 0.35*sin(2*pi*t + 0.4*j);
        coeff(2*p+j, j) = 0.20*cos(3*pi*t + 0.2*j);
    end
    [Xi, ~] = qr(Q * coeff + 0.02 * randn(n, p), 0);
    data(:,:,i) = Xi;
end
end

function data = jitter_subspaces(base_data, sigma)
[n, p, N] = size(base_data);
data = zeros(n, p, N);
for i = 1:N
    X = base_data(:,:,i);
    V = tangent_random(X);
    V = sigma * V / max(norm(V, 'fro'), eps);
    data(:,:,i) = grassmann_exp(X, V);
end
end

function rate = tail_rate(residual)
r = residual(isfinite(residual) & residual > 1e-10);
if numel(r) < 5
    rate = inf;
    return;
end
start = max(2, numel(r)-5);
ratios = r(start:end)./r(start-1:end-1);
rate = median(ratios);
end
