clear all, close all

disp('1. Covariance function and hyperparameters')
covfunc = {@covProd, {@covPeriodic, @covSEiso}};
hyp.cov = [-0.5 0 0 2 0];
fprintf('Periodic: ell = %.4f, p = %.4f, sf = %.4f\n', exp(hyp.cov(1:3)));
fprintf('SEiso:    ell = %.4f, sf = %.4f\n', exp(hyp.cov(4:5)));

disp('2. Dense grid of inputs in [-5, 5]')
n = 500;
xs = linspace(-5, 5, n)';

disp('3. Prior covariance matrix and samples')
K = feval(covfunc{:}, hyp.cov, xs);
L = chol(K + 1e-7*eye(n))';   % small addition for numerical stability
f = L * gpml_randn(0.1, n, 3);  % 3 functions drawn from the prior

figure; plot(xs, f, 'LineWidth', 1.2);
xlabel('x'); ylabel('f(x)'); title('Samples from the prior: covPeriodic \times covSEiso');
legend('sample 1', 'sample 2', 'sample 3', 'Location', 'best');

disp('4. Samples from periodic, SE and product')
fper = chol(covPeriodic(hyp.cov(1:3), xs) + 1e-7*eye(n))' * gpml_randn(0.2, n, 1);
fse  = chol(covSEiso(hyp.cov(4:5), xs) + 1e-7*eye(n))' * gpml_randn(0.3, n, 1);
figure; hold on;
plot(xs, fper, '--', 'LineWidth', 1.5);
plot(xs, fse, ':', 'LineWidth', 1.5);
plot(xs, L * gpml_randn(0.4, n, 1), 'k', 'LineWidth', 1.5);
xlabel('x'); ylabel('f(x)');
legend('periodic', 'SE', 'product', 'Location', 'best');
title('Samples from periodic, SE and product priors');