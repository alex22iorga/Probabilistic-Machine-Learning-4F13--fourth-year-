clear all, close all

load cw1e.mat % gives x (n x 2) and y (n x 1)

disp('Check the data range, mean and std of y')
[n, D] = size(x)
min(x), max(x)
mean(y), std(y)
no
disp('Plot the raw data')
[X1, X2] = meshgrid(unique(x(:,1)), unique(x(:,2)));
Y = griddata(x(:,1), x(:,2), y, X1, X2);
figure; surf(X1, X2, Y, 'FaceAlpha', 0.85, 'EdgeColor', 'none');
shading interp; colorbar; view(-30, 25);
xlabel('x_1'); ylabel('x_2'); zlabel('y'); title('Raw data');

disp('Build the test inputs')
[a, b] = meshgrid(linspace(-3, 3, 50), linspace(-3, 3, 50));
xs = [a(:) b(:)];

disp('1. GP with covSEard')

disp('1.1 Mean, Covariance, Likelihood')
meanfunc1 = [];
covfunc1 = @covSEard; % hyp.cov = [log(ell1), log(ell2), log(sf)]
likfunc1 = @likGauss; % Gaussian likelihood

disp('1.2 Initialise the hyperparameter struct')
hyp1 = struct('mean', [], 'cov', [0 0 0], 'lik', log(0.1*std(y)));
nlml1_initial = gp(hyp1, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.3 Optimise')
hyp21 = minimize(hyp1, @gp, -2000, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);

disp('1.4 Make Predictions')
[mu1 s21] = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y, xs);

disp('1.5 Hyperparameters and nlml')
fprintf('ell1 = %.4f, ell2 = %.4f, sf = %.4f, sn = %.4f\n', exp(hyp21.cov), exp(hyp21.lik));
nlml1 = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.6 Data fit and complexity terms of nlml')
L1 = chol(feval(covfunc1, hyp21.cov, x) + exp(2*hyp21.lik)*eye(n));
datafit1 = 0.5 * y' * (L1 \ (L1' \ y))   % 1/2 y' Ky^-1 y
complexity1 = sum(log(diag(L1)))        % 1/2 log|Ky|

disp('1.7 Plot')
figure; mesh(a, b, reshape(mu1, size(a))); hold on;
plot3(x(:,1), x(:,2), y, 'k+');
xlabel('x_1'); ylabel('x_2'); zlabel('y'); title('Predictive mean, covSEard');

disp('2. GP with covSum of two covSEard')

disp('2.1 Mean, Covariance, Likelihood')
meanfunc2 = [];
covfunc2 = {@covSum, {@covSEard, @covSEard}}; % hyp.cov = [log(ell1), log(ell2), log(sf)] for each component
likfunc2 = @likGauss; % Gaussian likelihood

disp('2.2 Initialise the hyperparameter struct (random, to break the symmetry)')
rng(0);
hyp2 = struct('mean', [], 'cov', 0.1*randn(6,1), 'lik', log(0.1*std(y)));
nlml2_initial = gp(hyp2, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y)

disp('2.3 Optimise')
hyp22 = minimize(hyp2, @gp, -2000, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y);

disp('2.4 Make Predictions')
[mu2 s22] = gp(hyp22, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y, xs);

disp('2.5 Hyperparameters and nlml')
fprintf('Component 1: ell1 = %.4f, ell2 = %.4f, sf = %.4f\n', exp(hyp22.cov(1:3)));
fprintf('Component 2: ell1 = %.4f, ell2 = %.4f, sf = %.4f\n', exp(hyp22.cov(4:6)));
fprintf('sn = %.4f\n', exp(hyp22.lik));
nlml2 = gp(hyp22, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y)

disp('2.6 Data fit and complexity terms of nlml')
L2 = chol(feval(covfunc2{:}, hyp22.cov, x) + exp(2*hyp22.lik)*eye(n));
datafit2 = 0.5 * y' * (L2 \ (L2' \ y))   % 1/2 y' Ky^-1 y
complexity2 = sum(log(diag(L2)))        % 1/2 log|Ky|

disp('2.7 Plot')
figure; mesh(a, b, reshape(mu2, size(a))); hold on;
plot3(x(:,1), x(:,2), y, 'k+');
xlabel('x_1'); ylabel('x_2'); zlabel('y'); title('Predictive mean, covSum');

disp('Summary (constant term n/2 log(2pi) is the same for both)')

disp('Initial Data fit and complexity terms of nlml')
L1_initial = chol(feval(covfunc1, hyp1.cov, x) + exp(2*hyp1.lik)*eye(n));
datafit1_initial = 0.5 * y' * (L1_initial \ (L1_initial' \ y)); 
complexity1_initial = sum(log(diag(L1_initial)));

L2_initial = chol(feval(covfunc2{:}, hyp2.cov, x) + exp(2*hyp2.lik)*eye(n));
datafit2_initial = 0.5 * y' * (L2_initial \ (L2_initial' \ y)); 
complexity2_initial = sum(log(diag(L2_initial)));

disp('Hyperparameters')
fprintf('covSEard before: ell1 = %.4f, ell2 = %.4f, sf = %.4f, sn = %.4f\n', exp(hyp1.cov), exp(hyp1.lik));
fprintf('covSEard after:  ell1 = %.4f, ell2 = %.4f, sf = %.4f, sn = %.4f\n', exp(hyp21.cov), exp(hyp21.lik));
fprintf('covSum before: comp 1: ell1 = %.4f, ell2 = %.4f, sf = %.4f | comp 2: ell1 = %.4f, ell2 = %.4f, sf = %.4f | sn = %.4f\n', exp(hyp2.cov), exp(hyp2.lik));
fprintf('covSum after:  comp 1: ell1 = %.4f, ell2 = %.4f, sf = %.4f | comp 2: ell1 = %.4f, ell2 = %.4f, sf = %.4f | sn = %.4f\n', exp(hyp22.cov), exp(hyp22.lik));

disp('nlml and its terms')
fprintf('covSEard before: nlml = %.4f, data fit = %.4f, complexity = %.4f\n', nlml1_initial, datafit1_initial, complexity1_initial);
fprintf('covSEard after:  nlml = %.4f, data fit = %.4f, complexity = %.4f\n', nlml1, datafit1, complexity1);
fprintf('covSum before:   nlml = %.4f, data fit = %.4f, complexity = %.4f\n', nlml2_initial, datafit2_initial, complexity2_initial);
fprintf('covSum after:    nlml = %.4f, data fit = %.4f, complexity = %.4f\n', nlml2, datafit2, complexity2);
fprintf('Difference in nlml (after): %.4f\n', nlml1 - nlml2);

disp('Check for sn')
log(0.1*std(y))