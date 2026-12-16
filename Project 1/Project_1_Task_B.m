clear all, close all

load cw1a.mat % gives x and y

disp('Check min and max of the data range')
min(x), max(x)

disp('Mean of y (is a zero mean reasonable?)')
mean(y)

disp('Shape of x')
[n, D] = size(x);

disp('Build the test inputs')
margin = 0.3 * (max(x) - min(x)); % extend by 30% of the range each side
xs = linspace(min(x) - margin, max(x) + margin, 200)';

disp('Starting hyperparameters')
fprintf('Initial: ell = %.4f, sf = %.4f, sn = %.4f\n', 0.5, std(y), 0.1*std(y));

disp('1. GP with strict zero mean')

disp('1.1 Mean, Covariance, Likelihood')
meanfunc1 = [];
covfunc1 = @covSEiso; % Squared Exponental covariance function
likfunc1 = @likGauss; % Gaussian likelihood

disp('1.2 Initialise the hyperparameter strut')
hyp1 = struct('mean', [], 'cov', [log(0.5), log(std(y))], 'lik', log(0.1*std(y)));
nlml1_initial = gp(hyp1, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.3 Optimise')
hyp21 = minimize(hyp1, @gp, -100, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);

disp('1.4 Make Predictions')
[mu1 s21] = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y, xs);

disp('1.5 Hyperparameters and nlml')
fprintf('ell = %.4f, sf = %.4f, sn = %.4f\n', exp(hyp21.cov), exp(hyp21.lik));
nlml1 = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.6 Plot')
f1 = [mu1+2*sqrt(s21); flipdim(mu1-2*sqrt(s21),1)];
figure; hold on; 
fill([xs; flipdim(xs,1)], f1, [7 7 7]/8)
plot(xs, mu1); plot(x, y, '+')
xlabel('x'); ylabel('y'); title('Zero mean, covSEiso');
legend('95% predictive interval', 'mean', 'data', 'Location', 'best');

disp('1.7 Contour map of nlml over ell and sn (sf optimised at each point)')
hypB2 = minimize(struct('mean', [], 'cov', [0 0], 'lik', -1), @gp, -200, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);   % Additional Point from Task B
[t1 t2] = meshgrid(linspace(log(0.05), log(20), 40), linspace(log(0.02), log(2), 40));
nlml_opt = zeros(size(t1));
prior.cov = {{@priorDelta}; []}; prior.lik = {{@priorDelta}};   % fix ell and sn, free sf
infD = {@infPrior, @infGaussLik, prior};
for i = 1:numel(t1)
    h = hyp1; h.cov(1) = t1(i); h.lik = t2(i);                        % sf starts at log(std(y))
    h = minimize(h, @gp, -200, infD, meanfunc1, covfunc1, likfunc1, x, y);   % optimise sf only
    nlml_opt(i) = gp(h, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);
end
figure; contour(t1, t2, min(nlml_opt, 100), 20); colorbar; hold on;
plot(hyp21.cov(1), hyp21.lik, 'r*', 'MarkerSize', 12, 'LineWidth', 1.5);
plot(hypB2.cov(1), hypB2.lik, 'mo', 'MarkerSize', 12, 'LineWidth', 1.5);
xlabel('log(ell)'); ylabel('log(sn)'); title('nlml, sf optimised at each point');
legend('nlml', 'Result from Task A', 'Example from Task B', 'Location', 'best');

disp('Summary of the two optima')
nlmlB = gp(hypB2, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);
fprintf('A: ell = %.4f, sf = %.4f, sn = %.4f, nlml = %.4f\n', exp(hyp21.cov), exp(hyp21.lik), nlml1);
fprintf('B: ell = %.4f, sf = %.4f, sn = %.4f, nlml = %.4f\n', exp(hypB2.cov), exp(hypB2.lik), nlmlB);
fprintf('A (variances): sf^2 = %.4f, sn^2 = %.4f\n', exp(2*hyp21.cov(2)), exp(2*hyp21.lik));
fprintf('B (variances): sf^2 = %.4f, sn^2 = %.4f\n', exp(2*hypB2.cov(2)), exp(2*hypB2.lik));
fprintf('Difference in nlml: %.4f\n', nlmlB - nlml1);