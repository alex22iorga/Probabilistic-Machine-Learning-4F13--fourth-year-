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
xs = linspace(min(x) - margin, max(x) + margin, 1000)';

disp('Starting hyperparameters')
fprintf('Initial: ell = %.4f, p = %.4f, sf = %.4f, sn = %.4f\n', 0.5, 1, std(y), 0.1*std(y));

disp('1. GP with strict zero mean')

disp('1.1 Mean, Covariance, Likelihood')
meanfunc1 = [];
covfunc1 = @covPeriodic; % Periodic covariance function
likfunc1 = @likGauss; % Gaussian likelihood

disp('1.2 Initialise the hyperparameter strut')
hyp1 = struct('mean', [], 'cov', [log(0.5) log(1) log(std(y))], 'lik', log(0.1*std(y)));
nlml1_initial = gp(hyp1, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.3 Optimise')
hyp21 = minimize(hyp1, @gp, -1000, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y);

disp('1.4 Make Predictions')
[mu1 s21] = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y, xs);

disp('1.5 Hyperparameters and nlml')
fprintf('ell = %.4f, p = %.4f, sf = %.4f, sn = %.4f\n', exp(hyp21.cov), exp(hyp21.lik));
nlml1 = gp(hyp21, @infGaussLik, meanfunc1, covfunc1, likfunc1, x, y)

disp('1.6 Plot')
f1 = [mu1+2*sqrt(s21); flipdim(mu1-2*sqrt(s21),1)];
figure; hold on; 
fill([xs; flipdim(xs,1)], f1, [7 7 7]/8)
plot(xs, mu1); plot(x, y, '+')
xlabel('x'); ylabel('y'); title('Zero mean, covPeriodic');
legend('95% predictive interval', 'mean', 'data', 'Location', 'best');
