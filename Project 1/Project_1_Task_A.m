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

disp('2. GP with learned constant mean')

disp('2.1 Mean, Covariance, Likelihood')
meanfunc2 = @meanConst; % Constant Mean
covfunc2 = @covSEiso; % Squared Exponental covariance function
likfunc2 = @likGauss; % Gaussian likelihood

disp('2.2 Initialise the hyperparameter strut')
hyp2 = struct('mean', [0], 'cov', [log(0.5), log(std(y))], 'lik', log(0.1*std(y)));
nlml2_initial = gp(hyp2, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y)

disp('2.3 Optimise')
hyp22 = minimize(hyp2, @gp, -100, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y);

disp('2.4 Make Predictions')
[mu2 s22] = gp(hyp22, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y, xs);

disp('2.5 Hyperparameters and nlml')
fprintf('ell = %.4f, sf = %.4f, sn = %.4f, mean const = %.4f\n', exp(hyp22.cov), exp(hyp22.lik), hyp22.mean);
nlml2 = gp(hyp22, @infGaussLik, meanfunc2, covfunc2, likfunc2, x, y)

disp('2.6 Plot')
f2 = [mu2+2*sqrt(s22); flipdim(mu2-2*sqrt(s22),1)];
figure; hold on; 
fill([xs; flipdim(xs,1)], f2, [7 7 7]/8)
plot(xs, mu2); plot(x, y, '+')
xlabel('x'); ylabel('y'); title('Constant mean, covSEiso');
legend('95% predictive interval', 'mean', 'data', 'Location', 'best');

disp('3. GP with learned affine mean')

disp('3.1 Mean, Covariance, Likelihood')
meanfunc3 = {@meanSum, {@meanLinear, @meanConst}}; % Affine mean a*x + b
covfunc3 = @covSEiso; % Squared Exponental covariance function
likfunc3 = @likGauss; % Gaussian likelihood

disp('3.2 Initialise the hyperparameter strut')
hyp3 = struct('mean', [zeros(D,1); 0], 'cov', [log(0.5), log(std(y))], 'lik', log(0.1*std(y)));
nlml3_initial = gp(hyp3, @infGaussLik, meanfunc3, covfunc3, likfunc3, x, y)

disp('3.3 Optimise')
hyp23 = minimize(hyp3, @gp, -100, @infGaussLik, meanfunc3, covfunc3, likfunc3, x, y);

disp('3.4 Make Predictions')
[mu3 s23] = gp(hyp23, @infGaussLik, meanfunc3, covfunc3, likfunc3, x, y, xs);


disp('3.5 Hyperparameters and nlml')
fprintf('ell = %.4f, sf = %.4f, sn = %.4f, a = %.4f, b = %.4f\n', exp(hyp23.cov), exp(hyp23.lik), hyp23.mean(1), hyp23.mean(2));
nlml3 = gp(hyp23, @infGaussLik, meanfunc3, covfunc3, likfunc3, x, y)

disp('3.6 Plot')
f3 = [mu3+2*sqrt(s23); flipdim(mu3-2*sqrt(s23),1)];
figure; hold on; 
fill([xs; flipdim(xs,1)], f3, [7 7 7]/8)
plot(xs, mu3); plot(x, y, '+')
xlabel('x'); ylabel('y'); title('Affine mean, covSEiso');
legend('95% predictive interval', 'mean', 'data', 'Location', 'best');


disp('Summary: nlml (lower is better)')
disp('Initial Values')
fprintf('zero %.4f | const %.4f | affine %.4f\n', nlml1_initial, nlml2_initial, nlml3_initial);
disp('Final Values')
fprintf('zero %.4f | const %.4f | affine %.4f\n', nlml1, nlml2, nlml3);