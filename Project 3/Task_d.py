import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from bmm_changed import BMM

# load data
data = sio.loadmat('kos_doc_data.mat')
A = np.array(data['A'])
B = data['B']
V = data['V']

# Number of documents in A
print(f'Number of documents in A: {len(np.unique(A[:, 0]))}')


K = 20
alpha = 10
gamma = 0.1
n_sweeps = 50
seeds = [1, 2, 3]


perplexity_list = []
swk_list = []
theta_list = []
for seed in seeds:
    np.random.seed(seed)
    perplexity, swk, theta = BMM(A, B, K, alpha, gamma, num_iters_gibbs=n_sweeps)
    perplexity_list.append(perplexity)
    swk_list.append(swk)
    theta_list.append(theta)
    print(f'seed {seed}: perplexity {perplexity:.1f}, '
          f'sorted final theta {np.sort(theta[-1])[::-1].round(3)}')

# Plot of the mixing proportions along the sweeps
fig, axes = plt.subplots(1, len(seeds), figsize=(15, 10), sharey=True)
for ax, seed, theta in zip(axes, seeds, theta_list):
    ax.set_prop_cycle(color=plt.cm.tab20.colors)  # 20 distinct colours, one per component
    ax.plot(theta)
    ax.set_title(f'seed {seed}')
    ax.set_xlabel('Gibbs sweep')
axes[0].set_ylabel(r'mixing proportion $\theta_k$')
plt.tight_layout()
plt.show()


# Bar plot of the final mixing proportions, sorted (component labels are arbitrary across seeds)
fig, axes = plt.subplots(1, len(seeds), figsize=(15, 10), sharey=True)
for ax, seed, theta in zip(axes, seeds, theta_list):
    ax.bar(np.arange(1, K + 1), np.sort(theta[-1])[::-1])
    ax.set_xticks(np.arange(1, K + 1, 2))
    ax.set_title(f'seed {seed}')
    ax.set_xlabel('Component rank')
axes[0].set_ylabel(r'final mixing proportion $\theta_k$')
plt.tight_layout()
plt.show()


# Change between consecutive sweeps (last 10 sweeps)
change_list = []
for seed, theta in zip(seeds, theta_list):
    change = np.diff(theta[-10:], axis=0)  # axis=0: difference between sweeps, not between components
    change_list.append(change)

# Average change between consecutive sweeps (last 10 sweeps)
avg_change_list = [np.mean(np.abs(change), axis=0) for change in change_list]
for seed, avg_change in zip(seeds, avg_change_list):
    print(f'seed {seed}: average change between consecutive sweeps (last 10 sweeps) {avg_change.round(3)}')
    
# Change between seeds (last 10 sweeps)
seed_change_list = []
for i in range(len(seeds)):
    for j in range(i + 1, len(seeds)):
        # sort each sweep's theta: component labels are arbitrary across seeds (label switching)
        seed_change = np.abs(np.sort(theta_list[i][-10:], axis=1) - np.sort(theta_list[j][-10:], axis=1))
        seed_change_list.append(seed_change)
        print(f'seeds {seeds[i]} vs {seeds[j]}: average change between seeds (last 10 sweeps) {np.mean(seed_change, axis=0).round(3)}')

# Comparison for seeds 1 and 2 only: average change within a run (consecutive sweeps) vs between the two seeds (sorted theta)
within = np.mean([np.mean(np.abs(change)) for change in change_list[:2]])  # seeds 1 and 2
between = np.mean(seed_change_list[0])  # first pair = seeds 1 vs 2
print(f'within a run, seeds 1 and 2 (consecutive sweeps): {within:.4f}')
print(f'between seeds 1 and 2 (sorted theta):             {between:.4f}')
print(f'ratio between / within:             {between / within:.1f}')

