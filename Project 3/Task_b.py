import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

# Load data
data = sio.loadmat('kos_doc_data.mat')
A = np.array(data['A'])
B = data['B']
V = data['V']

# Bayesian inference using a Dirichlet prior
# This is just (cj + alpha) / (N + alpha * len(V))
def estimate_pi_dirichlet(alpha=1.0):
    return (np.bincount(A[:, 1] - 1, weights=A[:, 2], minlength=len(V)) + alpha) / (A[:, 2].sum() + alpha * len(V))

# List of alpha values to try
alpha_values = [0.0, 10.0, 100.0]


# Common and Rare words in A (no prior)
pi_no_prior = estimate_pi_dirichlet(alpha=0.0)
common = np.argsort(-pi_no_prior)[:20]
rare = np.argsort(pi_no_prior)[:20]


colours = ['tab:blue', 'tab:orange', 'tab:green']
fig, (ax_c, ax_r) = plt.subplots(1, 2, figsize=(12, 6))
y = np.arange(20)
h = 0.3
for j, (alpha, col) in enumerate(zip(alpha_values, colours)):
    pi = estimate_pi_dirichlet(alpha=alpha)
    ax_c.barh(y + j * h, pi[common][::-1], height=h, color=col, label=f'alpha={alpha}')
    ax_r.barh(y + j * h, pi[rare][::-1], height=h, color=col, label=f'alpha={alpha}')
ax_c.set_yticks(y + h, [V[i][0][0] for i in common][::-1])
ax_r.set_yticks(y + h, [V[i][0][0] for i in rare][::-1])
ax_c.set_title('Top 20 common words')
ax_r.set_title('Top 20 rare words')
ax_c.set_xlabel('Predictive probability')
ax_r.set_xlabel('Predictive probability')
handles, labels = ax_c.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
plt.tight_layout(rect=[0, 0, 1, 0.95])   # leave room at the top for the legend
plt.show()