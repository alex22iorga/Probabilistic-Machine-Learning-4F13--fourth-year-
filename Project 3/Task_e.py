import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from lda_changed import LDA

np.random.seed(0)
data = sio.loadmat('kos_doc_data.mat')
A, B, V = np.array(data['A']), data['B'], data['V']

K = 20
alpha = 0.1
gamma = 0.1
n_sweeps = 50

perplexity, swk, skd_hist, word_entropy = LDA(A, B, K, alpha, gamma, num_iters_gibbs=n_sweeps)
print(f'test perplexity after {n_sweeps} sweeps: {perplexity.item():.1f}')

N_d = skd_hist[0].sum(axis=0)                    # number of words in each training document
theta = (skd_hist + alpha) / (N_d + K * alpha)   # posterior mean of theta_d after each sweep: (sweeps+1, K, D)
topic_share = skd_hist.sum(axis=2) / N_d.sum()   # fraction of all training words assigned to each topic
peak = np.where(N_d > 100, theta[-1].max(axis=0), np.nan)  # largest final topic weight, docs with >100 words
docs = [np.nanargmax(peak), np.nanargmin(peak)]  # one dominant-topic document, one mixed document

# Figure 1: topic posterior of two training documents
fig, ax = plt.subplots(1, 2, figsize=(15, 10))
for a, d in zip(ax, docs):
    a.set_prop_cycle(color=plt.cm.tab20.colors)  # topic k has the same colour in every panel
    a.plot(theta[:, :, d])
    a.set_title(f'training document {d + 1} ($N_d$ = {N_d[d]:.0f})')
    a.set_xlabel('Gibbs sweep')
    a.set_ylabel(r'$\hat\theta_{dk}$')
plt.tight_layout()

# Figure 2: topic shares over the training data and word entropy of each topic
fig, ax = plt.subplots(1, 2, figsize=(15, 10))
for a in ax:
    a.set_prop_cycle(color=plt.cm.tab20.colors)
    a.set_xlabel('Gibbs sweep')
ax[0].plot(topic_share)
ax[0].set_ylabel('fraction of training words')
ax[1].plot(word_entropy)
ax[1].set_ylabel('word entropy (bits)')
plt.tight_layout()
plt.show()