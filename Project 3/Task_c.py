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
alpha_values = [0.01, 1.0, 10.0, 100.0]

# Select test document with ID 2001
test_2001 = B[B[:, 0] == 2001]

# Number of words in test_2001
num_words_2001 = test_2001[:, 2].sum()
numb_words_2001_unique = test_2001[:, 1].size
print(f'Number of words in test_2001: {num_words_2001}')
print(f'Number of unique words in test_2001: {numb_words_2001_unique}')

# Number of words in B
num_words_B = B[:, 2].sum()
num_words_B_unique = np.unique(B[:, 1]).size
print(f'Number of words in B: {num_words_B}')
print(f'Number of unique words in B: {num_words_B_unique}')


for alpha in alpha_values:
    print(f'Alpha: {alpha}')
    pi = estimate_pi_dirichlet(alpha=alpha)

    # Test ID2001 is a specific sequence so 
    # we have to use the categorical distribution

    # Log joint probability of the sequence of words in test_2001
    log_joint_prob_2001 = test_2001[:, 2] @ np.log(pi[test_2001[:, 1] - 1])
    print(f'Log joint probability of the sequence of words in test_2001: {log_joint_prob_2001}')

    # Per word perplexity in test_2001
    perplexity_2001 = np.exp(-log_joint_prob_2001 / test_2001[:, 2].sum())
    print(f'Per word perplexity in test_2001: {perplexity_2001}')

    # Per word perplexity over all documents in B
    log_joint_prob_B   = B[:, 2] @ np.log(pi[B[:, 1] - 1])
    print(f'Log joint probability over all documents in B: {log_joint_prob_B}')
    
    perplexity_B = np.exp(-log_joint_prob_B / B[:, 2].sum())
    print(f'Per word perplexity over all documents in B: {perplexity_B}')


# Per-document perplexity on B (alpha = 1)
log_pi = np.log(estimate_pi_dirichlet(alpha=1.0))
doc_ids = np.unique(B[:, 0])

# Compute per-document perplexity
ppl = np.array([np.exp(-(d[:, 2] @ log_pi[d[:, 1] - 1]) / d[:, 2].sum())
                for d in (B[B[:, 0] == i] for i in doc_ids)])

plt.hist(ppl, bins=50)
plt.axvline(ppl[doc_ids == 2001], color='r', ls='--', label='doc 2001')
plt.xlabel('per-word perplexity'); plt.ylabel('number of documents'); plt.legend()
plt.show()

# Identify documents with low and high perplexity
low_ppl_docs = doc_ids[ppl < 500]
high_ppl_docs = doc_ids[ppl > 10000]
print(f'Documents with low perplexity (< 500): {low_ppl_docs}')
print(f'Documents with high perplexity (> 10000): {high_ppl_docs}')



# Log joint probability vs alpha plot (test ID2001 and all documents in B)
alpha_values = np.logspace(-2, 6, 200)
log_joint_prob_2001 = np.array([test_2001[:, 2] @ np.log(estimate_pi_dirichlet(alpha=alpha)[test_2001[:, 1] - 1]) for alpha in alpha_values])
log_joint_prob_B = np.array([B[:, 2] @ np.log(estimate_pi_dirichlet(alpha=alpha)[B[:, 1] - 1]) for alpha in alpha_values])
fig, ax1 = plt.subplots()
l1, = ax1.plot(alpha_values, log_joint_prob_2001, 'C0', label='test ID2001')
ax1.set_ylabel('log joint probability, doc 2001', color='C0')
ax1.tick_params(axis='y', colors='C0')
ax2 = ax1.twinx()
l2, = ax2.plot(alpha_values, log_joint_prob_B, 'C1', label='all documents in B')
ax2.set_ylabel('log joint probability, all of B', color='C1')
ax2.tick_params(axis='y', colors='C1')
ax1.set_xscale('log')
ax1.set_xlabel('alpha')
ax1.legend(handles=[l1, l2])
plt.show()

# Per-word perplexity vs alpha plot (test ID2001 and all documents in B)
perplexity_2001 = np.exp(-log_joint_prob_2001 / test_2001[:, 2].sum())
perplexity_B = np.exp(-log_joint_prob_B / B[:, 2].sum())
plt.plot(alpha_values, perplexity_2001, label='test ID2001')
plt.plot(alpha_values, perplexity_B, label='all documents in B')
plt.axhline(len(V), color='grey', ls='--', lw=1, label=f'uniform limit (M = {len(V)})')
plt.xscale('log')
plt.xlabel('alpha')
plt.ylabel('per-word perplexity')
plt.legend()
plt.show()