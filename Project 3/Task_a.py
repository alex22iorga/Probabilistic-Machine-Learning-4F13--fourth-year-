import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

# Load data
data = sio.loadmat('kos_doc_data.mat')
A = np.array(data['A'])
B = data['B']
V = data['V']

# Maximum Likelihood Multinomial Estimation from training data A
# This is just the cj/N
pi = np.bincount(A[:, 1] - 1, weights=A[:, 2], 
                 minlength=len(V)) / A[:, 2].sum()

# Plot the top 20 words in the vocabulary by their ML probability
top = np.argsort(-pi)[:20]
plt.barh([V[i][0][0] for i in top][::-1], pi[top][::-1])
plt.xlabel('ML probability')
plt.show()


# Maximum log probability of any test data under the model estimated from A
print('max log prob per word:', np.log(pi.max()))

# Minimum log probability of any test data under the model estimated from A
# This is -infinity (for any word that is not in A)
# Print unique number of words in A 
print('unique words in A:', len(np.unique(A[:, 1])))
print(len(V), 'words in vocabulary')
if len(np.unique(A[:, 1])) < len(V):
    print('There are words in the vocabulary that do not appear in A.')