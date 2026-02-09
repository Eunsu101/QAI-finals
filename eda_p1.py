"""Problem 1 EDA: 16-qubit Binary Blobs"""
import numpy as np
import collections

modes = np.load('Hack_data/blob_data/modes_16q.npy')
train = np.load('Hack_data/blob_data/train_16q.npy')
val   = np.load('Hack_data/blob_data/val_16q.npy')

print('modes:', modes.shape, modes.dtype)
print('train:', train.shape, train.dtype)
print('val:',   val.shape,   val.dtype)
print('\n--- 8 base modes (4x4) ---')
for k in range(8):
    print(f'Mode {k}:', modes[k].tolist())
    img = modes[k].reshape(4,4)
    for row in img:
        print('  ', ''.join(['#' if b else '.' for b in row]))

# Assign each train sample to nearest mode
dists = np.stack([np.sum(np.abs(train - modes[k]), axis=1) for k in range(8)])
assigns = np.argmin(dists, axis=0)
c = collections.Counter(assigns.tolist())
print('\n--- Train mode distribution ---')
for k in sorted(c):
    print(f'  Mode {k}: {c[k]} ({c[k]/len(train)*100:.1f}%)')

# Hamming distance between modes
print('\n--- Hamming distance between modes ---')
for i in range(8):
    row = [int(np.sum(np.abs(modes[i]-modes[j]))) for j in range(8)]
    print(f'  Mode {i}: {row}')

# Average bit flip count in train
min_dists = np.min(dists, axis=0)
print(f'\n--- Noise stats ---')
print(f'  Mean Hamming dist to nearest mode: {min_dists.mean():.2f}')
print(f'  Std: {min_dists.std():.2f}')
print(f'  Max: {min_dists.max():.0f}')

# Bit-wise mean (for data-dependent init)
train_pm = 2*train - 1  # convert to ±1
bit_means = train.mean(axis=0)
print(f'\n--- Bit-wise means ---')
print(f'  {np.round(bit_means, 3).tolist()}')

# Covariance for init
cov = np.corrcoef(train_pm.T)
print(f'\n--- Covariance matrix stats ---')
print(f'  Shape: {cov.shape}')
print(f'  Off-diag abs mean: {np.abs(cov[np.triu_indices(16,1)]).mean():.4f}')
print(f'  Off-diag abs max: {np.abs(cov[np.triu_indices(16,1)]).max():.4f}')

# Check if bitflip symmetry holds
train_flipped = 1 - train
print(f'\n--- Bitflip symmetry check ---')
# Check if data has x <-> ~x symmetry
for k in range(8):
    flipped_mode = 1 - modes[k]
    # Check if flipped_mode matches any other mode
    matches = [int(np.sum(np.abs(flipped_mode - modes[j]))) for j in range(8)]
    min_match = min(matches)
    match_idx = matches.index(min_match)
    print(f'  ~Mode {k} -> closest Mode {match_idx} (dist={min_match})')
