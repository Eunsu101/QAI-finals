"""
Problem 1 Visualization: Generated Samples vs Ground Truth
"""
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Load data
# ============================================================
modes = np.load('Hack_data/blob_data/modes_16q.npy').astype(np.float32)
train = np.load('Hack_data/blob_data/train_16q.npy').astype(np.float32)
val   = np.load('Hack_data/blob_data/val_16q.npy').astype(np.float32)

try:
    samples = np.load('output/samples_16q.npy').astype(np.float32)
    has_samples = True
    print(f"Generated samples loaded: {samples.shape}")
except:
    has_samples = False
    print("No generated samples found.")

# ============================================================
# Utility
# ============================================================
def assign_mode(data, modes):
    dists = np.stack([np.sum(np.abs(data - modes[k]), axis=1) for k in range(len(modes))])
    assigns = np.argmin(dists, axis=0)
    min_dists = np.min(dists, axis=0)
    return assigns, min_dists

# ============================================================
# Fig 1: 8 Base Mode Patterns
# ============================================================
fig, axes = plt.subplots(1, 8, figsize=(16, 2.5))
fig.suptitle('8 Ground Truth Mode Patterns (4x4 binary)', fontsize=14, fontweight='bold')
for k in range(8):
    axes[k].imshow(modes[k].reshape(4, 4), cmap='binary', vmin=0, vmax=1,
                   interpolation='nearest')
    axes[k].set_title(f'Mode {k}', fontsize=10)
    axes[k].axis('off')
    for i in range(5):
        axes[k].axhline(i - 0.5, color='gray', linewidth=0.5)
        axes[k].axvline(i - 0.5, color='gray', linewidth=0.5)
plt.tight_layout()
plt.savefig('output/fig1_modes.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Fig 2: Training Data Examples (3 per mode)
# ============================================================
train_assigns, train_dists = assign_mode(train, modes)

fig, axes = plt.subplots(8, 4, figsize=(8, 16))
fig.suptitle('Training Data (Left: Base Mode / Right 3: Noisy Samples)',
             fontsize=13, fontweight='bold')
for k in range(8):
    axes[k, 0].imshow(modes[k].reshape(4, 4), cmap='Blues', vmin=0, vmax=1,
                      interpolation='nearest')
    axes[k, 0].set_title(f'Mode {k}', fontsize=9)
    axes[k, 0].axis('off')
    idx_k = np.where(train_assigns == k)[0]
    for j in range(3):
        if j < len(idx_k):
            img = train[idx_k[j]].reshape(4, 4)
            d = int(train_dists[idx_k[j]])
            axes[k, j+1].imshow(img, cmap='Oranges', vmin=0, vmax=1,
                                interpolation='nearest')
            axes[k, j+1].set_title(f'd={d}', fontsize=8)
        axes[k, j+1].axis('off')
plt.tight_layout()
plt.savefig('output/fig2_train_examples.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Fig 3: Mode Distribution Comparison
# ============================================================
train_freq = np.array([np.sum(train_assigns == k) for k in range(8)]) / len(train)

fig, axes = plt.subplots(1, 2 if has_samples else 1, figsize=(12 if has_samples else 6, 4))
if not has_samples:
    axes = [axes]

axes[0].bar(range(8), train_freq * 100, color='steelblue', alpha=0.8, edgecolor='black')
axes[0].axhline(12.5, color='red', linestyle='--', linewidth=1.5, label='Ideal (12.5%)')
axes[0].set_xlabel('Mode', fontsize=11)
axes[0].set_ylabel('Fraction (%)', fontsize=11)
axes[0].set_title('Training Data Mode Distribution', fontsize=12)
axes[0].set_ylim(0, 20)
axes[0].legend()
for k in range(8):
    axes[0].text(k, train_freq[k]*100 + 0.3, f'{train_freq[k]*100:.1f}%',
                 ha='center', fontsize=8)

if has_samples:
    gen_assigns, gen_dists = assign_mode(samples, modes)
    gen_freq = np.array([np.sum(gen_assigns == k) for k in range(8)]) / len(samples)

    x = np.arange(8)
    w = 0.35
    axes[1].bar(x - w/2, train_freq * 100, w, label='Train',
                color='steelblue', alpha=0.8, edgecolor='black')
    axes[1].bar(x + w/2, gen_freq * 100, w, label='Generated',
                color='coral', alpha=0.8, edgecolor='black')
    axes[1].axhline(12.5, color='red', linestyle='--', linewidth=1.5, label='Ideal (12.5%)')
    axes[1].set_xlabel('Mode', fontsize=11)
    axes[1].set_ylabel('Fraction (%)', fontsize=11)
    axes[1].set_title('Mode Distribution: Train vs Generated', fontsize=12)
    axes[1].set_ylim(0, 20)
    axes[1].legend()

plt.tight_layout()
plt.savefig('output/fig3_mode_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Fig 4: Hamming Distance Distribution
# ============================================================
if has_samples:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(train_dists, bins=range(0, 10), color='steelblue', alpha=0.8,
                 edgecolor='black', density=True, align='left')
    axes[0].set_xlabel('Hamming dist to nearest mode', fontsize=11)
    axes[0].set_ylabel('Density', fontsize=11)
    axes[0].set_title(f'Training Data (mean={train_dists.mean():.2f})', fontsize=12)
    axes[0].set_xlim(-0.5, 9.5)

    axes[1].hist(gen_dists, bins=range(0, 10), color='coral', alpha=0.8,
                 edgecolor='black', density=True, align='left')
    axes[1].set_xlabel('Hamming dist to nearest mode', fontsize=11)
    axes[1].set_ylabel('Density', fontsize=11)
    axes[1].set_title(f'Generated Samples (mean={gen_dists.mean():.2f})', fontsize=12)
    axes[1].set_xlim(-0.5, 9.5)

    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    axes[0].set_ylim(0, ymax)
    axes[1].set_ylim(0, ymax)

    plt.suptitle('Hamming Distance Distribution Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('output/fig4_hamming_dist.png', dpi=150, bbox_inches='tight')
    plt.show()

# ============================================================
# Fig 5: Side-by-side Mode Comparison
# ============================================================
if has_samples:
    fig, axes = plt.subplots(8, 7, figsize=(14, 16))
    fig.suptitle('Per-Mode Comparison: Base | Train x3 | Generated x3',
                 fontsize=14, fontweight='bold')

    for k in range(8):
        axes[k, 0].imshow(modes[k].reshape(4, 4), cmap='Greys', vmin=0, vmax=1,
                          interpolation='nearest')
        axes[k, 0].set_title(f'Mode {k}', fontsize=9, fontweight='bold')
        axes[k, 0].axis('off')

        train_k = np.where(train_assigns == k)[0]
        for j in range(3):
            if j < len(train_k):
                img = train[train_k[j]].reshape(4, 4)
                d = int(train_dists[train_k[j]])
                axes[k, j+1].imshow(img, cmap='Blues', vmin=0, vmax=1,
                                    interpolation='nearest')
                axes[k, j+1].set_title(f'd={d}', fontsize=7, color='blue')
            axes[k, j+1].axis('off')

        gen_k = np.where(gen_assigns == k)[0]
        for j in range(3):
            if j < len(gen_k):
                img = samples[gen_k[j]].reshape(4, 4)
                d = int(gen_dists[gen_k[j]])
                axes[k, j+4].imshow(img, cmap='Oranges', vmin=0, vmax=1,
                                    interpolation='nearest')
                axes[k, j+4].set_title(f'd={d}', fontsize=7, color='red')
            axes[k, j+4].axis('off')

    fig.text(0.30, 0.98, '<-- Train (Blue)', color='blue', fontsize=11,
             ha='center', fontweight='bold')
    fig.text(0.75, 0.98, 'Generated (Orange) -->', color='orangered', fontsize=11,
             ha='center', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig('output/fig5_mode_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

# ============================================================
# Fig 6: Quantitative Summary
# ============================================================
if has_samples:
    kl_val = np.sum(gen_freq * np.log(np.clip(gen_freq, 1e-10, None) / (1/8)))

    blob_exact = np.mean(gen_dists == 0) * 100
    blob_1 = np.mean(gen_dists <= 1) * 100
    blob_2 = np.mean(gen_dists <= 2) * 100
    blob_3 = np.mean(gen_dists <= 3) * 100

    t_exact = np.mean(train_dists == 0) * 100
    t_1 = np.mean(train_dists <= 1) * 100
    t_2 = np.mean(train_dists <= 2) * 100
    t_3 = np.mean(train_dists <= 3) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    cats = ['d=0\n(exact)', 'd<=1', 'd<=2', 'd<=3']
    train_vals = [t_exact, t_1, t_2, t_3]
    gen_vals = [blob_exact, blob_1, blob_2, blob_3]

    x = np.arange(len(cats))
    w = 0.35
    axes[0].bar(x - w/2, train_vals, w, label='Train', color='steelblue', edgecolor='black')
    axes[0].bar(x + w/2, gen_vals, w, label='Generated', color='coral', edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel('Fraction (%)', fontsize=11)
    axes[0].set_title('Blob Correctness (by Hamming distance)', fontsize=12)
    axes[0].legend()
    for i in range(len(cats)):
        axes[0].text(i - w/2, train_vals[i] + 1, f'{train_vals[i]:.1f}', ha='center', fontsize=8)
        axes[0].text(i + w/2, gen_vals[i] + 1, f'{gen_vals[i]:.1f}', ha='center', fontsize=8)

    summary = (
        f"=== Evaluation Summary ===\n\n"
        f"Generated samples: {len(samples):,}\n\n"
        f"Mode KL Divergence: {kl_val:.4f}\n"
        f"  (0 = perfect uniform)\n\n"
        f"Blob Correctness:\n"
        f"  Exact match (d=0): {blob_exact:.1f}%\n"
        f"  d <= 1:  {blob_1:.1f}%\n"
        f"  d <= 2:  {blob_2:.1f}%\n"
        f"  d <= 3:  {blob_3:.1f}%\n\n"
        f"Mean Hamming dist: {gen_dists.mean():.2f}\n"
        f"  (Train data: {train_dists.mean():.2f})"
    )
    axes[1].text(0.1, 0.5, summary, transform=axes[1].transAxes, fontsize=11,
                 verticalalignment='center', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1].axis('off')
    axes[1].set_title('Summary', fontsize=12)

    plt.tight_layout()
    plt.savefig('output/fig6_summary.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n" + "="*50)
    print(summary)
    print("="*50)

print("\nVisualization complete! Check output/ folder.")
