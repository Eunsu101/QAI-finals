"""
Problem 1: 16-qubit QCBM — Binary Blobs Distribution Learning
================================================================
IQP Circuit + NLL/MMD two-phase training.

Based on: "Train on classical, deploy on quantum" (arXiv:2503.02934)
- Parameterised IQP circuit: U(θ) = ∏_j exp(iθ_j X^{g_j})
- MMD loss via Pauli-Z correlator decomposition
- Data-dependent parameter initialization
- Full state-vector simulation (feasible for 16 qubits)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time

# ============================================================
# Config
# ============================================================
N_QUBITS = 16
N_STATES = 2 ** N_QUBITS  # 65536
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Training hyperparameters
NLL_EPOCHS = 600
NLL_LR = 0.01
MMD_EPOCHS = 2000
MMD_LR = 0.005
FINETUNE_EPOCHS = 500
FINETUNE_LR = 0.001

# Bandwidths for training (from paper Table 1 for 16-qubit)
TRAIN_SIGMAS = [0.6, 1.3]

# Bandwidths for evaluation (from competition spec)
EVAL_SIGMAS = [0.60, 0.68, 0.76, 0.83, 0.91, 0.99, 1.07, 1.14, 1.22, 1.30]

N_SAMPLES = 20000

# ============================================================
# 1. Data Loading
# ============================================================
def load_data():
    modes = np.load('Hack_data/blob_data/modes_16q.npy').astype(np.float32)
    train = np.load('Hack_data/blob_data/train_16q.npy').astype(np.float32)
    val   = np.load('Hack_data/blob_data/val_16q.npy').astype(np.float32)

    def to_index(data):
        idx = np.zeros(len(data), dtype=np.int64)
        for i in range(N_QUBITS):
            idx += data[:, i].astype(np.int64) << i
        return idx

    train_idx = to_index(train)
    val_idx   = to_index(val)

    # Empirical distribution over 2^16 states
    emp = np.zeros(N_STATES, dtype=np.float64)
    for i in train_idx:
        emp[i] += 1.0
    emp /= len(train)

    return modes, train, val, train_idx, val_idx, emp


# ============================================================
# 2. IQP Gate Generators
# ============================================================
def make_generators(n, max_weight=2):
    """
    Build gate generators g_j ∈ {0,1}^n for IQP circuit.
    Each generator defines a gate exp(iθ_j X^{g_j}).
    """
    gens = []
    # Weight-1: single-qubit X_i
    for i in range(n):
        g = np.zeros(n, dtype=np.int32)
        g[i] = 1
        gens.append(g)

    # Weight-2: all-to-all XX_{ij}
    if max_weight >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                g = np.zeros(n, dtype=np.int32)
                g[i] = 1
                g[j] = 1
                gens.append(g)

    # Weight-3: nearest-neighbor triples on 4x4 grid
    if max_weight >= 3:
        for r in range(4):
            for c in range(4):
                idx0 = r * 4 + c
                # Horizontal triple
                if c <= 1:
                    g = np.zeros(n, dtype=np.int32)
                    g[idx0] = g[idx0+1] = g[idx0+2] = 1
                    gens.append(g)
                # Vertical triple
                if r <= 1:
                    g = np.zeros(n, dtype=np.int32)
                    g[idx0] = g[idx0+4] = g[idx0+8] = 1
                    gens.append(g)
                # L-shapes (two variants)
                if c < 3 and r < 3:
                    g = np.zeros(n, dtype=np.int32)
                    g[idx0] = g[idx0+1] = g[idx0+4] = 1
                    gens.append(g)
                    g = np.zeros(n, dtype=np.int32)
                    g[idx0] = g[idx0+4] = g[idx0+5] = 1
                    gens.append(g)
    return np.array(gens, dtype=np.int32)


# ============================================================
# 3. Precomputation
# ============================================================
def precompute_signs(generators):
    """
    Compute signs_matrix[z, j] = (-1)^{g_j · z mod 2} for all z ∈ {0,1}^n.
    Shape: (2^n, m) where m = number of generators.
    """
    m = len(generators)
    all_z = np.arange(N_STATES, dtype=np.int64)

    # Z_bits[z, i] = (z >> i) & 1
    Z_bits = np.zeros((N_STATES, N_QUBITS), dtype=np.int8)
    for i in range(N_QUBITS):
        Z_bits[:, i] = (all_z >> i) & 1

    # (Z_bits @ G^T) mod 2 → parity of g_j · z
    Gz_mod2 = (Z_bits.astype(np.int32) @ generators.T) % 2  # (N, m)
    signs = 1.0 - 2.0 * Gz_mod2.astype(np.float32)  # ±1
    return torch.tensor(signs, dtype=torch.float32, device=DEVICE)


# ============================================================
# 4. Fast Walsh-Hadamard Transform (differentiable)
# ============================================================
def fwht(x):
    """
    Fast Walsh-Hadamard Transform for a 1-D tensor of length 2^n.
    WHT(f)[a] = Σ_x (-1)^{a·x} f(x)
    """
    h = 1
    while h < x.shape[0]:
        x = x.reshape(-1, 2, h)
        a = x[:, 0, :]
        b = x[:, 1, :]
        x = torch.stack([a + b, a - b], dim=1).reshape(-1)
        h *= 2
    return x


# ============================================================
# 5. IQP-QCBM Model
# ============================================================
class IQPQCBM(nn.Module):
    """
    Parameterised IQP circuit as a quantum generative model.

    Circuit: |0⟩^⊗n → ∏ exp(iθ_j X^{g_j}) → measure in Z-basis
    Equivalent to: |+⟩^⊗n → ∏ exp(iθ_j Z^{g_j}) → H^⊗n → measure

    Output probability:
        p(x|θ) = |⟨x|H^⊗n D(θ)|+⟩^⊗n|² = |WHT(λ)_x|² / 2^{2n}
    where λ_z = exp(i Σ_j θ_j (-1)^{g_j·z})
    """
    def __init__(self, signs_matrix):
        super().__init__()
        self.N = signs_matrix.shape[0]
        self.n = int(np.log2(self.N))
        self.m = signs_matrix.shape[1]
        self.register_buffer('signs', signs_matrix)  # (2^n, m)
        self.theta = nn.Parameter(torch.zeros(self.m))

    def get_probs(self):
        """Compute full probability distribution p(x|θ) over all 2^n bitstrings."""
        # F(z) = Σ_j θ_j * (-1)^{g_j·z mod 2}
        F = self.signs @ self.theta  # (2^n,)

        # λ_z = exp(iF) = cos(F) + i·sin(F)
        cos_F = torch.cos(F)
        sin_F = torch.sin(F)

        # ψ_x = WHT(λ)_x / 2^n   (split real/imag)
        wht_re = fwht(cos_F)
        wht_im = fwht(sin_F)

        # p(x) = |ψ_x|² = (re² + im²) / 2^{2n}
        probs = (wht_re ** 2 + wht_im ** 2) / (self.N ** 2)
        return probs

    @torch.no_grad()
    def sample(self, n_samples):
        """Draw n_samples bitstrings from the model distribution."""
        p = self.get_probs().cpu().numpy()
        p = np.clip(p, 0, None)
        p /= p.sum()
        idx = np.random.choice(self.N, size=n_samples, p=p)
        bits = np.zeros((n_samples, self.n), dtype=np.int8)
        for i in range(self.n):
            bits[:, i] = (idx >> i) & 1
        return bits


# ============================================================
# 6. Data-Dependent Initialization
# ============================================================
def data_dependent_init(model, train_data, generators, cov_scale=0.3):
    """
    Initialize parameters based on training data statistics.
    - 1-qubit: θ_j = arcsin(√mean_j) to match bit marginals
    - 2-qubit: θ_{jk} ∝ cov(x_j, x_k) in ±1 representation
    - Higher:  small random values
    """
    means = train_data.mean(axis=0)
    data_pm = 2 * train_data - 1  # convert {0,1} → {-1,+1}
    cov = np.cov(data_pm.T)

    params = np.zeros(model.m, dtype=np.float32)
    for j, g in enumerate(generators):
        sup = np.where(g)[0]
        if len(sup) == 1:
            params[j] = np.arcsin(np.clip(np.sqrt(means[sup[0]]), 0.01, 0.99))
        elif len(sup) == 2:
            i, k = sup
            params[j] = cov_scale * cov[i, k]
        else:
            params[j] = 0.01 * np.random.randn()

    with torch.no_grad():
        model.theta.copy_(torch.tensor(params, device=DEVICE))
    print(f"  Data-dependent init: param range [{params.min():.4f}, {params.max():.4f}]")


# ============================================================
# 7. P_σ Weights for Correlator-Based MMD
# ============================================================
def compute_P_sigma(n, sigma, device):
    """
    P_σ(a) = ∏_i p_σ^{a_i} (1-p_σ)^{1-a_i}
    where p_σ = (1 - exp(-1/(2σ²))) / 2
    """
    p_sig = (1 - np.exp(-1 / (2 * sigma ** 2))) / 2
    all_a = np.arange(2 ** n, dtype=np.int64)
    pc = np.zeros(2 ** n, dtype=np.int32)
    tmp = all_a.copy()
    for _ in range(n):
        pc += (tmp & 1).astype(np.int32)
        tmp >>= 1
    w = (p_sig ** pc) * ((1 - p_sig) ** (n - pc))
    return torch.tensor(w, dtype=torch.float32, device=device)


# ============================================================
# 8. Loss Functions
# ============================================================
def nll_loss(model, train_idx_t):
    """Negative log-likelihood on training data."""
    probs = model.get_probs()
    return -torch.log(probs[train_idx_t] + 1e-30).mean()


def mmd_correlator_loss(model, data_corr_t, P_sigma_list):
    """
    MMD² via correlator decomposition:
        MMD²(p, q_θ) = (1/L) Σ_σ Σ_a P_σ(a) · (⟨Z^a⟩_data - ⟨Z^a⟩_model)²
    where ⟨Z^a⟩ = WHT(probability_distribution)[a]
    """
    probs = model.get_probs()
    model_corr = fwht(probs)  # ⟨Z^a⟩_model for all a
    diff_sq = (data_corr_t - model_corr) ** 2
    loss = sum((Pw * diff_sq).sum() for Pw in P_sigma_list)
    return loss / len(P_sigma_list)


# ============================================================
# 9. Evaluation Metrics
# ============================================================
def eval_mode_kl(samples, modes):
    """Mode balance KL divergence and frequencies."""
    n_modes = len(modes)
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(n_modes)])
    assigns = np.argmin(d, axis=0)
    freq = np.array([np.sum(assigns == k) for k in range(n_modes)], dtype=np.float64)
    freq /= len(samples)
    u = np.ones(n_modes) / n_modes
    kl = np.sum(freq * np.log(np.clip(freq, 1e-10, None) / u))
    return kl, freq


def eval_mmd_multi_sigma(X, Y, sigmas, cs=3000):
    """
    Compute unbiased sample-based MMD² for multiple bandwidths efficiently.
    Uses: Ham(x,y) = |x|₁ + |y|₁ - 2·(x·y) for binary vectors.
    """
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    nx, ny = len(X), len(Y)
    sx = X.sum(axis=1)
    sy = Y.sum(axis=1)

    ns = len(sigmas)
    kxx = np.zeros(ns)
    kyy = np.zeros(ns)
    kxy = np.zeros(ns)

    print("  Computing K_XX...", end="", flush=True)
    for i in range(0, nx, cs):
        xi, si = X[i:i+cs], sx[i:i+cs]
        for j in range(0, nx, cs):
            xj, sj = X[j:j+cs], sx[j:j+cs]
            ham = np.maximum(si[:, None] + sj[None, :] - 2 * (xi @ xj.T), 0)
            for s_idx, sigma in enumerate(sigmas):
                kxx[s_idx] += np.exp(-ham / (2 * sigma**2)).sum()
    kxx -= nx  # subtract diagonal (K(x,x) = 1)
    print(" done")

    print("  Computing K_YY...", end="", flush=True)
    for i in range(0, ny, cs):
        yi, si = Y[i:i+cs], sy[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:, None] + sj[None, :] - 2 * (yi @ yj.T), 0)
            for s_idx, sigma in enumerate(sigmas):
                kyy[s_idx] += np.exp(-ham / (2 * sigma**2)).sum()
    kyy -= ny
    print(" done")

    print("  Computing K_XY...", end="", flush=True)
    for i in range(0, nx, cs):
        xi, si = X[i:i+cs], sx[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:, None] + sj[None, :] - 2 * (xi @ yj.T), 0)
            for s_idx, sigma in enumerate(sigmas):
                kxy[s_idx] += np.exp(-ham / (2 * sigma**2)).sum()
    print(" done")

    mmd2 = {}
    for s_idx, sigma in enumerate(sigmas):
        mmd2[sigma] = kxx[s_idx] / (nx*(nx-1)) + kyy[s_idx] / (ny*(ny-1)) - 2*kxy[s_idx] / (nx*ny)
    return mmd2


# ============================================================
# 10. Training Pipeline
# ============================================================
def train_model():
    print(f"Device: {DEVICE}")
    print(f"Qubits: {N_QUBITS}, States: {N_STATES}")

    # --- Load data ---
    modes, train_data, val_data, train_idx, val_idx, emp_dist = load_data()
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Modes: {len(modes)}")

    # --- Build generators ---
    generators = make_generators(N_QUBITS, max_weight=2)
    n1 = N_QUBITS
    n2 = len(generators) - n1
    print(f"Generators: {len(generators)} total ({n1} single + {n2} two-qubit)")

    # --- Precompute ---
    print("Precomputing signs matrix...", end="", flush=True)
    signs_t = precompute_signs(generators)
    print(f" done ({signs_t.shape})")

    # --- Create model ---
    model = IQPQCBM(signs_t).to(DEVICE)
    data_dependent_init(model, train_data, generators, cov_scale=0.3)

    # --- Verify init ---
    with torch.no_grad():
        p = model.get_probs()
        print(f"  Init prob sum: {p.sum().item():.6f} (should be 1.0)")
        print(f"  Init max prob: {p.max().item():.6f}")

    # --- Prepare tensors ---
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    emp_dist_t  = torch.tensor(emp_dist, dtype=torch.float32, device=DEVICE)
    data_corr_t = fwht(emp_dist_t).detach()  # ⟨Z^a⟩_data, constant
    P_sigma_list = [compute_P_sigma(N_QUBITS, s, DEVICE) for s in TRAIN_SIGMAS]

    # ================================================================
    # Phase 1: NLL Training — fast convergence to reasonable distribution
    # ================================================================
    print(f"\n{'='*50}")
    print(f"Phase 1: NLL Training ({NLL_EPOCHS} epochs, lr={NLL_LR})")
    print(f"{'='*50}")
    opt = optim.Adam(model.parameters(), lr=NLL_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NLL_EPOCHS, eta_min=1e-4)

    t0 = time.time()
    for ep in range(NLL_EPOCHS):
        opt.zero_grad()
        loss = nll_loss(model, train_idx_t)
        loss.backward()
        opt.step()
        sch.step()
        if (ep + 1) % 100 == 0:
            with torch.no_grad():
                mc = fwht(model.get_probs())
                mmd_quick = sum((Pw * (data_corr_t - mc)**2).sum() for Pw in P_sigma_list).item() / len(P_sigma_list)
            print(f"  Ep {ep+1:4d}: NLL={loss.item():.4f}  MMD_corr={mmd_quick:.6f}  lr={sch.get_last_lr()[0]:.5f}")
    print(f"  Phase 1 done in {time.time()-t0:.1f}s")

    # ================================================================
    # Phase 2: MMD Training — optimize the evaluation metric directly
    # ================================================================
    print(f"\n{'='*50}")
    print(f"Phase 2: MMD Training ({MMD_EPOCHS} epochs, lr={MMD_LR})")
    print(f"{'='*50}")
    opt = optim.Adam(model.parameters(), lr=MMD_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MMD_EPOCHS, eta_min=1e-5)

    best_loss = float('inf')
    best_params = model.theta.data.clone()

    t0 = time.time()
    for ep in range(MMD_EPOCHS):
        opt.zero_grad()
        loss = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        loss.backward()
        opt.step()
        sch.step()

        lv = loss.item()
        if lv < best_loss:
            best_loss = lv
            best_params = model.theta.data.clone()

        if (ep + 1) % 400 == 0:
            print(f"  Ep {ep+1:4d}: MMD={lv:.8f}  Best={best_loss:.8f}  lr={sch.get_last_lr()[0]:.6f}")
    print(f"  Phase 2 done in {time.time()-t0:.1f}s")

    # Restore best
    with torch.no_grad():
        model.theta.copy_(best_params)

    # ================================================================
    # Phase 3: Fine-tuning with NLL + MMD combined
    # ================================================================
    print(f"\n{'='*50}")
    print(f"Phase 3: NLL+MMD Fine-tuning ({FINETUNE_EPOCHS} epochs, lr={FINETUNE_LR})")
    print(f"{'='*50}")
    opt = optim.Adam(model.parameters(), lr=FINETUNE_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS, eta_min=1e-5)

    t0 = time.time()
    for ep in range(FINETUNE_EPOCHS):
        opt.zero_grad()
        l_nll = nll_loss(model, train_idx_t)
        l_mmd = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        # Scale MMD to be comparable to NLL (MMD is typically ~1e-4, NLL ~5-10)
        loss = l_nll + 5000 * l_mmd
        loss.backward()
        opt.step()
        sch.step()

        lv_mmd = l_mmd.item()
        if lv_mmd < best_loss:
            best_loss = lv_mmd
            best_params = model.theta.data.clone()

        if (ep + 1) % 100 == 0:
            print(f"  Ep {ep+1:4d}: NLL={l_nll.item():.4f}  MMD={lv_mmd:.8f}  Best_MMD={best_loss:.8f}")
    print(f"  Phase 3 done in {time.time()-t0:.1f}s")

    with torch.no_grad():
        model.theta.copy_(best_params)

    return model, modes, val_data


# ============================================================
# 11. Main
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  Problem 1: 16-qubit QCBM — Binary Blobs")
    print("=" * 60)

    model, modes, val_data = train_model()

    # --- Generate samples ---
    print(f"\n--- Generating {N_SAMPLES} samples ---")
    samples = model.sample(N_SAMPLES)
    print(f"  Shape: {samples.shape}, dtype: {samples.dtype}")

    # --- Mode balance ---
    kl, freq = eval_mode_kl(samples, modes)
    print(f"\n--- Mode Balance ---")
    print(f"  KL divergence: {kl:.4f}")
    for k in range(8):
        bar = '#' * int(freq[k] * 200)
        print(f"  Mode {k}: {freq[k]*100:5.1f}% {bar}")

    # --- Blob correctness ---
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(8)])
    min_d = np.min(d, axis=0)
    print(f"\n--- Blob Correctness ---")
    print(f"  ≤0 flips (exact mode): {np.mean(min_d==0)*100:.1f}%")
    print(f"  ≤1 flip:               {np.mean(min_d<=1)*100:.1f}%")
    print(f"  ≤2 flips:              {np.mean(min_d<=2)*100:.1f}%")
    print(f"  Mean dist to mode:     {min_d.mean():.2f}")

    # --- MMD evaluation ---
    print(f"\n--- MMD² evaluation (vs validation set) ---")
    mmd2 = eval_mmd_multi_sigma(samples, val_data.astype(np.float32), EVAL_SIGMAS, cs=4000)
    vals = []
    for sigma in EVAL_SIGMAS:
        v = mmd2[sigma]
        vals.append(v)
        print(f"  σ={sigma:.2f}: {v:.6f}")
    print(f"  Mean MMD²: {np.mean(vals):.6f}")
    print(f"  Min  MMD²: {np.min(vals):.6f}")

    # --- Save ---
    os.makedirs('output', exist_ok=True)
    np.save('output/samples_16q.npy', samples)
    torch.save(model.state_dict(), 'output/model_p1.pt')
    print(f"\n--- Saved ---")
    print(f"  output/samples_16q.npy  shape={samples.shape}")
    print(f"  output/model_p1.pt")
    print("Done!")
