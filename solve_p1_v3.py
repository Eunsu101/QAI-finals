"""
Problem 1: 16-qubit QCBM - Binary Blobs (v3)
==============================================
Key improvement: Compute the IDEAL target distribution analytically
and train against it (full 65536-state KL divergence).

Target: p(x) = (1/8) * Σ_{m} Π_i ε^|x_i-m_i| * (1-ε)^(1-|x_i-m_i|)
where ε is estimated from training data (≈0.05).

This eliminates sparse-data NLL issues and gives clean gradients.

Architecture: HEA with depth 20, RY+RZ, brickwork CNOT pattern.
Training: 3-phase (target KL → combined KL+MMD → MMD fine-tune)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import time
from tqdm import tqdm

# ============================================================
# Config
# ============================================================
N_QUBITS = 16
N_STATES = 2 ** N_QUBITS  # 65536
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEPTH = 14
KL_EPOCHS = 1500
KL_LR = 0.02
MMD_EPOCHS = 800
MMD_LR = 0.004
N_SAMPLES = 20000

TRAIN_SIGMAS = [0.6, 0.8, 1.0, 1.3]
EVAL_SIGMAS = [0.60, 0.68, 0.76, 0.83, 0.91, 0.99, 1.07, 1.14, 1.22, 1.30]


# ============================================================
# 1. Data & Target Distribution
# ============================================================
def load_data():
    modes = np.load('Hack_data/blob_data/modes_16q.npy').astype(np.float32)
    train = np.load('Hack_data/blob_data/train_16q.npy').astype(np.float32)
    val   = np.load('Hack_data/blob_data/val_16q.npy').astype(np.float32)
    
    def to_idx(data):
        idx = np.zeros(len(data), dtype=np.int64)
        for i in range(N_QUBITS):
            idx += data[:, i].astype(np.int64) << i
        return idx
    
    train_idx = to_idx(train)
    val_idx   = to_idx(val)
    
    # Empirical distribution
    emp = np.zeros(N_STATES, dtype=np.float64)
    for i in train_idx:
        emp[i] += 1.0
    emp /= len(train)
    
    return modes, train, val, train_idx, val_idx, emp


def estimate_epsilon(train_data, modes):
    """Estimate noise rate ε from training data."""
    n_modes = len(modes)
    dists = np.stack([np.sum(np.abs(train_data - modes[k]), axis=1) for k in range(n_modes)])
    min_dists = np.min(dists, axis=0)
    # Average Hamming distance = n * ε
    mean_dist = min_dists.mean()
    eps = mean_dist / N_QUBITS
    print(f"  Estimated ε = {eps:.4f}  (mean Hamming dist = {mean_dist:.3f})")
    return eps


def compute_target_distribution(modes, epsilon):
    """
    Compute ideal target distribution analytically.
    p(x) = (1/K) * Σ_m Π_i ε^{|x_i - m_i|} * (1-ε)^{1-|x_i - m_i|}
    
    For each of the 65536 states, compute probability under 
    mixture of 8 noisy modes.
    """
    K = len(modes)
    n = N_QUBITS
    
    # Convert all states to binary
    all_idx = np.arange(N_STATES, dtype=np.int64)
    all_bits = np.zeros((N_STATES, n), dtype=np.float32)
    for i in range(n):
        all_bits[:, i] = (all_idx >> i) & 1
    
    p_target = np.zeros(N_STATES, dtype=np.float64)
    
    for k in range(K):
        # Hamming distance from mode k for all states
        # |x_i - m_i| for each bit
        diff = np.abs(all_bits - modes[k][None, :])  # (65536, 16)
        # log P(x | mode k) = Σ_i [diff_i * log(ε) + (1-diff_i) * log(1-ε)]
        log_p = np.sum(diff * np.log(epsilon) + (1 - diff) * np.log(1 - epsilon), axis=1)
        p_target += np.exp(log_p)
    
    p_target /= K  # uniform mixture
    p_target /= p_target.sum()  # normalize
    
    # Verify: entropy, blob correctness
    H = -np.sum(p_target * np.log2(np.clip(p_target, 1e-30, None)))
    
    # Check blob coverage
    assigns = np.argmin(
        np.stack([np.sum(np.abs(all_bits - modes[k]), axis=1) for k in range(K)]), axis=0
    )
    min_dists = np.min(
        np.stack([np.sum(np.abs(all_bits - modes[k]), axis=1) for k in range(K)]), axis=0
    )
    
    d0_mass = np.sum(p_target[min_dists == 0])
    d1_mass = np.sum(p_target[min_dists <= 1])
    d2_mass = np.sum(p_target[min_dists <= 2])
    d3_mass = np.sum(p_target[min_dists <= 3])
    
    print(f"  Target distribution computed:")
    print(f"    Entropy: {H:.2f} bits")
    print(f"    d=0 mass: {d0_mass*100:.1f}%")
    print(f"    d≤1 mass: {d1_mass*100:.1f}%")
    print(f"    d≤2 mass: {d2_mass*100:.1f}%")
    print(f"    d≤3 mass: {d3_mass*100:.1f}%")
    print(f"    Max prob: {p_target.max():.6f}")
    print(f"    Non-zero states: {np.sum(p_target > 1e-15)}")
    
    return p_target


# ============================================================
# 2. Gate Operations
# ============================================================
def apply_ry(sr, si, q, t, n):
    c, s_ = torch.cos(t/2), torch.sin(t/2)
    hi, lo = 2**(n-q-1), 2**q
    sr, si = sr.reshape(hi,2,lo), si.reshape(hi,2,lo)
    r0,r1,i0,i1 = sr[:,0],sr[:,1],si[:,0],si[:,1]
    return (torch.stack([c*r0-s_*r1, s_*r0+c*r1],1).reshape(-1),
            torch.stack([c*i0-s_*i1, s_*i0+c*i1],1).reshape(-1))

def apply_rz(sr, si, q, t, n):
    c, s_ = torch.cos(t/2), torch.sin(t/2)
    hi, lo = 2**(n-q-1), 2**q
    sr, si = sr.reshape(hi,2,lo), si.reshape(hi,2,lo)
    r0,r1,i0,i1 = sr[:,0],sr[:,1],si[:,0],si[:,1]
    nr0 = c*r0+s_*i0; ni0 = c*i0-s_*r0
    nr1 = c*r1-s_*i1; ni1 = c*i1+s_*r1
    return (torch.stack([nr0,nr1],1).reshape(-1),
            torch.stack([ni0,ni1],1).reshape(-1))

def precompute_cnot_perm(ctrl, tgt, n, dev):
    N = 2**n
    idx = torch.arange(N, device=dev)
    return idx ^ (((idx >> ctrl) & 1) * (1 << tgt))


# ============================================================
# 3. HEA-QCBM v3
# ============================================================
class HEAQCBM_v3(nn.Module):
    """
    Deep HEA with brickwork entangling on 4x4 grid.
    Alternates between two CNOT patterns (even/odd).
    """
    def __init__(self, n_qubits, depth, device):
        super().__init__()
        self.n = n_qubits
        self.N = 2**n_qubits
        self.depth = depth
        n_layers = depth + 1
        
        # 2 rotation params per qubit per layer: RY, RZ
        self.ry_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.3)
        self.rz_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.1)
        
        # Brickwork entangling: 3 patterns for better connectivity
        # Pattern A: even horizontal + even vertical
        # Pattern B: odd horizontal + odd vertical
        # Pattern C: diagonal connections for long-range entanglement
        pairs_a, pairs_b, pairs_c = [], [], []
        
        for r in range(4):
            for c in range(0, 3, 2):
                pairs_a.append((r*4+c, r*4+c+1))
            for c in range(1, 3, 2):
                pairs_b.append((r*4+c, r*4+c+1))
        for c in range(4):
            for r in range(0, 3, 2):
                pairs_a.append((r*4+c, (r+1)*4+c))
            for r in range(1, 3, 2):
                pairs_b.append((r*4+c, (r+1)*4+c))
        # Diagonal connections
        for r in range(3):
            for c in range(3):
                if (r + c) % 2 == 0:
                    pairs_c.append((r*4+c, (r+1)*4+c+1))
        
        self.patterns = [pairs_a, pairs_b, pairs_c]
        self.pattern_names = [[], [], []]
        
        for p_idx, pairs in enumerate(self.patterns):
            for ctrl, tgt in pairs:
                name = f'perm_{p_idx}_{ctrl}_{tgt}'
                self.register_buffer(name, precompute_cnot_perm(ctrl, tgt, n_qubits, device))
                self.pattern_names[p_idx].append(name)
        
        n_params = n_layers * n_qubits * 2
        print(f"  HEA-v3: depth={depth}, params={n_params}, "
              f"entangling patterns: A={len(pairs_a)}, B={len(pairs_b)}, C={len(pairs_c)}")
    
    def get_probs(self):
        sr = torch.zeros(self.N, device=self.ry_params.device)
        sr[0] = 1.0
        si = torch.zeros(self.N, device=self.ry_params.device)
        
        for d in range(self.depth + 1):
            for i in range(self.n):
                sr, si = apply_ry(sr, si, i, self.ry_params[d,i], self.n)
                sr, si = apply_rz(sr, si, i, self.rz_params[d,i], self.n)
            
            if d < self.depth:
                # Cycle through 3 entangling patterns
                p_idx = d % 3
                for name in self.pattern_names[p_idx]:
                    perm = getattr(self, name)
                    sr = sr[perm]
                    si = si[perm]
        
        probs = sr**2 + si**2
        probs = probs / probs.sum()
        return probs
    
    @torch.no_grad()
    def sample(self, n_samples):
        p = self.get_probs().cpu().numpy().astype(np.float64)
        p = np.clip(p, 0, None)
        p /= p.sum()
        idx = np.random.choice(self.N, size=n_samples, p=p)
        bits = np.zeros((n_samples, self.n), dtype=np.int8)
        for i in range(self.n):
            bits[:, i] = (idx >> i) & 1
        return bits


# ============================================================
# 4. Smart Initialization
# ============================================================
def init_from_data(model, train_data, modes):
    """Initialize first layer to match bit marginals, rest small."""
    means = train_data.mean(axis=0)
    with torch.no_grad():
        for i in range(model.n):
            theta = 2 * np.arcsin(np.clip(np.sqrt(float(means[i])), 0.01, 0.99))
            model.ry_params.data[0, i] = float(theta)
            model.rz_params.data[0, i] = 0.0
        
        # Deeper layers: very small random
        model.ry_params.data[1:] *= 0.05
        model.rz_params.data[1:] *= 0.02
    print(f"  Initialized: layer-0 from marginals, rest small random")


# ============================================================
# 5. Loss Functions
# ============================================================
def fwht(x):
    h = 1
    while h < x.shape[0]:
        x = x.reshape(-1, 2, h)
        a, b = x[:,0,:], x[:,1,:]
        x = torch.stack([a+b, a-b], dim=1).reshape(-1)
        h *= 2
    return x

def compute_P_sigma(n, sigma, device):
    p_sig = (1 - np.exp(-1/(2*sigma**2))) / 2
    all_a = np.arange(2**n, dtype=np.int64)
    pc = np.zeros(2**n, dtype=np.int32)
    tmp = all_a.copy()
    for _ in range(n):
        pc += (tmp & 1).astype(np.int32)
        tmp >>= 1
    w = (p_sig**pc) * ((1-p_sig)**(n-pc))
    return torch.tensor(w, dtype=torch.float32, device=device)


def kl_target_loss(model, target_dist_t):
    """
    KL(p_target || p_model) = -Σ p_target(x) * log(p_model(x)) + const
    We minimize the cross-entropy part.
    """
    p_model = model.get_probs()
    log_p = torch.log(p_model + 1e-30)
    # Only compute on states with non-negligible target probability
    return -(target_dist_t * log_p).sum()


def reverse_kl_loss(model, target_dist_t):
    """
    KL(p_model || p_target) = Σ p_model(x) * log(p_model(x) / p_target(x))
    Penalizes model for putting mass where target doesn't.
    """
    p_model = model.get_probs()
    log_ratio = torch.log(p_model + 1e-30) - torch.log(target_dist_t + 1e-30)
    return (p_model * log_ratio).sum()


def symmetric_kl_loss(model, target_dist_t):
    """Symmetric KL = KL(p||q) + KL(q||p), balances both directions."""
    p_model = model.get_probs()
    log_p = torch.log(p_model + 1e-30)
    log_q = torch.log(target_dist_t + 1e-30)
    kl_pq = (p_model * (log_p - log_q)).sum()
    kl_qp = (target_dist_t * (log_q - log_p)).sum()
    return kl_pq + kl_qp


def mmd_correlator_loss(model, data_corr_t, P_sigma_list):
    p = model.get_probs()
    mc = fwht(p)
    diff_sq = (data_corr_t - mc)**2
    return sum((Pw * diff_sq).sum() for Pw in P_sigma_list) / len(P_sigma_list)


def nll_loss(model, train_idx_t):
    p = model.get_probs()
    return -torch.log(p[train_idx_t] + 1e-30).mean()


# ============================================================
# 6. Evaluation
# ============================================================
def eval_mode_kl(samples, modes):
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(len(modes))])
    assigns = np.argmin(d, axis=0)
    freq = np.array([np.sum(assigns == k) for k in range(len(modes))], dtype=np.float64)
    freq /= len(samples)
    u = np.ones(len(modes)) / len(modes)
    kl = np.sum(freq * np.log(np.clip(freq, 1e-10, None) / u))
    return kl, freq


def eval_mmd_multi_sigma(X, Y, sigmas, cs=3000):
    X, Y = X.astype(np.float32), Y.astype(np.float32)
    nx, ny = len(X), len(Y)
    sx, sy = X.sum(1), Y.sum(1)
    ns = len(sigmas)
    kxx, kyy, kxy = np.zeros(ns), np.zeros(ns), np.zeros(ns)
    for i in range(0, nx, cs):
        xi, si = X[i:i+cs], sx[i:i+cs]
        for j in range(0, nx, cs):
            xj, sj = X[j:j+cs], sx[j:j+cs]
            ham = np.maximum(si[:,None]+sj[None,:]-2*(xi@xj.T), 0)
            for s in range(ns):
                kxx[s] += np.exp(-ham/(2*sigmas[s]**2)).sum()
    kxx -= nx
    for i in range(0, ny, cs):
        yi, si = Y[i:i+cs], sy[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:,None]+sj[None,:]-2*(yi@yj.T), 0)
            for s in range(ns):
                kyy[s] += np.exp(-ham/(2*sigmas[s]**2)).sum()
    kyy -= ny
    for i in range(0, nx, cs):
        xi, si = X[i:i+cs], sx[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:,None]+sj[None,:]-2*(xi@yj.T), 0)
            for s in range(ns):
                kxy[s] += np.exp(-ham/(2*sigmas[s]**2)).sum()
    return {sigmas[s]: kxx[s]/(nx*(nx-1)) + kyy[s]/(ny*(ny-1)) - 2*kxy[s]/(nx*ny) for s in range(ns)}


def eval_blob_stats(samples, modes):
    """Quick evaluation of blob correctness."""
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(len(modes))])
    min_d = np.min(d, axis=0)
    stats = {
        'd=0': np.mean(min_d == 0) * 100,
        'd<=1': np.mean(min_d <= 1) * 100,
        'd<=2': np.mean(min_d <= 2) * 100,
        'd<=3': np.mean(min_d <= 3) * 100,
        'mean_d': min_d.mean()
    }
    return stats, min_d


# ============================================================
# 7. Training
# ============================================================
def train_model():
    print(f"Device: {DEVICE}")
    modes, train_data, val_data, train_idx, val_idx, emp_dist = load_data()
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    # Estimate noise rate and compute ideal target
    eps = estimate_epsilon(train_data, modes)
    p_target = compute_target_distribution(modes, eps)
    
    # Create model
    model = HEAQCBM_v3(N_QUBITS, DEPTH, DEVICE).to(DEVICE)
    init_from_data(model, train_data, modes)
    
    # Tensors
    target_dist_t = torch.tensor(p_target, dtype=torch.float32, device=DEVICE)
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    emp_dist_t = torch.tensor(emp_dist, dtype=torch.float32, device=DEVICE)
    data_corr_t = fwht(emp_dist_t).detach()
    P_sigma_list = [compute_P_sigma(N_QUBITS, s, DEVICE) for s in TRAIN_SIGMAS]
    
    # Initial check
    with torch.no_grad():
        p = model.get_probs()
        init_kl = -(target_dist_t * torch.log(p + 1e-30)).sum().item()
        init_nll = -torch.log(p[train_idx_t] + 1e-30).mean().item()
        print(f"  Init: CE(target||model)={init_kl:.4f}, NLL={init_nll:.4f}")
    
    # ---- Phase 1: Target KL (main training) ----
    print(f"\n{'='*60}")
    print(f" Phase 1: Analytical Target KL ({KL_EPOCHS} ep, lr={KL_LR})")
    print(f"{'='*60}")
    opt = optim.Adam(model.parameters(), lr=KL_LR)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=300, T_mult=2, eta_min=5e-5)
    
    best_loss = float('inf')
    best_state = None
    t0 = time.time()
    
    pbar = tqdm(range(KL_EPOCHS), desc='Phase1-KL', ncols=120, file=sys.stdout)
    for ep in pbar:
        opt.zero_grad()
        
        # Forward KL: KL(p_target || p_model) = cross-entropy
        loss = kl_target_loss(model, target_dist_t)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = loss.item()
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()
                          if 'param' in k}
        
        # Update progress bar every epoch
        pbar.set_postfix({'CE': f'{lv:.4f}', 'best': f'{best_loss:.4f}',
                          'lr': f'{opt.param_groups[0]["lr"]:.5f}'})
        
        if (ep + 1) % 200 == 0:
            with torch.no_grad():
                p = model.get_probs()
                actual_kl = (target_dist_t * (torch.log(target_dist_t + 1e-30) - 
                             torch.log(p + 1e-30))).sum().item()
                mc = fwht(p)
                mmd_q = sum((Pw*(data_corr_t-mc)**2).sum() for Pw in P_sigma_list).item()/len(P_sigma_list)
                
            elapsed = time.time() - t0
            tqdm.write(f"  Ep {ep+1:4d}: CE={lv:.4f} (best={best_loss:.4f})  "
                       f"KL={actual_kl:.6f}  MMD={mmd_q:.6f}  "
                       f"lr={opt.param_groups[0]['lr']:.5f}  [{elapsed:.0f}s]")
    
    # Restore best
    if best_state:
        with torch.no_grad():
            for k, v in best_state.items():
                if hasattr(model, k):
                    getattr(model, k).copy_(v)
    print(f"  Phase 1 done: best CE={best_loss:.4f} [{time.time()-t0:.0f}s]")
    
    # Quick sample check after Phase 1
    quick_samples = model.sample(5000)
    blob_stats, _ = eval_blob_stats(quick_samples, modes)
    print(f"  After Phase 1: d=0={blob_stats['d=0']:.1f}%  d≤1={blob_stats['d<=1']:.1f}%  "
          f"d≤2={blob_stats['d<=2']:.1f}%  mean_d={blob_stats['mean_d']:.2f}")
    
    # ---- Phase 2: MMD Fine-tuning ----
    print(f"\n{'='*60}")
    print(f" Phase 2: MMD Fine-tuning ({MMD_EPOCHS} ep, lr={MMD_LR})")
    print(f"{'='*60}")
    opt = optim.Adam(model.parameters(), lr=MMD_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MMD_EPOCHS, eta_min=1e-5)
    
    best_mmd = float('inf')
    best_state = None
    t0 = time.time()
    
    pbar = tqdm(range(MMD_EPOCHS), desc='Phase2-MMD', ncols=120, file=sys.stdout)
    for ep in pbar:
        opt.zero_grad()
        l_mmd = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        # Keep target KL as regularizer
        l_kl = kl_target_loss(model, target_dist_t)
        loss = l_mmd + 0.0005 * l_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = l_mmd.item()
        if lv < best_mmd:
            best_mmd = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()
                          if 'param' in k}
        
        # Update progress bar every epoch
        pbar.set_postfix({'MMD': f'{lv:.6f}', 'best': f'{best_mmd:.6f}',
                          'KL': f'{l_kl.item():.4f}'})
        
        if (ep + 1) % 200 == 0:
            elapsed = time.time() - t0
            tqdm.write(f"  Ep {ep+1:4d}: MMD={lv:.8f} (best={best_mmd:.8f})  "
                       f"KL_target={l_kl.item():.4f}  [{elapsed:.0f}s]")
    
    if best_state:
        with torch.no_grad():
            for k, v in best_state.items():
                if hasattr(model, k):
                    getattr(model, k).copy_(v)
    print(f"  Phase 2 done: best MMD={best_mmd:.8f} [{time.time()-t0:.0f}s]")
    
    return model, modes, val_data


# ============================================================
# 8. Main
# ============================================================
if __name__ == '__main__':
    total_t0 = time.time()
    print("=" * 60)
    print("  Problem 1: 16-qubit QCBM - Binary Blobs (v3)")
    print("  Deep HEA + Analytical Target Distribution")
    print("=" * 60)
    
    model, modes, val_data = train_model()
    
    # Generate samples
    print(f"\n{'='*60}")
    print(f" Generating {N_SAMPLES} samples")
    print(f"{'='*60}")
    samples = model.sample(N_SAMPLES)
    
    # Mode balance
    kl, freq = eval_mode_kl(samples, modes)
    print(f"\n--- Mode Balance ---")
    print(f"  KL: {kl:.4f}")
    for k in range(8):
        bar = '#' * int(freq[k] * 160)
        print(f"  Mode {k}: {freq[k]*100:5.1f}% {bar}")
    
    # Blob correctness
    blob_stats, min_d = eval_blob_stats(samples, modes)
    print(f"\n--- Blob Correctness ---")
    for key in ['d=0', 'd<=1', 'd<=2', 'd<=3']:
        print(f"  {key}: {blob_stats[key]:.1f}%")
    print(f"  Mean dist: {blob_stats['mean_d']:.2f}")
    
    # MMD vs validation
    print(f"\n--- MMD^2 vs Validation ---")
    mmd2 = eval_mmd_multi_sigma(samples, val_data.astype(np.float32), EVAL_SIGMAS, cs=4000)
    vals = []
    for sigma in EVAL_SIGMAS:
        v = mmd2[sigma]
        vals.append(v)
        print(f"  σ={sigma:.2f}: {v:.6f}")
    print(f"  Mean: {np.mean(vals):.6f}")
    
    # Compare model distribution to target
    with torch.no_grad():
        p = model.get_probs().cpu().numpy()
    
    # Theoretical comparison
    eps = estimate_epsilon(
        np.load('Hack_data/blob_data/train_16q.npy').astype(np.float32), modes)
    p_target = compute_target_distribution(modes, eps)
    
    tv_dist = 0.5 * np.sum(np.abs(p - p_target))
    kl_dist = np.sum(p_target * np.log(np.clip(p_target, 1e-30, None) / np.clip(p, 1e-30, None)))
    print(f"\n--- Distribution Quality ---")
    print(f"  TV distance to target: {tv_dist:.4f}")
    print(f"  KL(target||model): {kl_dist:.6f}")
    
    # Save
    os.makedirs('output', exist_ok=True)
    np.save('output/samples_16q.npy', samples)
    torch.save(model.state_dict(), 'output/model_p1_v3.pt')
    print(f"\n--- Saved ---")
    print(f"  output/samples_16q.npy ({samples.shape})")
    print(f"  output/model_p1_v3.pt")
    print(f"\nTotal time: {time.time()-total_t0:.0f}s")
