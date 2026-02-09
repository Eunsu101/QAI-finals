"""
Problem 1: 16-qubit QCBM - Binary Blobs Distribution Learning
================================================================
Hardware-Efficient Ansatz (HEA) with PyTorch state-vector simulation.

Architecture: |0>^n -> [RY-RZ layer + CNOT entangling] x depth -> measure
- Strictly more expressive than IQP baseline
- Direct NLL + MMD training on exact Born probabilities
- 16 qubits = 65536 states, fully tractable classically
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

DEPTH = 12           # circuit depth (layers of rotation + entangling)
NLL_EPOCHS = 800
NLL_LR = 0.02
MMD_EPOCHS = 1000
MMD_LR = 0.005
N_SAMPLES = 20000

TRAIN_SIGMAS = [0.6, 0.8, 1.0, 1.3]
EVAL_SIGMAS = [0.60, 0.68, 0.76, 0.83, 0.91, 0.99, 1.07, 1.14, 1.22, 1.30]


# ============================================================
# 1. Data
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
    emp = np.zeros(N_STATES, dtype=np.float64)
    for i in train_idx:
        emp[i] += 1.0
    emp /= len(train)
    return modes, train, val, train_idx, val_idx, emp


# ============================================================
# 2. State Vector Operations (differentiable)
# ============================================================
def apply_ry(state_re, state_im, qubit, theta, n_qubits):
    """Apply RY(theta) gate to qubit. RY = [[c,-s],[s,c]] where c=cos(t/2), s=sin(t/2)"""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    shape_hi = 2 ** (n_qubits - qubit - 1)
    shape_lo = 2 ** qubit
    re = state_re.reshape(shape_hi, 2, shape_lo)
    im = state_im.reshape(shape_hi, 2, shape_lo)
    r0, r1 = re[:, 0, :], re[:, 1, :]
    i0, i1 = im[:, 0, :], im[:, 1, :]
    nr0 =  c * r0 - s * r1
    nr1 =  s * r0 + c * r1
    ni0 =  c * i0 - s * i1
    ni1 =  s * i0 + c * i1
    return (torch.stack([nr0, nr1], dim=1).reshape(-1),
            torch.stack([ni0, ni1], dim=1).reshape(-1))


def apply_rz(state_re, state_im, qubit, theta, n_qubits):
    """Apply RZ(theta) gate. RZ = diag(e^{-it/2}, e^{it/2})"""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    shape_hi = 2 ** (n_qubits - qubit - 1)
    shape_lo = 2 ** qubit
    re = state_re.reshape(shape_hi, 2, shape_lo)
    im = state_im.reshape(shape_hi, 2, shape_lo)
    r0, r1 = re[:, 0, :], re[:, 1, :]
    i0, i1 = im[:, 0, :], im[:, 1, :]
    # |0> *= e^{-it/2} = cos(t/2) - i*sin(t/2)
    nr0 =  c * r0 + s * i0
    ni0 =  c * i0 - s * r0
    # |1> *= e^{it/2} = cos(t/2) + i*sin(t/2)
    nr1 =  c * r1 - s * i1
    ni1 =  c * i1 + s * r1
    return (torch.stack([nr0, nr1], dim=1).reshape(-1),
            torch.stack([ni0, ni1], dim=1).reshape(-1))


def apply_rx(state_re, state_im, qubit, theta, n_qubits):
    """Apply RX(theta) gate. RX = [[c,-is],[-is,c]]"""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    shape_hi = 2 ** (n_qubits - qubit - 1)
    shape_lo = 2 ** qubit
    re = state_re.reshape(shape_hi, 2, shape_lo)
    im = state_im.reshape(shape_hi, 2, shape_lo)
    r0, r1 = re[:, 0, :], re[:, 1, :]
    i0, i1 = im[:, 0, :], im[:, 1, :]
    # RX|0> = c|0> - is|1>
    nr0 = c * r0 + s * i1
    ni0 = c * i0 - s * r1
    nr1 = s * i0 + c * r1
    ni1 = -s * r0 + c * i1
    return (torch.stack([nr0, nr1], dim=1).reshape(-1),
            torch.stack([ni0, ni1], dim=1).reshape(-1))


# ============================================================
# 3. CNOT Permutation Precomputation
# ============================================================
def precompute_cnot_perm(control, target, n_qubits, device):
    """CNOT flips target bit when control bit is 1. Returns permutation indices."""
    N = 2 ** n_qubits
    all_idx = torch.arange(N, device=device)
    ctrl_bit = (all_idx >> control) & 1
    new_idx = all_idx ^ (ctrl_bit * (1 << target))
    return new_idx


# ============================================================
# 4. HEA-QCBM Model
# ============================================================
class HEAQCBM(nn.Module):
    """
    Hardware-Efficient Ansatz QCBM.
    |0>^n -> [RY-RZ rotations + CNOT brickwork] x depth -> RY-RZ -> measure
    
    Entangling pattern: 4x4 grid nearest-neighbor (horizontal + vertical)
    """
    def __init__(self, n_qubits, depth, device):
        super().__init__()
        self.n = n_qubits
        self.N = 2 ** n_qubits
        self.depth = depth
        
        # Total rotation layers = depth + 1 (one more at the end)
        n_layers = depth + 1
        self.ry_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.3)
        self.rz_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.1)
        
        # Build entangling pairs: 4x4 grid nearest-neighbor
        pairs_h = []  # horizontal neighbors
        pairs_v = []  # vertical neighbors
        for r in range(4):
            for c in range(4):
                idx = r * 4 + c
                if c < 3:
                    pairs_h.append((idx, idx + 1))
                if r < 3:
                    pairs_v.append((idx, idx + 4))
        
        # Precompute CNOT permutations
        self.cnot_perms_h = []
        self.cnot_perms_v = []
        for ctrl, tgt in pairs_h:
            perm = precompute_cnot_perm(ctrl, tgt, n_qubits, device)
            self.register_buffer(f'perm_h_{ctrl}_{tgt}', perm)
            self.cnot_perms_h.append(f'perm_h_{ctrl}_{tgt}')
        for ctrl, tgt in pairs_v:
            perm = precompute_cnot_perm(ctrl, tgt, n_qubits, device)
            self.register_buffer(f'perm_v_{ctrl}_{tgt}', perm)
            self.cnot_perms_v.append(f'perm_v_{ctrl}_{tgt}')
        
        n_params = n_layers * n_qubits * 2
        print(f"  HEA: depth={depth}, params={n_params}, "
              f"entangling={len(pairs_h)}h+{len(pairs_v)}v={len(pairs_h)+len(pairs_v)} CNOTs/layer")
    
    def get_probs(self):
        """Compute Born probabilities via state-vector simulation."""
        # |0...0> state
        state_re = torch.zeros(self.N, device=self.ry_params.device)
        state_re[0] = 1.0
        state_im = torch.zeros(self.N, device=self.ry_params.device)
        
        for d in range(self.depth + 1):
            # RY + RZ rotations on all qubits
            for i in range(self.n):
                state_re, state_im = apply_ry(state_re, state_im, i, 
                                               self.ry_params[d, i], self.n)
                state_re, state_im = apply_rz(state_re, state_im, i,
                                               self.rz_params[d, i], self.n)
            
            # Entangling layer (skip for the last rotation layer)
            if d < self.depth:
                # Horizontal CNOTs
                for name in self.cnot_perms_h:
                    perm = getattr(self, name)
                    state_re = state_re[perm]
                    state_im = state_im[perm]
                # Vertical CNOTs
                for name in self.cnot_perms_v:
                    perm = getattr(self, name)
                    state_re = state_re[perm]
                    state_im = state_im[perm]
        
        probs = state_re ** 2 + state_im ** 2
        probs = probs / probs.sum()  # normalize for numerical stability
        return probs
    
    @torch.no_grad()
    def sample(self, n_samples):
        p = self.get_probs().cpu().numpy()
        p = np.clip(p, 0, None)
        p /= p.sum()
        idx = np.random.choice(self.N, size=n_samples, p=p)
        bits = np.zeros((n_samples, self.n), dtype=np.int8)
        for i in range(self.n):
            bits[:, i] = (idx >> i) & 1
        return bits


# ============================================================
# 5. Data-Dependent Initialization
# ============================================================
def init_hea_from_data(model, train_data, modes):
    """
    Smart initialization:
    - First layer: set RY angles to produce correct bit marginals
    - Other layers: small random (already done in __init__)
    """
    means = train_data.mean(axis=0)
    with torch.no_grad():
        for i in range(model.n):
            # RY(theta)|0> = cos(t/2)|0> + sin(t/2)|1>
            # p(1) = sin^2(t/2) = means[i]
            # t = 2*arcsin(sqrt(means[i]))
            theta = 2 * np.arcsin(np.clip(np.sqrt(means[i]), 0.01, 0.99))
            model.ry_params.data[0, i] = float(theta)
            model.rz_params.data[0, i] = 0.0
        # Other layers: keep small random
        model.ry_params.data[1:] *= 0.1
        model.rz_params.data[1:] *= 0.05
    print(f"  Initialized: layer-0 RY matches marginals, rest small random")


# ============================================================
# 6. FWHT & Correlator MMD
# ============================================================
def fwht(x):
    h = 1
    while h < x.shape[0]:
        x = x.reshape(-1, 2, h)
        a = x[:, 0, :]
        b = x[:, 1, :]
        x = torch.stack([a + b, a - b], dim=1).reshape(-1)
        h *= 2
    return x


def compute_P_sigma(n, sigma, device):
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
# 7. Loss Functions
# ============================================================
def nll_loss(model, train_idx_t):
    probs = model.get_probs()
    return -torch.log(probs[train_idx_t] + 1e-30).mean()


def mmd_correlator_loss(model, data_corr_t, P_sigma_list):
    probs = model.get_probs()
    model_corr = fwht(probs)
    diff_sq = (data_corr_t - model_corr) ** 2
    loss = sum((Pw * diff_sq).sum() for Pw in P_sigma_list)
    return loss / len(P_sigma_list)


# ============================================================
# 8. Evaluation
# ============================================================
def eval_mode_kl(samples, modes):
    n_m = len(modes)
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(n_m)])
    assigns = np.argmin(d, axis=0)
    freq = np.array([np.sum(assigns == k) for k in range(n_m)], dtype=np.float64)
    freq /= len(samples)
    u = np.ones(n_m) / n_m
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
            ham = np.maximum(si[:, None] + sj[None, :] - 2*(xi @ xj.T), 0)
            for s in range(ns):
                kxx[s] += np.exp(-ham / (2*sigmas[s]**2)).sum()
    kxx -= nx

    for i in range(0, ny, cs):
        yi, si = Y[i:i+cs], sy[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:, None] + sj[None, :] - 2*(yi @ yj.T), 0)
            for s in range(ns):
                kyy[s] += np.exp(-ham / (2*sigmas[s]**2)).sum()
    kyy -= ny

    for i in range(0, nx, cs):
        xi, si = X[i:i+cs], sx[i:i+cs]
        for j in range(0, ny, cs):
            yj, sj = Y[j:j+cs], sy[j:j+cs]
            ham = np.maximum(si[:, None] + sj[None, :] - 2*(xi @ yj.T), 0)
            for s in range(ns):
                kxy[s] += np.exp(-ham / (2*sigmas[s]**2)).sum()

    return {sigmas[s]: kxx[s]/(nx*(nx-1)) + kyy[s]/(ny*(ny-1)) - 2*kxy[s]/(nx*ny) for s in range(ns)}


# ============================================================
# 9. Training Pipeline
# ============================================================
def train_model():
    print(f"Device: {DEVICE}")
    modes, train_data, val_data, train_idx, val_idx, emp_dist = load_data()
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    # Create model
    model = HEAQCBM(N_QUBITS, DEPTH, DEVICE).to(DEVICE)
    init_hea_from_data(model, train_data, modes)
    
    # Tensors
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    emp_dist_t = torch.tensor(emp_dist, dtype=torch.float32, device=DEVICE)
    data_corr_t = fwht(emp_dist_t).detach()
    P_sigma_list = [compute_P_sigma(N_QUBITS, s, DEVICE) for s in TRAIN_SIGMAS]
    
    # Quick sanity check
    with torch.no_grad():
        p = model.get_probs()
        print(f"  Init: p_sum={p.sum().item():.6f}, p_max={p.max().item():.4e}")
    
    # ---- Phase 1: NLL ----
    print(f"\n{'='*55}")
    print(f" Phase 1: NLL Training ({NLL_EPOCHS} epochs, lr={NLL_LR})")
    print(f"{'='*55}")
    opt = optim.Adam(model.parameters(), lr=NLL_LR)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=200, T_mult=2, eta_min=1e-4)
    
    best_nll = float('inf')
    best_params_nll = None
    t0 = time.time()
    
    for ep in range(NLL_EPOCHS):
        opt.zero_grad()
        loss = nll_loss(model, train_idx_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = loss.item()
        if lv < best_nll:
            best_nll = lv
            best_params_nll = {k: v.clone() for k, v in model.state_dict().items() 
                               if 'param' in k}
        
        if (ep + 1) % 100 == 0:
            with torch.no_grad():
                mc = fwht(model.get_probs())
                mmd_q = sum((Pw * (data_corr_t - mc)**2).sum() for Pw in P_sigma_list).item() / len(P_sigma_list)
            elapsed = time.time() - t0
            print(f"  Ep {ep+1:4d}: NLL={lv:.4f} (best={best_nll:.4f})  "
                  f"MMD_corr={mmd_q:.6f}  lr={opt.param_groups[0]['lr']:.5f}  "
                  f"[{elapsed:.0f}s]")
    
    # Restore best NLL params
    if best_params_nll:
        with torch.no_grad():
            for k, v in best_params_nll.items():
                getattr(model, k).copy_(v)
    print(f"  Phase 1 done: best NLL={best_nll:.4f} in {time.time()-t0:.0f}s")
    
    # ---- Phase 2: MMD ----
    print(f"\n{'='*55}")
    print(f" Phase 2: MMD Fine-tuning ({MMD_EPOCHS} epochs, lr={MMD_LR})")
    print(f"{'='*55}")
    opt = optim.Adam(model.parameters(), lr=MMD_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MMD_EPOCHS, eta_min=1e-5)
    
    best_mmd = float('inf')
    best_params_mmd = None
    t0 = time.time()
    
    for ep in range(MMD_EPOCHS):
        opt.zero_grad()
        l_mmd = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        # Optional: add small NLL regularization to prevent mode collapse
        l_nll = nll_loss(model, train_idx_t)
        loss = l_mmd + 0.0001 * l_nll
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = l_mmd.item()
        if lv < best_mmd:
            best_mmd = lv
            best_params_mmd = {k: v.clone() for k, v in model.state_dict().items()
                                if 'param' in k}
        
        if (ep + 1) % 200 == 0:
            elapsed = time.time() - t0
            print(f"  Ep {ep+1:4d}: MMD={lv:.8f} (best={best_mmd:.8f})  "
                  f"NLL={l_nll.item():.4f}  [{elapsed:.0f}s]")
    
    if best_params_mmd:
        with torch.no_grad():
            for k, v in best_params_mmd.items():
                getattr(model, k).copy_(v)
    print(f"  Phase 2 done: best MMD={best_mmd:.8f} in {time.time()-t0:.0f}s")
    
    return model, modes, val_data


# ============================================================
# 10. Main
# ============================================================
if __name__ == '__main__':
    total_t0 = time.time()
    print("=" * 60)
    print("  Problem 1: 16-qubit QCBM - Binary Blobs (HEA)")
    print("=" * 60)
    
    model, modes, val_data = train_model()
    
    # Generate samples
    print(f"\n--- Generating {N_SAMPLES} samples ---")
    samples = model.sample(N_SAMPLES)
    
    # Mode balance
    kl, freq = eval_mode_kl(samples, modes)
    print(f"\n--- Mode Balance ---")
    print(f"  KL divergence: {kl:.4f}")
    for k in range(8):
        bar = '#' * int(freq[k] * 160)
        print(f"  Mode {k}: {freq[k]*100:5.1f}% {bar}")
    
    # Blob correctness
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(8)])
    min_d = np.min(d, axis=0)
    print(f"\n--- Blob Correctness ---")
    for th in [0, 1, 2, 3]:
        print(f"  <={th} flips: {np.mean(min_d<=th)*100:.1f}%")
    print(f"  Mean dist: {min_d.mean():.2f}")
    
    # Sample-based MMD
    print(f"\n--- MMD^2 vs validation ---")
    mmd2 = eval_mmd_multi_sigma(samples, val_data.astype(np.float32), EVAL_SIGMAS, cs=4000)
    vals = []
    for sigma in EVAL_SIGMAS:
        v = mmd2[sigma]
        vals.append(v)
        print(f"  s={sigma:.2f}: {v:.6f}")
    print(f"  Mean: {np.mean(vals):.6f}")
    print(f"  Min:  {np.min(vals):.6f}")
    
    # Save
    os.makedirs('output', exist_ok=True)
    np.save('output/samples_16q.npy', samples)
    torch.save(model.state_dict(), 'output/model_p1_hea.pt')
    print(f"\n--- Saved ---")
    print(f"  output/samples_16q.npy ({samples.shape})")
    print(f"  output/model_p1_hea.pt")
    print(f"\nTotal time: {time.time()-total_t0:.0f}s")
