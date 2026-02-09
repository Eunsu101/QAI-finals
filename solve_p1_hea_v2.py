"""
Problem 1: 16-qubit QCBM - Binary Blobs (HEA v2)
==================================================
Improvements over v1:
  1. Depth 16 (up from 12) for more expressivity
  2. RX+RY+RZ rotations (3 params per qubit per layer → 816 params vs 416)
  3. Brickwork entangling pattern for better parallelism
  4. 3-phase training: NLL → Combined NLL+MMD → MMD fine-tune
  5. Better initialization and learning rate schedule
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time

N_QUBITS = 16
N_STATES = 2 ** N_QUBITS
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEPTH = 16
NLL_EPOCHS = 1200
NLL_LR = 0.025
COMBINED_EPOCHS = 600
COMBINED_LR = 0.008
MMD_EPOCHS = 600
MMD_LR = 0.003
N_SAMPLES = 20000

TRAIN_SIGMAS = [0.6, 0.8, 1.0, 1.3]
EVAL_SIGMAS = [0.60, 0.68, 0.76, 0.83, 0.91, 0.99, 1.07, 1.14, 1.22, 1.30]


# ============================================================
# Data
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
# Gate Operations
# ============================================================
def apply_ry(sr, si, q, t, n):
    c, s = torch.cos(t/2), torch.sin(t/2)
    hi, lo = 2**(n-q-1), 2**q
    sr, si = sr.reshape(hi,2,lo), si.reshape(hi,2,lo)
    r0,r1,i0,i1 = sr[:,0],sr[:,1],si[:,0],si[:,1]
    return (torch.stack([c*r0-s*r1, s*r0+c*r1],1).reshape(-1),
            torch.stack([c*i0-s*i1, s*i0+c*i1],1).reshape(-1))

def apply_rz(sr, si, q, t, n):
    c, s = torch.cos(t/2), torch.sin(t/2)
    hi, lo = 2**(n-q-1), 2**q
    sr, si = sr.reshape(hi,2,lo), si.reshape(hi,2,lo)
    r0,r1,i0,i1 = sr[:,0],sr[:,1],si[:,0],si[:,1]
    nr0 = c*r0+s*i0; ni0 = c*i0-s*r0
    nr1 = c*r1-s*i1; ni1 = c*i1+s*r1
    return (torch.stack([nr0,nr1],1).reshape(-1),
            torch.stack([ni0,ni1],1).reshape(-1))

def apply_rx(sr, si, q, t, n):
    c, s = torch.cos(t/2), torch.sin(t/2)
    hi, lo = 2**(n-q-1), 2**q
    sr, si = sr.reshape(hi,2,lo), si.reshape(hi,2,lo)
    r0,r1,i0,i1 = sr[:,0],sr[:,1],si[:,0],si[:,1]
    nr0 = c*r0+s*i1; ni0 = c*i0-s*r1
    nr1 = s*i0+c*r1; ni1 = -s*r0+c*i1
    return (torch.stack([nr0,nr1],1).reshape(-1),
            torch.stack([ni0,ni1],1).reshape(-1))

def precompute_cnot_perm(ctrl, tgt, n, dev):
    N = 2**n
    idx = torch.arange(N, device=dev)
    return idx ^ (((idx >> ctrl) & 1) * (1 << tgt))


# ============================================================
# HEA-QCBM v2
# ============================================================
class HEAQCBM_v2(nn.Module):
    def __init__(self, n_qubits, depth, device):
        super().__init__()
        self.n = n_qubits
        self.N = 2**n_qubits
        self.depth = depth
        n_layers = depth + 1
        
        # 3 rotation params per qubit per layer: RX, RY, RZ
        self.rx_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.15)
        self.ry_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.3)
        self.rz_params = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.1)
        
        # Brickwork entangling on 4x4 grid
        # Layer A: even horizontal + even vertical
        # Layer B: odd horizontal + odd vertical
        pairs_a = []  # even layer
        pairs_b = []  # odd layer
        
        # Horizontal: (r,c)-(r,c+1)
        for r in range(4):
            for c in range(0, 3, 2):  # even pairs: (0,1),(2,3)
                pairs_a.append((r*4+c, r*4+c+1))
            for c in range(1, 3, 2):  # odd pairs: (1,2)
                pairs_b.append((r*4+c, r*4+c+1))
        # Vertical: (r,c)-(r+1,c)
        for c in range(4):
            for r in range(0, 3, 2):  # even pairs
                pairs_a.append((r*4+c, (r+1)*4+c))
            for r in range(1, 3, 2):  # odd pairs
                pairs_b.append((r*4+c, (r+1)*4+c))
        
        # Precompute permutations
        self.perm_names_a = []
        self.perm_names_b = []
        for ctrl, tgt in pairs_a:
            name = f'pa_{ctrl}_{tgt}'
            self.register_buffer(name, precompute_cnot_perm(ctrl,tgt,n_qubits,device))
            self.perm_names_a.append(name)
        for ctrl, tgt in pairs_b:
            name = f'pb_{ctrl}_{tgt}'
            self.register_buffer(name, precompute_cnot_perm(ctrl,tgt,n_qubits,device))
            self.perm_names_b.append(name)
        
        n_params = n_layers * n_qubits * 3
        print(f"  HEA-v2: depth={depth}, params={n_params}, "
              f"entangling={len(pairs_a)}a+{len(pairs_b)}b")
    
    def get_probs(self):
        sr = torch.zeros(self.N, device=self.ry_params.device)
        sr[0] = 1.0
        si = torch.zeros(self.N, device=self.ry_params.device)
        
        for d in range(self.depth + 1):
            for i in range(self.n):
                sr, si = apply_rx(sr, si, i, self.rx_params[d,i], self.n)
                sr, si = apply_ry(sr, si, i, self.ry_params[d,i], self.n)
                sr, si = apply_rz(sr, si, i, self.rz_params[d,i], self.n)
            
            if d < self.depth:
                names = self.perm_names_a if d % 2 == 0 else self.perm_names_b
                for name in names:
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
# Initialization
# ============================================================
def init_from_data(model, train_data):
    means = train_data.mean(axis=0)
    with torch.no_grad():
        for i in range(model.n):
            theta = 2 * np.arcsin(np.clip(np.sqrt(float(means[i])), 0.01, 0.99))
            model.ry_params.data[0, i] = float(theta)
            model.rx_params.data[0, i] = 0.0
            model.rz_params.data[0, i] = 0.0
        # Small random for other layers
        model.rx_params.data[1:] *= 0.08
        model.ry_params.data[1:] *= 0.08
        model.rz_params.data[1:] *= 0.04


# ============================================================
# FWHT & MMD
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


# ============================================================
# Loss Functions
# ============================================================
def nll_loss(model, train_idx_t):
    p = model.get_probs()
    return -torch.log(p[train_idx_t] + 1e-30).mean()

def mmd_correlator_loss(model, data_corr_t, P_sigma_list):
    p = model.get_probs()
    mc = fwht(p)
    diff_sq = (data_corr_t - mc)**2
    return sum((Pw * diff_sq).sum() for Pw in P_sigma_list) / len(P_sigma_list)


# ============================================================
# Evaluation (same as v1)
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


# ============================================================
# Training
# ============================================================
def train_model():
    print(f"Device: {DEVICE}")
    modes, train_data, val_data, train_idx, val_idx, emp_dist = load_data()
    
    model = HEAQCBM_v2(N_QUBITS, DEPTH, DEVICE).to(DEVICE)
    init_from_data(model, train_data)
    
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    emp_dist_t = torch.tensor(emp_dist, dtype=torch.float32, device=DEVICE)
    data_corr_t = fwht(emp_dist_t).detach()
    P_sigma_list = [compute_P_sigma(N_QUBITS, s, DEVICE) for s in TRAIN_SIGMAS]
    
    with torch.no_grad():
        p = model.get_probs()
        nll_init = -torch.log(p[train_idx_t]+1e-30).mean().item()
        print(f"  Init: p_sum={p.sum():.6f}, NLL={nll_init:.4f}")
    
    # ---- Phase 1: Pure NLL ----
    print(f"\n{'='*55}")
    print(f" Phase 1: NLL ({NLL_EPOCHS} ep, lr={NLL_LR})")
    print(f"{'='*55}")
    opt = optim.Adam(model.parameters(), lr=NLL_LR)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=300, T_mult=2, eta_min=5e-5)
    
    best_nll = float('inf')
    best_state = None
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
            best_state = {k: v.clone() for k, v in model.state_dict().items()
                          if 'param' in k}
        
        if (ep+1) % 200 == 0:
            with torch.no_grad():
                mc = fwht(model.get_probs())
                mmd_q = sum((Pw*(data_corr_t-mc)**2).sum() for Pw in P_sigma_list).item()/len(P_sigma_list)
            print(f"  Ep {ep+1:4d}: NLL={lv:.4f} (best={best_nll:.4f})  "
                  f"MMD={mmd_q:.6f}  lr={opt.param_groups[0]['lr']:.5f}  "
                  f"[{time.time()-t0:.0f}s]")
    
    # Restore best
    if best_state:
        with torch.no_grad():
            for k, v in best_state.items():
                if hasattr(model, k):
                    getattr(model, k).copy_(v)
    print(f"  Phase 1 done: NLL={best_nll:.4f} [{time.time()-t0:.0f}s]")
    
    # ---- Phase 2: Combined NLL + MMD ----
    print(f"\n{'='*55}")
    print(f" Phase 2: Combined ({COMBINED_EPOCHS} ep, lr={COMBINED_LR})")
    print(f"{'='*55}")
    opt = optim.Adam(model.parameters(), lr=COMBINED_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=COMBINED_EPOCHS, eta_min=5e-5)
    
    best_combined = float('inf')
    best_state = None
    t0 = time.time()
    alpha = 0.3  # NLL weight, 1-alpha = MMD weight
    
    for ep in range(COMBINED_EPOCHS):
        opt.zero_grad()
        l_nll = nll_loss(model, train_idx_t)
        l_mmd = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        loss = alpha * l_nll + (1 - alpha) * l_mmd * 500  # Scale MMD to similar magnitude
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = l_mmd.item()
        if lv < best_combined:
            best_combined = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()
                          if 'param' in k}
        
        if (ep+1) % 150 == 0:
            print(f"  Ep {ep+1:4d}: NLL={l_nll.item():.4f}  "
                  f"MMD={lv:.8f} (best={best_combined:.8f})  [{time.time()-t0:.0f}s]")
    
    if best_state:
        with torch.no_grad():
            for k, v in best_state.items():
                if hasattr(model, k):
                    getattr(model, k).copy_(v)
    print(f"  Phase 2 done: MMD={best_combined:.8f} [{time.time()-t0:.0f}s]")
    
    # ---- Phase 3: Pure MMD ----
    print(f"\n{'='*55}")
    print(f" Phase 3: MMD Fine-tune ({MMD_EPOCHS} ep, lr={MMD_LR})")
    print(f"{'='*55}")
    opt = optim.Adam(model.parameters(), lr=MMD_LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MMD_EPOCHS, eta_min=1e-5)
    
    best_mmd = float('inf')
    best_state = None
    t0 = time.time()
    
    for ep in range(MMD_EPOCHS):
        opt.zero_grad()
        l_mmd = mmd_correlator_loss(model, data_corr_t, P_sigma_list)
        l_nll = nll_loss(model, train_idx_t)
        loss = l_mmd + 0.0001 * l_nll
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        
        lv = l_mmd.item()
        if lv < best_mmd:
            best_mmd = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()
                          if 'param' in k}
        
        if (ep+1) % 200 == 0:
            print(f"  Ep {ep+1:4d}: MMD={lv:.8f} (best={best_mmd:.8f})  "
                  f"NLL={l_nll.item():.4f}  [{time.time()-t0:.0f}s]")
    
    if best_state:
        with torch.no_grad():
            for k, v in best_state.items():
                if hasattr(model, k):
                    getattr(model, k).copy_(v)
    print(f"  Phase 3 done: MMD={best_mmd:.8f} [{time.time()-t0:.0f}s]")
    
    return model, modes, val_data


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    total_t0 = time.time()
    print("="*60)
    print("  Problem 1: 16-qubit QCBM - Binary Blobs (HEA v2)")
    print("="*60)
    
    model, modes, val_data = train_model()
    
    print(f"\n--- Generating {N_SAMPLES} samples ---")
    samples = model.sample(N_SAMPLES)
    
    kl, freq = eval_mode_kl(samples, modes)
    print(f"\n--- Mode Balance ---")
    print(f"  KL: {kl:.4f}")
    for k in range(8):
        print(f"  Mode {k}: {freq[k]*100:5.1f}%")
    
    d = np.stack([np.sum(np.abs(samples - modes[k]), axis=1) for k in range(8)])
    min_d = np.min(d, axis=0)
    print(f"\n--- Blob Correctness ---")
    for th in [0, 1, 2, 3]:
        print(f"  <={th}: {np.mean(min_d<=th)*100:.1f}%")
    print(f"  Mean dist: {min_d.mean():.2f}")
    
    print(f"\n--- MMD^2 vs validation ---")
    mmd2 = eval_mmd_multi_sigma(samples, val_data.astype(np.float32), EVAL_SIGMAS, cs=4000)
    vals = []
    for sigma in EVAL_SIGMAS:
        v = mmd2[sigma]
        vals.append(v)
        print(f"  s={sigma:.2f}: {v:.6f}")
    print(f"  Mean: {np.mean(vals):.6f}")
    
    os.makedirs('output', exist_ok=True)
    np.save('output/samples_16q.npy', samples)
    torch.save(model.state_dict(), 'output/model_p1_hea_v2.pt')
    print(f"\n  Saved to output/")
    print(f"  Total time: {time.time()-total_t0:.0f}s")
