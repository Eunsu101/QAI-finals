"""Quick gradient diagnostic for IQP model"""
import numpy as np
import torch
import sys
sys.path.insert(0, '.')

N_QUBITS = 16
N_STATES = 2**N_QUBITS
DEVICE = torch.device('cpu')

# Inline minimal code
def load_data():
    modes = np.load('Hack_data/blob_data/modes_16q.npy').astype(np.float32)
    train = np.load('Hack_data/blob_data/train_16q.npy').astype(np.float32)
    idx = np.zeros(len(train), dtype=np.int64)
    for i in range(N_QUBITS):
        idx += train[:, i].astype(np.int64) << i
    return modes, train, idx

def make_gens(n):
    gens = []
    for i in range(n):
        g = [0]*n; g[i]=1; gens.append(g)
    for i in range(n):
        for j in range(i+1,n):
            g = [0]*n; g[i]=1; g[j]=1; gens.append(g)
    return np.array(gens, dtype=np.int32)

def fwht(x):
    h = 1
    while h < x.shape[0]:
        x = x.reshape(-1, 2, h)
        a = x[:, 0, :]
        b = x[:, 1, :]
        x = torch.stack([a + b, a - b], dim=1).reshape(-1)
        h *= 2
    return x

modes, train_data, train_idx = load_data()
generators = make_gens(N_QUBITS)
print(f"Generators: {len(generators)}")

# Precompute signs
all_z = np.arange(N_STATES, dtype=np.int64)
Z = np.zeros((N_STATES, N_QUBITS), dtype=np.int8)
for i in range(N_QUBITS):
    Z[:, i] = (all_z >> i) & 1
Gz = (Z.astype(np.int32) @ generators.T) % 2
signs_t = torch.tensor(1.0 - 2.0 * Gz.astype(np.float32))

# Model
import torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.signs = signs_t
        self.theta = nn.Parameter(torch.zeros(136))
        self.N = N_STATES
    def get_probs(self):
        F = self.signs @ self.theta
        c = torch.cos(F)
        s = torch.sin(F)
        wr = fwht(c)
        wi = fwht(s)
        return (wr**2 + wi**2) / (self.N**2)

model = M()
train_idx_t = torch.tensor(train_idx, dtype=torch.long)

# Test 1: zero init
print("\n--- Zero init (theta=0) ---")
model.theta.data.fill_(0.0)
probs = model.get_probs()
print(f"p sum={probs.sum().item():.6f}, max={probs.max().item():.6e}, min={probs.min().item():.6e}")
loss = -torch.log(probs[train_idx_t]+1e-30).mean()
print(f"NLL={loss.item():.4f}")
loss.backward()
print(f"Grad: mean={model.theta.grad.abs().mean().item():.2e}, max={model.theta.grad.abs().max().item():.2e}")

# Test 2: data-dependent init
print("\n--- Data-dependent init ---")
model.zero_grad()
means = train_data.mean(axis=0)
data_pm = 2*train_data - 1
cov = np.cov(data_pm.T)
params = np.zeros(136, dtype=np.float32)
for j, g in enumerate(generators):
    sup = np.where(g)[0]
    if len(sup)==1:
        params[j] = np.arcsin(np.clip(np.sqrt(means[sup[0]]),0.01,0.99))
    elif len(sup)==2:
        params[j] = 0.3 * cov[sup[0], sup[1]]
with torch.no_grad():
    model.theta.copy_(torch.tensor(params))

F = signs_t @ model.theta
print(f"F: mean={F.mean().item():.2f}, std={F.std().item():.2f}, range=[{F.min().item():.2f},{F.max().item():.2f}]")

probs = model.get_probs()
print(f"p sum={probs.sum().item():.6f}, max={probs.max().item():.6e}")
loss = -torch.log(probs[train_idx_t]+1e-30).mean()
print(f"NLL={loss.item():.4f}")
loss.backward()
g = model.theta.grad
print(f"Grad: mean={g.abs().mean().item():.2e}, max={g.abs().max().item():.2e}")
print(f"Grad[:16] (1q): {g[:16].abs().mean().item():.2e}")
print(f"Grad[16:] (2q): {g[16:].abs().mean().item():.2e}")

# Test 3: small random init
print("\n--- Small random init (0.01*randn) ---")
model.zero_grad()
model.theta.data = torch.randn(136) * 0.01
probs = model.get_probs()
loss = -torch.log(probs[train_idx_t]+1e-30).mean()
print(f"NLL={loss.item():.4f}")
loss.backward()
print(f"Grad: mean={model.theta.grad.abs().mean().item():.2e}, max={model.theta.grad.abs().max().item():.2e}")

# Test 4: Try one step of optimization
print("\n--- 10 steps of Adam (lr=0.1) from small random ---")
model.zero_grad()
model.theta.data = torch.randn(136) * 0.01
opt = torch.optim.Adam(model.parameters(), lr=0.1)
for step in range(10):
    opt.zero_grad()
    probs = model.get_probs()
    loss = -torch.log(probs[train_idx_t]+1e-30).mean()
    loss.backward()
    opt.step()
    if step % 3 == 0:
        print(f"  step {step}: NLL={loss.item():.4f}, |grad|={model.theta.grad.abs().mean().item():.2e}")
