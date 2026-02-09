# QAI2 Finals - QCBM Quantum Generative Modeling

Quantum Circuit Born Machine (QCBM) implementation for QAI2 2026 Finals Competition.

## Problems

- **Problem 1**: 16-qubit Binary Blobs distribution learning (COMPLETED)
- **Problem 2**: 15-qubit rule-constrained distribution
- **Problem 3**: 30-qubit word generation
- **Problem 4**: 50-qubit QPU deployment

## Current Progress

### Problem 1: Binary Blobs (16q)

**Models:**
- `solve_p1_hea.py`: HEA v1 baseline (depth=12, ~73.9% blob correctness)
- `solve_p1_hea_v2.py`: HEA v2 with deeper circuit (depth=16, 3-phase training)
- `solve_p1_v3.py`: **Best model** - Analytical target distribution training (depth=14)

**Key improvements in v3:**
- Computes ideal target distribution p(x) analytically from modes + noise ε
- Trains with full 65536-state KL divergence (no sparse data issues)
- Target blob correctness: d≤2 = 95.9% (theoretical)

**Visualization:**
```bash
python visualize_p1.py  # Generates 6 comparison figures
```

## Setup

```bash
conda create -n qcbm python=3.10
conda activate qcbm
pip install torch numpy scipy matplotlib tqdm
```

For GPU (recommended):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Training

```bash
# Problem 1 - Best model (v3)
python solve_p1_v3.py

# Expected time: ~55min (CPU), ~6-12min (GPU RTX 3080)
```

## Data

Place data files in `Hack_data/`:
- `blob_data/`: modes_16q.npy, train_16q.npy, val_16q.npy
- `Public_Rule_Constrained_Distribution/`: samples 15q.npy, validation.py
- `30q_words/`: 30q_word.txt, top10_prefixes.npy
- `50q_words/`: 50q_word.txt

## Results

**Problem 1 (v1 baseline):**
- Mode KL: 0.003
- Mean MMD²: 0.006
- Blob correctness (d≤2): 73.9%
- Output: `output/samples_16q.npy` (20,000 samples)

## Architecture

**HEA-QCBM (Hardware-Efficient Ansatz):**
```
|0⟩^16 → [RY-RZ rotations + CNOT brickwork] × depth → measure
```

- State vector simulation: 2^16 = 65,536 complex amplitudes
- Training: NLL + MMD loss with RBF kernel
- Data-dependent initialization for better convergence

## References

- arXiv:2503.02934 - "Train on classical, deploy on quantum" (IQP baseline)
- arXiv:2511.01845 - "Born Ultimatum" (QCBM analysis)
- arXiv:2509.09033 - "Generative quantum advantage" (Google IDQNN)
