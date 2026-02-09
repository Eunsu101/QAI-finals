# qcbm_rule15_generator.py
from typing import List, Iterable

# ---------------------------
# 1) Validator (full check)
# ---------------------------

FORBIDDEN_4 = {(0, 1, 1, 0), (1, 0, 0, 1)}  # 0110, 1001

def parity(bits: Iterable[int]) -> int:
    p = 0
    for b in bits:
        p ^= (b & 1)
    return p

def validate_bitstring(x: List[int], verbose: bool = False) -> bool:
    """
    x: list of 0/1 length 15
    Returns True iff all constraints satisfied.
    """
    if len(x) != 15 or any(b not in (0, 1) for b in x):
        if verbose: print("Invalid length or non-binary values.")
        return False

    w = sum(x)
    if w not in (7, 8):
        if verbose: print(f"Weight constraint fail: weight={w}")
        return False

    # Window constraint: forbid 0110 and 1001 in any consecutive length-4 window
    for i in range(12):
        window = tuple(x[i:i+4])
        if window in FORBIDDEN_4:
            if verbose: print(f"Forbidden window at i={i+1}: {window}")
            return False

    # Define block parities
    p1 = parity(x[0:5])
    p2 = parity(x[5:10])
    p3 = parity(x[10:15])

    # (B) p1 = x8
    if p1 != x[7]:
        if verbose: print(f"Parity-lock (B) fail: p1={p1}, x8={x[7]}")
        return False

    # (C) p3 = x4 XOR x12
    if p3 != (x[3] ^ x[11]):
        if verbose: print(f"Parity-lock (C) fail: p3={p3}, x4^x12={(x[3]^x[11])}")
        return False

    # (A) p1 XOR p2 XOR p3 = 1
    if (p1 ^ p2 ^ p3) != 1:
        if verbose: print(f"Parity global (A) fail: p1^p2^p3={p1^p2^p3}")
        return False

    return True







