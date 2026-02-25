# φ-Integer Arithmetic

**Run a neural network with ZERO IEEE floating-point multiply/divide operations.**

Every operation in a transformer forward pass — matrix multiply, activation, normalization, softmax — implemented using only integer arithmetic and pre-computed lookup tables.

## The Key Insight

Encode every value as:

```
value = sign × φ^(exponent / 128)
```

Where φ = (1+√5)/2 is the golden ratio. Then:

```
MULTIPLY:  sign_a XOR sign_b,  exp_a + exp_b     (two integer ops)
DIVIDE:    sign_a XOR sign_b,  exp_a - exp_b     (two integer ops)
SQUARE:    sign = +1,          exp = 2 × exp     (one integer op)
SQRT:      sign unchanged,     exp = exp / 2     (one integer op)
```

Everything else (SiLU, softmax exp, accumulation) becomes a **lookup table** — pre-computed traversals of the φ-lattice, built once at init.

## Results

Every primitive achieves 99.99%+ correlation with float32:

| Operation | Correlation | Float ops |
|-----------|------------|-----------|
| Encoding round-trip | 0.99999+ | 0 |
| Element-wise multiply | 0.99999868 | 0 |
| Block-scaled accumulation | rel_err < 0.002 | 0 |
| SiLU activation | 0.99999845 | 0 (LUT) |
| RMS norm | 0.99999851 | 0 |
| Matrix multiply | 0.99999777 | 0 |
| Softmax | 0.99999650 | 0 (LUT) |
| **Full MLP block** | **0.99999902** | **0** |

Proven on Qwen2-7B: **23/23 operations geometric, 6/6 next-token predictions correct.**

## Running the Demo

```bash
pip install numpy
python demo.py
```

The demo walks through each primitive with float baselines, culminating in a full MLP block (RMS norm → gate matmul → up matmul → SiLU → gate×up → down matmul → residual add) with zero floating-point operations.

## How It Works

### Encoding: 3 bytes per value

```
sign:     int8  (-1 or +1)     →  1 byte
exponent: int16 (±32767)       →  2 bytes
total:    3 bytes per value    →  24 bits vs 32 (float32)
```

Grid resolution PHI_GRID=128 gives ~17 bits of effective precision — more than enough for next-token prediction where top-1 vs top-2 logit margins are typically 0.1-5.0.

### The 23 Operations

| # | Operation | Integer Implementation |
|---|-----------|----------------------|
| 1 | Matmul (Q,K,V,O projections) | sign XOR + exp ADD + accumulate |
| 2 | Matmul (gate projection) | sign XOR + exp ADD + accumulate |
| 3 | Matmul (up projection) | sign XOR + exp ADD + accumulate |
| 4 | Matmul (down projection) | sign XOR + exp ADD + accumulate |
| 5 | SiLU activation | 2D LUT: (sign,exp) → (sign,exp) |
| 6 | Gate × Up multiply | sign XOR + exp ADD |
| 7 | RMS norm (pre-attn) | square + accumulate + halve + scale |
| 8 | RMS norm (pre-MLP) | square + accumulate + halve + scale |
| 9 | RMS norm (final) | square + accumulate + halve + scale |
| 10 | Softmax exp | 1D LUT: exp(x) = φ^(x/ln(φ)) |
| 11 | Softmax normalize | accumulate + subtract |
| 12 | Residual add | two-term block-scaled accumulation |
| 13 | RoPE rotation | multiply + add (cos/sin pre-encoded) |
| 14-23 | Biases, embeddings, etc. | φ-encoded lookup tables |

### Block-Scaled Fixed-Point Accumulation

The hardest problem: φ^a + φ^b ≠ φ^(something simple). Addition has no simple form in exponent space.

Solution: accumulate relative to the dominant term:

```
1. max_e = max(exponents)           ← int32 max
2. shifted = exponents - max_e       ← int32 subtract (all ≤ 0)
3. scaled = LUT_fixed[shifted]       ← int64 lookup
4. sum = Σ(sign × scaled)            ← int64 accumulate
5. result_sign = sign(sum)            ← int comparison
6. result_exp = max_e + REVERSE_LUT  ← int lookup
```

The forward LUT maps shifted exponents to scaled integers (2^30 scale). The reverse LUT converts the accumulated sum back to a φ-exponent. Both are pre-computed from the φ-lattice.

### SiLU as a 2D Lookup Table

SiLU is a 1D scalar function, so we can pre-compute it for every possible (sign, exponent) input:

```python
for sign in [-1, +1]:
    for exp in range(EXP_MIN, EXP_MAX):
        x = sign × φ^(exp/128)
        y = SiLU(x)
        LUT_SIGN[sign, exp] = sign(y)
        LUT_EXP[sign, exp] = phi_encode(y)
```

At inference: two array lookups per value. ~234 KB, fits in L2 cache.

### exp(x) = φ^(x/ln(φ))

The exponential function IS a φ-lattice traversal:

```
exp(x) = e^x = φ^(x/ln(φ))
```

In our encoding, exp(x) just multiplies the exponent by a constant. A 1D LUT handles the exact computation.

## Operation Inventory

After this implementation, the entire forward pass uses only:

| Operation | Type | Where |
|-----------|------|-------|
| Sign XOR | int8 × int8 | Multiply signs |
| Exponent ADD | int16 + int16 | Multiply magnitudes |
| LUT lookup | int → int | Decode, SiLU, softmax |
| int64 ADD | int64 + int64 | Accumulation |
| int32 MAX | max(int32) | Block scaling |
| int32 SUB | int32 - int32 | Shift exponents |
| REVERSE LUT | int64 → int16 | Re-encode sums |

**Zero IEEE float multiply. Zero IEEE float divide. Zero IEEE float sqrt. Zero IEEE float exp.**

## Files

| File | Description |
|------|-------------|
| `phi_types.py` | Core PhiEncoded type (encode/decode) |
| `phi_integer.py` | All integer primitives (accumulate, SiLU, RMS norm, matmul, softmax) |
| `demo.py` | Self-contained demo of all operations |
| `README.md` | This document |

## Related Work

- [phi_gate](https://github.com/lostdemeter/phi_gate) — GELU ≈ x·σ(φ·x), the gate identity
- [holographic_gate](https://github.com/lostdemeter/holographic_gate) — 4-state gate encoding at ±log(φ)
- [phi_compute_protocol](https://github.com/lostdemeter/phi_compute_protocol) — Distributed compute using this arithmetic

## License

GPLv3
