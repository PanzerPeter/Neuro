# The rng_fill benchmark with NumPy: the same 4 rounds of a normal and a uniform float32 fill
# from one seeded Generator (PCG64), and the same checksum.

import numpy as np

n = 16777216
rng = np.random.default_rng(42)
variance = 0.0
mean = 0.0
for r in range(4):
    z = rng.standard_normal(n, dtype=np.float32)
    u = rng.random(n, dtype=np.float32)
    variance += float((z * z).sum()) / n
    mean += float(u.sum()) / n
print(f"variance x100 = {variance * 25.0:.0f}, mean x100 = {mean * 25.0:.0f}")
