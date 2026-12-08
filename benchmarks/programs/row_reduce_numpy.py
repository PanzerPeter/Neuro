# The row_reduce benchmark with NumPy: the same 200 rounds of a row sum and a row max over
# a float32 matrix, and the same checksum.

import numpy as np

n, m = 4096, 1024
i = np.arange(n).reshape(-1, 1)
j = np.arange(m).reshape(1, -1)
x = ((i * 7 + j * 3) % 4).astype(np.float32)
checksum = 0
for r in range(200):
    x[r, r] = 5.0
    sums = x.sum(axis=1)
    maxes = x.max(axis=1)
    checksum += int(sums[r]) + int(maxes[r + 1])
print(f"checksum = {checksum}")
