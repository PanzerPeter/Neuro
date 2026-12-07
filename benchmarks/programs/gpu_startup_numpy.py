# The fixed cost every NumPy row of a GPU benchmark pays before its work: interpreter
# start and the numpy import. The harness subtracts this time from those rows.

import numpy as np

x = np.ones((1, 1), dtype=np.float32)
print(f"ready {float((x + x)[0, 0]):.0f}")
