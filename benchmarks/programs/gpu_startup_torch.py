# The fixed cost every PyTorch GPU row pays before its work: interpreter start, the
# torch import, CUDA context creation and one tiny kernel with its transfers. The
# harness subtracts this time from each PyTorch GPU row.

import torch

x = torch.ones(1, 1, device="cuda")
print(f"ready {float((x + x).cpu()[0, 0]):.0f}")
