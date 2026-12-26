import torch
from torch.utils.checkpoint import checkpoint

STEPS, EVERY = 20000, 142


def stretch(w, u, h, steps):
    for _ in range(steps):
        h = torch.tanh(w @ h + u * 0.5)
    return h


w = (torch.eye(64) * 0.875).requires_grad_()
u = (torch.ones(64) * 0.125).requires_grad_()
total = 0.0
for _ in range(4):
    w.grad = u.grad = None
    h = torch.zeros(64)
    for start in range(0, STEPS, EVERY):
        h = checkpoint(stretch, w, u, h, min(EVERY, STEPS - start), use_reentrant=False)
    loss = (h * h).sum()
    loss.backward()
    total = (loss + w.grad[3, 5] + u.grad[2]).item()
    with torch.no_grad():
        w -= w.grad * 0.0001
print(f"{total:.3f}")
