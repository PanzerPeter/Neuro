import torch

w = (torch.eye(64) * 0.875).requires_grad_()
u = (torch.ones(64) * 0.125).requires_grad_()
xs = torch.ones(500, 64) * 0.5
total = 0.0
for _ in range(100):
    w.grad = u.grad = None
    h = torch.zeros(64)
    for x in xs:
        h = torch.tanh(w @ h + u * x)
    loss = (h * h).sum()
    loss.backward()
    total = (loss + w.grad[3, 5] + u.grad[2]).item()
    with torch.no_grad():
        w -= w.grad * 0.0001
print(f"{total:.3f}")
