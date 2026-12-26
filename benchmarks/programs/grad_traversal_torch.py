import torch

N = 1024 * 1024
w = torch.full((1024, 1024), 0.5, requires_grad=True)
k = torch.tensor([0.5, 0.25, 2.0, 0.999999], requires_grad=True)
# The fold in closed form: element `i` is multiplied by `k[3]` once per element after it.
after = torch.arange(N - 1, -1, -1, dtype=torch.float32)
total = 0.0
for _ in range(50):
    w.grad = k.grad = None
    a = w * w * k[0] + w * k[1]
    b = w * a * k[2]
    loss = (b.flatten() * torch.pow(k[3], after)).sum()
    loss.backward()
    total = (loss + w.grad[1023, 1023] + k.grad[0]).item()
    with torch.no_grad():
        w -= w.grad * 0.0001
print(f"{total / 100000.0:.2f}")
