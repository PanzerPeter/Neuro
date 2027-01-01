import torch

torch.set_default_dtype(torch.float64)
i, j = torch.arange(16)[:, None], torch.arange(16)[None, :]
a = ((i * 5 + j * 3) % 7) * 0.02 - 0.04
x = torch.arange(16) * 0.05 - 0.3


def loss(x):
    h = torch.zeros(16)
    for _ in range(2000):
        h = torch.tanh(a @ h + x)
    return (h * h).sum()


total = 0.0
for _ in range(30):
    x.requires_grad_()
    value = loss(x)
    (g,) = torch.autograd.grad(value, x, create_graph=True)
    rows = torch.autograd.grad(g, x, torch.eye(16), is_grads_batched=True)[0]
    total = (value + g.sum() + rows[3, 5] + rows[7, 7]).item()
    x = (x - g * 0.001).detach()
print(f"{total:.6f}")
