import torch

VOCAB = 10000
i, j = torch.arange(VOCAB)[:, None], torch.arange(64)[None, :]
table = (((i * 7 + j * 13) % 64).float() * 0.125 - 4.0).requires_grad_()
ids = torch.arange(16384) * 7919 % VOCAB
total = 0.0
for _ in range(100):
    table.grad = None
    rows = torch.nn.functional.embedding(ids, table)
    kept = torch.where(rows > 0.5, rows, 0.0)
    loss = kept.max(dim=1).values.sum() + (kept * kept).mean()
    loss.backward()
    total = (loss + table.grad.max() + table.grad[7919, 5]).item()
    with torch.no_grad():
        table -= table.grad * 0.001
print(f"{total / 1000.0:.1f}")
