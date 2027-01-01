import torch

q = torch.tensor([[2.0, 1.0], [1.0, 3.0], [0.0, 2.0]])
k = torch.tensor([[1.0, 2.0], [3.0, 0.0], [1.0, 1.0]])
v = torch.tensor([[5.0, 1.0], [2.0, 6.0], [4.0, 3.0]])

d_k = 2

raw = q @ k.T # We transpose because we need middle number to match: [3, 2] [3,2] = Crash. [3, 2] [2, 3] = Work.

scaled = raw / (d_k ** 0.5) # raw / sqrt of d_k

mask = torch.tril(torch.ones([3, 3]))
hide = mask == 0
masked = scaled.masked_fill(hide, float('-inf'))

weights = torch.softmax(masked, dim=-1)
result = weights @ v

print("raw:", raw)
print("scaled:", scaled)
print("masked:", masked)
print("weights:", weights)
print("result:", result)
print("result shape:", result.shape)
