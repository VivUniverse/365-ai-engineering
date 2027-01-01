import torch

scores = torch.tensor([[1.5, 4.0, 2.5],
                       [2.0, 2.0, 6.0],
                       [0.5, 1.0, 1.5]])

mask = torch.tril(torch.ones(3,3))

hide = mask == 0
masked = scores.masked_fill(hide, float('-inf'))
weights = torch.softmax(masked, dim=-1)

print(masked)
print(weights)
