import torch

raw = torch.tensor([6.0, 4.0, 2.0])
values = torch.tensor([1.0, 5.0, 5.0])

weights = torch.softmax(raw, dim=0)
print(weights)
print(weights.sum())

contributions = weights * values
print(contributions)
print(contributions.sum())
