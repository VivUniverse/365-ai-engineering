import torch

hidden = float('-inf')
print(hidden)

line = torch.tensor([1.5, 2.5, hidden])
print(line)

shares = torch.softmax(line, dim=0)
print(shares)
