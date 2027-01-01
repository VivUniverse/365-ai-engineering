import torch

grid = torch.ones(3, 3)
mask = torch.tril(grid)

print(grid)
print(mask)
