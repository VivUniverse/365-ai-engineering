import torch

grid = torch.ones(3,3)
mask = torch.tril(grid)
hide = mask == 0

print(mask)
print(hide)
