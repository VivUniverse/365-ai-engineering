import torch

grid = torch.tensor([[0.7, 0.3],
                     [0.4, 0.6],
                     [0.5, 0.5]])      # one line per mark
bonus = torch.tensor([1.0, 5.0, 2.0])  # one bonus per mark
scores = torch.tensor([20.0, 90.0])    # homework, exam

print(grid.shape)
print(grid.T.shape)

out = scores @ grid.T + bonus
print(out)
