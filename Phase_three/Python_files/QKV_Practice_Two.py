import torch

List = torch.tensor([3, 4])
Matrix = torch.tensor([[5, 2], [1, 6]])

result = List @ Matrix

print(result)
