import torch

x = torch.tensor([2, 5])
m = torch.tensor([[4, 1], [3, 6]])

print("Result: ", torch.matmul(x, m))
print("Result with @: ", x @ m)


y = torch.tensor([5, 2])
w = torch.tensor([[3, 0, 2], [1, 5, 3]])

print("Result: ", torch.matmul(y, w))
print("Result with @: ", y @ w)
