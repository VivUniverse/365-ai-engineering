import torch

single_tensor = torch.tensor(3)
tensor_vector = torch.tensor([1, 2, 3])
tensor_matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print(single_tensor.shape)
print(single_tensor.ndim)
print(tensor_vector.shape)
print(tensor_vector.ndim)
print(tensor_matrix.shape)
print(tensor_matrix.ndim)
print()
print(torch.ones(2, 3))
print(torch.ones(2, 3).shape)
print(torch.ones(2, 3).ndim)
print(torch.zeros(2, 3))
print(torch.zeros(2, 3).shape)
print(torch.zeros(2, 3).ndim)
print()
weights = torch.rand(2, 3)
print(weights)
print(weights.shape)
print(weights.ndim)
