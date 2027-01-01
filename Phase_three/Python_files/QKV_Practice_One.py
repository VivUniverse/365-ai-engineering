import torch

e = torch.tensor([1, 4])

W_Q = torch.tensor([[2, 1], [0, 3]])
W_K = torch.tensor([[1, 0], [2, 1]])
W_V = torch.tensor([[3, 2], [1, 0]])

query = e @ W_Q
key = e @ W_K
value = e @ W_V

print(f"Query: {query}")
print(f"Key: {key}")
print(f"Value: {value}")
