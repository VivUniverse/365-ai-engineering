import torch

# Generate a seed and point it towards 42
torch.manual_seed(42)

embeddings = torch.randn(6) # int between 0 and 6

W_Q = torch.randn(6, 2)
W_K = torch.randn(6, 2)
W_V = torch.randn(6, 2)

query = embeddings @ W_Q
key = embeddings @ W_K
value = embeddings @ W_V

print(W_Q.shape)
print(query.shape)
print(key.shape)
print(value.shape)
