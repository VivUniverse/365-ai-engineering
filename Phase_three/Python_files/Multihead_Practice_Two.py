import torch

torch.manual_seed(42)

e_1 = torch.randn(6)
e_2 = torch.randn(6)
e_3 = torch.randn(6)

W_Q = torch.randn(6, 2)
W_K = torch.randn(6, 2)
W_V = torch.randn(6, 2)

q_1 = e_1 @ W_Q

key_table = torch.stack([e_1 @ W_K, e_2 @ W_K, e_3 @ W_K])
value_table = torch.stack([e_1 @ W_V, e_2 @ W_V, e_3 @ W_V])

raw_scores = q_1 @ key_table.T
scaled_scores = raw_scores / 1.4142
weights = torch.softmax(scaled_scores, dim=0)
new_value = weights @ value_table

print(key_table.shape)
print(raw_scores.shape)
print(weights.shape)
print(new_value.shape)
print(new_value)
