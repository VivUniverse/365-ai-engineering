import torch

W_Q = torch.tensor([[2.0, 1.0], [0.0, 3.0]])
W_K = torch.tensor([[1.0, 0.0], [2.0, 1.0]])
W_V = torch.tensor([[3.0, 2.0], [1.0, 0.0]])

e_1 = torch.tensor([1.0, 1.0])
e_2 = torch.tensor([2.0, 0.0])
e_3 = torch.tensor([0.0, 1.0])

# Math:
# [2.0, 0.0]
# [1.0, 3.0]
# 1.0 * 2.0 = 2.0
# 0.0 * 1.0 = 0.0
# 1.0 * 1.0 = 1.0
# 1.0 * 3.0 = 3.0
# q_1 = [2, 4] 2 Rows and 3 Columns.

q_1 = e_1 @ W_Q

k_1 = e_1 @ W_K
k_2 = e_2 @ W_K
k_3 = e_3 @ W_K
v_1 = e_1 @ W_V
v_2 = e_2 @ W_V
v_3 = e_3 @ W_V

key_table = torch.stack([k_1, k_2, k_3])
value_table = torch.stack([v_1, v_2, v_3])
raw_scores = (q_1 @ key_table.T) / 1.4142
weights = torch.softmax(raw_scores, dim=0)

print(key_table.shape)
print(value_table.shape)
print(f"Raw Scores: {raw_scores}")

print(f"Weights: {weights}") # 0.4545 + 0.1818 + 03636 = 0.9999 = 1.0000
print(f"Weight's sum: {weights.sum()}")

print(f"Value Table: {value_table}")
new_value = weights @ value_table
print(f"New Value: {new_value}")
print(f"New Value Shape: {new_value.shape}")

# Weights = [0.8789, 0.0022, 0.1189]
# Value Table:
#        [4., 2.]
#        [6., 4.]
#        [1., 0.]
# [4, 6, 1]
# [2, 4, 0]
# 0.8789 * 4 + 0.0022 * 6 + 0.1189 * 1
# 0.8789 * 2 + 0.0022 * 4 + 0.1189 * 0
# 3.5156 + 0.0132 + 0.1189 = 3.6477
# 1.7578 + 0.0088 + 0 = 1.7666
# New value = [3.6477, 1.7666]
# Shape = 2
