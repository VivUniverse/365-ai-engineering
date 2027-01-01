import torch

torch.manual_seed(42)

# three words, 6 numbers each (d_model = 6)
e1 = torch.randn(6)
e2 = torch.randn(6)
e3 = torch.randn(6)

# nine matrices, 6 ROWs x 2 COLUMNs each (d_k = 2), in this order
W_Q1 = torch.randn([6, 2])
W_K1 = torch.randn([6, 2])
W_V1 = torch.randn([6, 2])
W_Q2 = torch.randn([6, 2])
W_K2 = torch.randn([6, 2])
W_V2 = torch.randn([6, 2])
W_Q3 = torch.randn([6, 2])
W_K3 = torch.randn([6, 2])
W_V3 = torch.randn([6, 2])

# output matrix, AFTER the nine
W_O = torch.randn([6, 6])


def one_head(W_Q, W_K, W_V):
    query_1 = e1 @ W_Q
    key_table = torch.stack([e1 @ W_K, e2 @ W_K, e3 @ W_K])
    value_table = torch.stack([e1 @ W_V, e2 @ W_V, e3 @ W_V])
    raw_scores = query_1 @ key_table.T
    scaled_scores = raw_scores / 1.4142
    weights = torch.softmax(scaled_scores, dim=0)
    new_value = weights @ value_table
    return new_value


new_value1 = one_head(W_Q1, W_K1, W_V1)
new_value2 = one_head(W_Q2, W_K2, W_V2)
new_value3 = one_head(W_Q3, W_K3, W_V3)

joined_values = torch.cat([new_value1, new_value2, new_value3])
final = joined_values @ W_O

print(new_value1)
print(new_value2)
print(new_value3)
print(joined_values.shape)
print(final)
print(final.shape)
