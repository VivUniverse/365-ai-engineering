import torch

# QUESTION #1
tensor_a = torch.tensor([[22, 33, 44],[2, 6, 9]])
tensor_b = torch.tensor([[43], [11], [12]])

result = tensor_a @ tensor_b
result_two = torch.matmul(tensor_a, tensor_b)

print(result)
print(result.shape)
print(result.ndim)
print()
print(result_two)
print(result_two.shape)
print(result_two.ndim)

# (22 * 43) + (33 * 11) + (44 * 12)
# (2 * 43) + (6 * 11) + (9 * 12)

# 946 + 363 + 528 = 1837
# 86 + 66 + 108 = 260

# tensor([[1837], [260]])

# QUESTION #2
a = torch.tensor(4.0, requires_grad=True)
b = a**3
b.backward()
print(a.grad)

# Pedction
# 4 * 4 * 4 = 64
# 4.01 ** 3 = 64.481
# Backwards = 64.481 -  Value changes by over
# 48.1% of the increase.
# The Power rule is n * x ^ (n-1)
# n = 3, x = 4.0
# 3 * 4.0 ^ (n-1)
# 3 * 4.0 ^ 2
# 3 * 16 = 48
# Grad = 48
