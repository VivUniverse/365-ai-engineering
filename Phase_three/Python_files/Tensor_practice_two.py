import torch

tensor_a = torch.tensor([[1, 2, 3], [4, 5, 6]])
tensor_b = torch.tensor([[10,20,30], [40,50,60]])

sum_result = tensor_a + tensor_b
product_result = tensor_a * tensor_b
quotent_result = tensor_a / tensor_b

print(sum_result)
print(product_result)
print(quotent_result)
