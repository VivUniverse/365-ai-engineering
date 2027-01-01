import torch

random_number = torch.randn(5, 6, 4)
# batch = 5, sequence length = 6, features = 4
print(random_number.size())
