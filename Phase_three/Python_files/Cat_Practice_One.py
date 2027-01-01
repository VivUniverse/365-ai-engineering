import torch

head_1 = torch.tensor([4, 7])
head_2 = torch.tensor([6, 3])
head_3 = torch.tensor([2, 9])

stacked = torch.stack([head_1, head_2, head_3])
joined = torch.cat([head_1, head_2, head_3])

print(stacked)
print(stacked.shape)
print(joined)
print(joined.shape)
