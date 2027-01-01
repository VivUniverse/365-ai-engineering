import torch

table = torch.zeros(4, 5)

print(table)
print(torch.softmax(table, dim=0))
print(torch.softmax(table, dim=1))
