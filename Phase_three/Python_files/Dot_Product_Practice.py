import torch

bank = torch.tensor([2., 1., 1.])
river = torch.tensor([1., 2., 2.])
sat = torch.tensor([1., 1., 1.])
watched = torch.tensor([0., 1., 1.])

print(torch.dot(bank, river))
print(torch.dot(bank, sat))
print(torch.dot(bank, watched))
