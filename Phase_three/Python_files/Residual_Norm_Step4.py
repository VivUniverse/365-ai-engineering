import torch
import torch.nn as nn

word = torch.tensor([5.0, 2.0])
ff_out = torch.tensor([5.0, 12.0])

added = word + ff_out

norm_layer = nn.LayerNorm(2)
normed = norm_layer(added)

print(added)
print(normed.shape)
print(normed)
