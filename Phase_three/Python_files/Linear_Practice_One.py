import torch
import torch.nn as nn

torch.manual_seed(42)

layer = nn.Linear(2, 3)
word = torch.tensor([5.0, 2.0])
output = layer(word)

batch = torch.tensor([[5.0, 2.0], [1.0, 4.0]])

output_batch = layer(batch)

print(layer.weight)
print(layer.bias)
print(output)
print(output.shape)
print(output_batch)
print(output_batch.shape)
