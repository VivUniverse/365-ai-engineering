import torch
import torch.nn as nn

# Matmul rule: (m,n) @ (n,p) = (m,p) - used to idenity the value of the input and weight.
# Forumla: x @ weights.T + bias -  main formula; what the loop uses.
layer = nn.Linear(3, 4)
x = torch.tensor([[3, 4, 5]])
x = x.to(torch.float32)

print(layer.weight.shape)
output = layer(x)

print(output)
print(output.shape)
