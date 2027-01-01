import torch
import torch.nn as nn

# Matmul rule: (m,n) @ (n,p) = (m,p) - used to idenity the value of the input and weight.
# Forumla: x @ weights.T + bias -  main formula; what the loop uses.

layer1 = nn.Linear(3, 5)
layer2 = nn.Linear(5, 2)
x = torch.tensor([[3, 4, 5]])
x = x.to(torch.float32)

output = layer1(x)
output = torch.relu(output)
output2 = layer2(output)

print(output.shape)
print(output2.shape)
