import torch


weights = torch.rand(4, 3, requires_grad=True)
bias = torch.rand(4, 1, requires_grad=True)
x = torch.tensor([[3], [4], [6]])
x = x.to(torch.float32)

# Formula: (m,n) @ (n,p) = (m,p)
# (n,p) = Input (x) - 3, 1
# (m,n) = m = weights, n = input row - 4, 3
# (m,p) = m = weights, p = input column - 4,1

print(weights.dtype)
print(x.dtype)
# Neuron's prediction = weight * input + bias
neuron_prediction = weights @ x + bias # @ = matrix multiplication

print(neuron_prediction)
print(neuron_prediction.shape)

# Math:
# [4, 3] @ [3, 1]
# [2, 1]
