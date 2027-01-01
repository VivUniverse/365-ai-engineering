import torch
import torch.nn as nn

layer1 = nn.Linear(3, 5)
layer2 = nn.Linear(5, 3)
x = torch.tensor([[1.0, 0.0, 2.0]])
target = torch.tensor([[1.0, 0.0, 2.0]])

# Matmul rule: (m,n) @ (n,p) = (m,p) - used to idenity the value of the input and weight.
# Forumla: x @ weights.T + bias -  main formula; what the loop uses.

# layer1 = 3,5
# layer2 = 5,3
# x = 1,3

# (1, 3) @ (3, 5) = (1, 5) -- x @ weights.T + bias --
# After ReLU it remains the same shape - 1, 5
# (1, 5) @ (5, 3) = (1, 3) -- x @ weights.T + bias --
# This is all that happens in forward pass


optimizer = torch.optim.SGD(list(layer1.parameters()) + list(layer2.parameters()), lr=0.01)

for epoch in range(5): # "epoch" = one full pass through the training loop
    optimizer.zero_grad() # NEW here — clear old gradients first

    output = layer1(x)
    output = torch.relu(output) # Forward Pass
    output = layer2(output)

    loss = ((output - target) ** 2).mean() # loss = error

    loss.backward()  # Backward Pass
    # Here's how, without needing full chain rule taught as a formal topic yet — just the piece you already know, reused. You already learned: derivative of (something)**2 with respect to that something is 2 × something. Applied here, that "something" is (output − target):
    # 2 × (output − target) = 2 × ((1, 3) − (1,3)) = ???

    print(loss.item())

    optimizer.step()   # optimizer step
    # new_weight = old_weight - (learning_rate * gradiant)
