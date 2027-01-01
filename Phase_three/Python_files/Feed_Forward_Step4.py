import torch

word = torch.tensor([5.0, 2.0])

W_1 = torch.tensor([[1.0, -1.0, 2.0],
                    [0.0,  1.0, 1.0]])
W_2 = torch.tensor([[1.0, 0.0],
                    [2.0, 1.0],
                    [0.0, 1.0]])

step_one = word @ W_1
relu_step = torch.relu(step_one)
step_two = relu_step @ W_2

print(step_one)
print(relu_step)
print(step_two)
print(step_two.shape)
print(step_one.shape)
print(relu_step.shape)
