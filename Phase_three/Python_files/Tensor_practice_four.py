import torch

z = torch.tensor(5.0, requires_grad=True)
w = z ** 2
w.backward()
print(z.grad)
