import torch
import torch.nn as nn


image_grid = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]]
)

image = image_grid.to(torch.float32)
image = image.reshape(1, 1, 4, 4)


layer = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=2, stride=1)

layer.weight.data = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

layer.bias.data = torch.tensor([0.0])

output = layer(image)

print(output)
