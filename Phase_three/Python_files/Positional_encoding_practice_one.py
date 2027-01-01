import torch

num_wheels = 2
wheels = torch.arange(2)
ratio = wheels/num_wheels
speed = 1 / 10000 ** ratio

positions = torch.arange(4).float()
turn_table = torch.outer(positions, speed)

print(wheels)
print(ratio)
print(speed)
print(positions)
print(turn_table)
print(turn_table.shape)
