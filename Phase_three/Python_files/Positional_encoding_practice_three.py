import torch

torch.manual_seed(42)

num_wheels = 4
num_positions = 2

wheels = torch.arange(num_wheels)
ratio = wheels / num_wheels
speed = 1/10000 ** ratio

positions = torch.arange(num_positions).float()
turn_table = torch.outer(positions, speed)

position_list = torch.zeros([num_positions, 2 * num_wheels])

position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

embeddings = torch.randn(num_positions, 2 * num_wheels)
with_position = position_list + embeddings

print(embeddings.shape)
print(position_list.shape)
print(with_position.shape)
print(with_position)
