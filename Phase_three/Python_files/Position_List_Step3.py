import torch

d_model = 8
pair = 4
w = torch.arange(pair)
speed = 1/10000 ** (w/pair)

print(w)
print(w/pair)
print(10000 ** (w/pair))
print(speed)

max_len = 5
position = torch.arange(max_len)
turn_table = torch.outer(position, speed)

print(position)
print(turn_table)
print(turn_table.shape)

position_list = torch.zeros(max_len, d_model)
position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

print(position_list)
print(position_list[3])
print(position_list[3, 4])
