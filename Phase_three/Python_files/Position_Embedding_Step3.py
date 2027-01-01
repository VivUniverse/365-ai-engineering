import torch
import torch.nn as nn

d_model = 8 # Number of nums in our word's list.

pair = d_model // 2 # Half of d_model.

w = torch.arange(pair) # 0, 1, 2, 3.

max_len = 5 # Max # of items in our sentence.

speed = 1/10000 ** (w/pair) # Speed

position = torch.arange(max_len).float()

turn_table = torch.outer(position, speed) # Multiplies them internally.

position_list = torch.zeros(max_len, d_model)
position_list[:, 0::2] = torch.sin(turn_table)
position_list[:, 1::2] = torch.cos(turn_table)

embeddings = nn.Embedding(9, d_model)
batch = torch.tensor([[0, 1], [0, 3]])

word = embeddings(batch)
pos = position_list[:2]
result = word + pos

print(word.shape)
print(pos.shape)
print(result.shape)
print(word[0,0])
print(result[0, 0])
