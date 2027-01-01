import torch
import torch.nn as nn

embeddings = nn.Embedding(9, 6)

one_sentence = torch.tensor([0, 1, 2, 4])
print(embeddings(one_sentence))
print(embeddings(one_sentence).shape)

batch = torch.tensor([[0, 1], [0, 3]])

print(embeddings(batch).shape)
