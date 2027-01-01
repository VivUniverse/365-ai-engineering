import torch
import torch.nn as nn

embedding_layer = nn.Embedding(num_embeddings=10, embedding_dim=4)

word_index = torch.tensor([5])
vector = embedding_layer(word_index)

print(vector.shape)
print(vector)

