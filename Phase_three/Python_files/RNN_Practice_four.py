import torch
import torch.nn as nn

random_layer = torch.randn(5,6,5)
embedding_layer = nn.Embedding(num_embeddings=10,
embedding_dim=5)

rnn_layer = nn.RNN(input_size=5, hidden_size=8, batch_first=True)

word_index = torch.tensor([4])
vector = embedding_layer(word_index)

h_t = rnn_layer(random_layer)

print(h_t)
print()
print(h_t[0].size())
print(h_t[1].size())
