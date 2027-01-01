import torch
import torch.nn as nn

embedding_layer = nn.Embedding(num_embeddings=10,
embedding_dim=4)

word_index = torch.tensor([5])
vector = embedding_layer(word_index)

print(vector.size)
print(vector)

rnn_layer = nn.RNN(input_size=4, hidden_size=8, batch_first=True)
print(rnn_layer)

h_t = rnn_layer(vector)
print(h_t)

