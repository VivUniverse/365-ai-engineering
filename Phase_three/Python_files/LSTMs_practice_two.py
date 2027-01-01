import torch
import torch.nn as nn

lstm_layer = nn.LSTM(input_size=6, hidden_size=5,
batch_first=True)
random_layer = torch.randn(1, 4, 6)
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(lstm_layer.parameters(), lr=0.01)
target = torch.randint(0, 5, (4,))
num_epoch = 10

for epoch in range(num_epoch):
    h_0 = torch.zeros(1, 1, 5)
    c_0 = torch.zeros(1, 1, 5)
    optimizer.zero_grad()
    loss = 0
    output, (h_n, c_n) = lstm_layer(random_layer, (h_0, c_0))

    for timestep in output:
        for index, step in enumerate(timestep):
            loss += loss_function(step, target[index])

    print(loss)
    loss.backward()
    optimizer.step()
