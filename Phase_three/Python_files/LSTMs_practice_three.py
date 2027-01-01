import torch
import torch.nn as nn

# Layer: 6 numbers in per time step; h and c each have 5 slots.
lstm_layer = nn.LSTM(input_size=6, hidden_size=5, batch_first=True)

# Loss: Compares one step's 5 raw class scores to one correct class index
loss_function = nn.CrossEntropyLoss()

# Optimizer: needs the layer's weights so .step() knows what to adjust.
optimizer = torch.optim.SGD(lstm_layer.parameters(), lr=0.01)

num_epoch = 10

for epoch in range(num_epoch):
    # NEW: fresh random data every epoch (before, it was made once outside the loop)
    random_layer = torch.randn(1, 4, 6) # batch = 1, timesetp = 4, features = 6
    target = torch.randint(0, 5, (4, )) # One correct class (0-4) per time step

    # Reset both memories so nothing carries over from the last epoch
    h_0 = torch.zeros(1, 1, 5)
    c_0 = torch.zeros(1, 1, 5)

    # Clear gradients left over from the previous epoch
    optimizer.zero_grad()
    loss = 0

    # Forward pass: the 5-stage step runs once per timestep (4 times)
    # output = h at every step, shape (1, 4, 5); h_n and c_n = final h final c
    output, (h_n, c_n) = lstm_layer(random_layer, (h_0, c_0))

    # Per-time-setp loss, summed into one number
    for timestep in output: # peels off the batch dim -> (4, 5)
        for index, step in enumerate(timestep):# step = 5 scores, index = position
            loss += loss_function(step, target[index])

    print(loss)

    loss.backward() # gradients of the loss for every weight
    optimizer.step()   # nudge the weights using those gradients
