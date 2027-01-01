import torch

weight = torch.tensor(5.0, requires_grad=True)
target = 10.0
optimizer = torch.optim.SGD([weight], lr=0.01)
# Creates an optimizer

for epoch in range(5):  # "epoch" = one full pass through the training loop
    optimizer.zero_grad()          # NEW here — clear old gradients first
    output = weight * 2            # forward pass (placeholder "model")

    # (Small side note for later, not needed now: in real training with actual datasets, "epoch" more precisely means one full pass through all your training data — but for what you're doing right now, one epoch = one loop iteration is the correct mental model.)

    loss = (output - target) ** 2  # loss = error

    loss.backward()                # backward pass
    # Here's how, without needing full chain rule taught as a formal topic yet — just the piece you already know, reused. You already learned: derivative of (something)**2 with respect to that something is 2 × something. Applied here, that "something" is (output − target):
    # 2 × (output − target) = 2 × (10.0 − 10.0) = 2 × 0 = 0

    optimizer.step()               # optimizer step
    # new_weight = old_weight - (learning_rate * gradiant)

    print(f"epoch {epoch}: weight={weight.item()}, loss={loss.item()}")
