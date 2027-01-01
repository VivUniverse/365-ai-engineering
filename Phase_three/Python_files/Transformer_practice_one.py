import torch
import torch.nn as nn

loss_fn = nn.CrossEntropyLoss()
target = torch.tensor([0])                       # correct answer is always class 0

for x in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:         # x = the dial: raw score for the CORRECT class
    scores = torch.tensor([[x, 1.0, 0.1]])       # only the first number changes each pass
    prob = torch.softmax(scores, dim=1)[0, 0].item()   # probability the model gives class 0
    loss = loss_fn(scores, target).item()              # the colder/warmer number
    print(f"correct-class score {x} -> probability {prob:.4f} -> loss {loss:.4f}")
