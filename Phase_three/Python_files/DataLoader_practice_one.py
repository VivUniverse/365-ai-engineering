import random
import torch
from torch.utils.data import DataLoader


print("VERSION 1")
examples = [10, 20, 30, 40, 50, 60]
batch_size = 2

random.shuffle(examples)

for start in range(0, len(examples), batch_size):
    batch = examples[start:start + batch_size]
    print(batch)

print("VERSION 2")
examples = torch.tensor([10., 20., 30., 40., 50., 60.])
loader = DataLoader(examples, batch_size=2, shuffle=True)

for batch in loader:
    print(batch)


