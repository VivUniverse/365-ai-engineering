import torch
from torch.utils.data import DataLoader

all_ids = [
    [0, 1, 2],   # the cat sleeps
    [0, 3, 4],   # the dog runs
    [0, 5, 6],   # the frog jumps
    [0, 7, 8],   # the bird sings
]

class ShiftDataset:
    # Constructor
    def __init__(self, all_ids):
        # instance attributes
        self.all_ids = all_ids

    def __len__(self):
        return len(self.all_ids)

    def __getitem__(self, i):
        IDs = self.all_ids[i]
        input_id = torch.tensor(IDs[:-1])
        target_id = torch.tensor(IDs[1:])

        return input_id, target_id

data = ShiftDataset(all_ids)
loader = DataLoader(data, batch_size=2, shuffle=False)

for input_batch, target_batch in loader:
    print(input_batch)
    print(target_batch)
    print(input_batch.size())

print("\n\n")
print(len(data))
print(data[2])
print(data[0])
