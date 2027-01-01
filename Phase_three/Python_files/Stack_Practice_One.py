import torch

key_1 = torch.tensor([6, 1])
key_2 = torch.tensor([0, 5])
key_3 = torch.tensor([4, 4])

key_table = torch.stack([key_1, key_2, key_3])

print(key_table)
print(key_table.shape)

# The key table will print a list of three lists for keys 1, 2, and 3.
# The shape of our key table is 2 rows and 3 columns


print(key_table.T) # [6, 0, 4], [1, 5, 4]
print(key_table.T.shape) # Shape: 2 Rows and 3 Columns.
