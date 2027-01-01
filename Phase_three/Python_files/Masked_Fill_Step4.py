import torch

scores = torch.tensor([[2.0, 7.0, 3.0],
                       [8.0, 1.0, 12.0],
                       [10.0, 11.0, 13.0]])

hide = torch.tensor([[False, True, True],
                     [False, False, True],
                     [False, False, False]])

new_scores = scores.masked_fill(hide, -1)

print(scores)
print(new_scores)
