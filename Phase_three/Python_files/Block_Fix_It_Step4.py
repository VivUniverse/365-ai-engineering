import torch
import torch.nn as nn

torch.manual_seed(42)


class Block(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.d_model = d_model
        self.q_tool = nn.Linear(d_model, d_model)
        self.k_tool = nn.Linear(d_model, d_model)
        self.v_tool = nn.Linear(d_model, d_model)
        self.ff_one = nn.Linear(d_model, hidden)
        self.relu = nn.ReLU()
        self.ff_two = nn.Linear(hidden, d_model)
        self.norm_one = nn.LayerNorm(d_model)
        self.norm_two = nn.LayerNorm(d_model)

    def forward(self, x):
        q = self.q_tool(x)
        v = self.v_tool(x)
        k = self.k_tool(x)
        raw = q @ k.T
        scaled = raw / (self.d_model ** 0.5)

        mask = torch.tril(torch.ones(3, 3))
        hide = mask == 0
        masked = scaled.masked_fill(hide, float('-inf'))
        weights = torch.softmax(masked, dim=-1)
        print("weights row sums:", weights.sum(dim=-1))
        print("weights:", weights)
        attended = weights @ v

        added_one = x + attended
        normed_one = self.norm_one(added_one)

        ff_out = self.ff_two(self.relu(self.ff_one(normed_one)))

        added_two = normed_one + ff_out
        return self.norm_two(added_two)


x = torch.tensor([[5.0, 2.0], [1.0, 3.0], [4.0, 0.0]])
block = Block(2, 3)
out = block(x)
print("in shape: ", x.shape)
print("out shape:", out.shape)
print("out:", out)
