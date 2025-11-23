import torch
import torch.nn as nn


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layer, num_class, device) -> None:
        super(RNN, self).__init__()
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layer,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_class)
        self.num_layer = num_layer
        self.hidden_size = hidden_size
        self.device = device

    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layer, batch_size, self.hidden_size).to(self.device)
        out, _ = self.rnn(x, h0)
        out = self.fc(out[:, -1, :])  # use the final timestep representation
        return out
