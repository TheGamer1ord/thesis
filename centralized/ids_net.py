"""
The neural net.

This is the model the thesis uses everywhere (UNSW, CICIDS2017, ToN-IoT).
It is small on purpose. Two hidden layers. Nothing fancy.

    input  ->  64  ->  32  ->  2
               relu    relu    (benign / attack)

Called by: train_neural_net.py
"""

from torch import nn

HIDDEN_1 = 64
HIDDEN_2 = 32


class SmallIDSNet(nn.Module):
    def __init__(self, how_many_inputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(how_many_inputs, HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_1, HIDDEN_2),
            nn.ReLU(),
            nn.Linear(HIDDEN_2, 2),
        )

    def forward(self, x):
        return self.layers(x)
