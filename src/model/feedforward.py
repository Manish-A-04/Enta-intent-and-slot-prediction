import torch.nn as nn

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), 
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), 
            nn.Dropout(dropout)
        )
    
    def forward(self, x): 
        return self.net(x)
