import torch
import torch.nn as nn


class ABMIL(nn.Module):
    """Attention-Based MIL (Ilse et al., 2018) with gated attention."""

    def __init__(self, in_dim: int = 768, hidden: int = 256,
                 attn_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attn_V = nn.Linear(hidden, attn_dim)
        self.attn_U = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden, 1)

    def forward(
        self, feats: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # feats: (N, in_dim)
        h = self.encoder(feats)                           # (N, hidden)
        A = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        A = self.attn_w(A)                                # (N, 1)
        A = torch.softmax(A, dim=0)
        z = (A * h).sum(dim=0, keepdim=True)              # (1, hidden)
        logit = self.classifier(z).squeeze(-1)            # (1,)
        if return_attn:
            return logit, A.squeeze(-1)                   # (1,), (N,)
        return logit
