import torch
import torch.nn as nn


class MDPriorEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class MDRegressionHead(nn.Module):
    def __init__(self, latent_dim, target_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, z):
        return self.net(z)


class MDPretrainModel(nn.Module):
    def __init__(self, input_dim, target_dim, encoder_hidden=256, latent_dim=64, head_hidden=128, dropout=0.2):
        super().__init__()
        self.encoder = MDPriorEncoder(
            input_dim=input_dim,
            hidden_dim=encoder_hidden,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        self.head = MDRegressionHead(
            latent_dim=latent_dim,
            target_dim=target_dim,
            hidden_dim=head_hidden,
            dropout=dropout,
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z)
