import torch
import torch.nn as nn


class Tower(nn.Module):
    def __init__(self, input_dim, hidden=128, out_dim=64, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(),
        )

    def forward(self, x):
        return self.net(x)


class PeptideClassifierTowers(nn.Module):
    def __init__(self, d_esm, d_manual, d_protein, n_classes=5, head_hidden=128, dropout=0.3):
        super().__init__()
        self.t_esm = Tower(d_esm, hidden=256, out_dim=128, p=0.2)
        self.t_manual = Tower(d_manual, hidden=128, out_dim=64, p=0.2)
        self.t_protein = Tower(d_protein, hidden=128, out_dim=64, p=0.2)
        fused_dim = 128 + 64 + 64
        if n_classes > 2:
            self.head = nn.Sequential(
                nn.Linear(fused_dim, head_hidden),
                nn.BatchNorm1d(head_hidden),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, n_classes)
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(fused_dim, head_hidden),
                nn.BatchNorm1d(head_hidden),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, 1)
            )

    def forward(self, x_esm, x_manual, x_protein):
        z = torch.cat([self.t_esm(x_esm), self.t_manual(x_manual), self.t_protein(x_protein)], dim=1)
        return self.head(z)


class ConditionalPeptideGelModel(nn.Module):
    def __init__(self, d_esm, d_manual, d_ph, d_md=0, head_hidden=128, dropout=0.3):
        super().__init__()
        self.seq_tower = Tower(d_esm + d_manual, hidden=256, out_dim=128, p=0.2)
        self.ph_tower = Tower(d_ph + 16, hidden=96, out_dim=48, p=0.2)
        self.ph_scalar_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.LeakyReLU(),
        )

        self.md_tower = None
        md_dim = 0
        if d_md and d_md > 0:
            self.md_tower = Tower(d_md, hidden=64, out_dim=32, p=0.2)
            md_dim = 32

        fused_dim = 128 + 48 + md_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x_esm, x_manual, x_ph, x_ph_value, x_md=None):
        seq_input = torch.cat([x_esm, x_manual], dim=1)
        ph_scalar = self.ph_scalar_encoder(x_ph_value)
        ph_input = torch.cat([x_ph, ph_scalar], dim=1)

        towers = [self.seq_tower(seq_input), self.ph_tower(ph_input)]
        if self.md_tower is not None:
            if x_md is None:
                raise ValueError("模型初始化了 md tower，但 forward 未提供 x_md。")
            towers.append(self.md_tower(x_md))

        fused = torch.cat(towers, dim=1)
        return self.head(fused)
