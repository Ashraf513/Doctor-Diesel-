"""PyTorch multi-task MLP and 1D-CNN for diesel fault diagnosis.

Input dimensionality: 60 features (after VarianceThreshold drops 24 constant F_k columns).
Feature layout in the 60-dim vector:
  [0:12]  — pressure stats (Mp_1..6, mu_1..6)
  [12:36] — harmonic amplitudes (A_k1..24)
  [36:60] — harmonic phases (P_k1..24)
"""

import torch
import torch.nn as nn

N_HARMONICS = 24
_AK_START, _AK_END = 12, 36
_PK_START, _PK_END = 36, 60
_PRESSURE_END = 12


class FaultMLP(nn.Module):
    """Multi-task MLP: shared backbone → classifier head + regressor head."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_dims: tuple = (256, 128, 64),
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = self._build_backbone(n_features, hidden_dims, dropout_rate)
        self.clf_head = nn.Linear(hidden_dims[-1], n_classes)
        self.reg_head = nn.Linear(hidden_dims[-1], 1)

    @staticmethod
    def _build_backbone(in_dim: int, hidden_dims: tuple, dropout_rate: float) -> nn.Sequential:
        layers: list = []
        current_dim = in_dim
        for h_dim in hidden_dims:
            layers += [
                nn.Linear(current_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
            current_dim = h_dim
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple:
        shared = self.backbone(x)
        return self.clf_head(shared), self.reg_head(shared).squeeze(-1)


class Fault1DCNN(nn.Module):
    """1D-CNN over A_k/P_k harmonic sequence fused with a pressure MLP branch.

    CNN channels: amplitude A_k (indices 12:36) + phase P_k (indices 36:60).
    Pressure branch: Mp + mu features at indices 0:12.
    F_k columns are already removed by VarianceThreshold in the main pipeline.
    """

    def __init__(
        self,
        n_classes: int,
        n_harmonics: int = N_HARMONICS,
        n_harmonic_channels: int = 2,
        n_pressure_features: int = _PRESSURE_END,
        cnn_out_pool: int = 16,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_harmonic_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(cnn_out_pool),
            nn.Flatten(),
        )
        cnn_flat_dim = 64 * cnn_out_pool

        self.pressure_branch = nn.Sequential(
            nn.Linear(n_pressure_features, 32),
            nn.ReLU(),
        )

        fused_dim = cnn_flat_dim + 32
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.clf_head = nn.Linear(128, n_classes)
        self.reg_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple:
        amp = x[:, _AK_START:_AK_END]
        phase = x[:, _PK_START:_PK_END]
        harmonic_seq = torch.stack([amp, phase], dim=1)
        pressure = x[:, :_PRESSURE_END]

        cnn_out = self.cnn(harmonic_seq)
        pressure_out = self.pressure_branch(pressure)
        fused = self.fusion(torch.cat([cnn_out, pressure_out], dim=1))
        return self.clf_head(fused), self.reg_head(fused).squeeze(-1)
