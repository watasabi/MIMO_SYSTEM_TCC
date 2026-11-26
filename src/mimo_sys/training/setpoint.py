"""Setpoint gain for models whose early steps cannot see `t + H`.

In the `setpoint` mode (`TrainConfig.future_known_mode`) the known
inputs are only given at the last horizon row. A model whose step `k`
reads only rows `<= k` of the horizon (LSTM/GRU decoders, GOTAS-W,
GOTAS-LPV, GOTAS-A, GOTAS-SS) would never use that value before the
last step. The wrapper adds, per step and output, a linear gain on the
setpoint relative to the window mean,

    y_i(t+k) += sum_q eta[k, i, q] (u_q(t+H) - mean_window u_q),

the same term the GOTA uses in this mode, so it stays an explicit gain.
"""

from __future__ import annotations

import torch
from torch import nn


class SetpointGainWrapper(nn.Module):
    """Wrapped model plus a per-step linear gain on the setpoint.

    Args:
        model: Forecaster `(b, P + H, n)` -> `(b, H, n_out)`.
        input_window: Past rows `P` in each window.
        output_window: Horizon `H`.
        n_outputs: Columns the model predicts.
        setpoint_idx: Nodes given only at `t + H`.
    """

    def __init__(
        self,
        model: nn.Module,
        input_window: int,
        output_window: int,
        n_outputs: int,
        setpoint_idx: list[int],
    ) -> None:
        super().__init__()
        self.model = model
        self.past_len = input_window
        self.register_buffer(
            "setpoint_idx", torch.tensor(setpoint_idx, dtype=torch.long)
        )
        self.gain = nn.Parameter(
            torch.zeros(output_window, n_outputs, len(setpoint_idx))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        past = x[:, : self.past_len, self.setpoint_idx]
        target = x[:, -1, self.setpoint_idx] - past.mean(dim=1)  # (b, q)
        return out + torch.einsum("bq,kiq->bki", target, self.gain)
