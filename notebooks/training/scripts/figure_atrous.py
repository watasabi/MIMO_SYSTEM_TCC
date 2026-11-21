"""Figura da decomposição wavelet à trous de uma saída, para o artigo.

Uma semana da vazão de distribuição do treino do fold 1, centrada pela
média e decomposta em três detalhes e uma aproximação, com o mesmo
`atrous` do modelo (`gotas_wavelet.atrous`). Mostra que os componentes
somam a série e que cada um concentra uma faixa de períodos.

Uso (da raiz do repo):
    .venv/bin/python notebooks/training/scripts/figure_atrous.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from run_cv_benchmark import RAW

from mimo_sys.architectures.gotas_wavelet import atrous

OUT = Path.home() / "code/TCC_MIMO_SYS_overleaf/imagens/atrous_vazao.pdf"
START, HOURS, LEVELS = 300, 168, 3
COL = 4  # vazão de distribuição
PANELS = (
    "Série\ncentrada",
    "$w_1$\n(2–4 h)",
    "$w_2$\n(4–8 h)",
    "$w_3$\n(8–16 h)",
    "$c_3$\n(> 16 h)",
)

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
    }
)


def main() -> None:
    x = RAW[START : START + HOURS, COL].copy()  # cópia: RAW é compartilhado
    x -= x.mean()
    comps = atrous(
        torch.tensor(x, dtype=torch.float32).reshape(1, -1, 1), LEVELS
    )
    comps = comps[0, :, 0, :].numpy()
    assert np.allclose(comps.sum(axis=1), x, atol=1e-3)
    hours = np.arange(HOURS)
    fig, axes = plt.subplots(5, 1, figsize=(6.3, 5.6), sharex=True)
    axes[0].plot(hours, x, color="0.15", lw=1.0)
    for k, ax in enumerate(axes[1:]):
        ax.plot(hours, comps[:, k], color="#4c72b0", lw=1.0)
    for ax, label in zip(axes, PANELS, strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Hora da semana")
    axes[-1].set_xlim(0, HOURS)
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.3)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
