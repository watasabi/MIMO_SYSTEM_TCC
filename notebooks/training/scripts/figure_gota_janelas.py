"""Janela do filtro do próprio passado de cada saída no GOTA treinado.

O GOTA extraído não tem filtros cruzados relevantes (a esparsidade zera o
passado das outras séries); o que sobra de memória é, para cada saída, a
referência $a_i$ (média da janela ou último valor) mais o resíduo de
Chebyshev. Linearizado em torno da média da janela, esse resíduo dá um
peso por atraso, como o polinômio A(z) de um ARX:

    w_ik(l) = ref_i(l) + c_ik(l) - (1/W) sum_l' c_ik(l'),
    c_ik(l) = sum_d gamma_ikld T_d'(0),  T_d'(0) = 1, 0, -3, 0, 5, ...

O último termo vem de o resíduo ler o passado centrado pela média. A
figura mostra w nos passos 1, 6 e 12, média e desvio dos 5 folds.

Uso (da raiz do repo):
    .venv/bin/python notebooks/training/scripts/figure_gota_janelas.py \
        [cenario]
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import optuna
from run_cv_all import OUT

SCENARIO = sys.argv[1] if len(sys.argv) > 1 else "full"
LAGS = 48
STEPS = (1, 6, 12)
NAMES = ("Vazão de distribuição", "Nível", "Pressão")
STORAGE = f"sqlite:///{OUT / 'optuna.db'}"
FIGURE = OUT.parent / "figures" / f"gota_janelas_{SCENARIO}.pdf"


def weights(fold: int) -> np.ndarray:
    """`(saídas, K, W)` peso de y_i(t - l + 1), l = 1..W, por passo."""
    z = np.load(
        OUT / f"gotas_aex_equacao_{SCENARIO}_f{fold}_sem_atencao_falhas.npz"
    )
    gamma = z["residual_coeffs"]  # (saídas, K, atrasos, grau)
    window = z["h"].shape[2]
    slope = np.array(
        [
            (-1) ** (d // 2) * (d + 1) if d % 2 == 0 else 0
            for d in range(gamma.shape[3])
        ],
        dtype=float,
    )
    lin = (gamma * slope).sum(-1)  # (saídas, K, atrasos)
    out = np.zeros((*lin.shape[:2], window))
    out[..., : lin.shape[2]] = lin
    out -= lin.sum(-1, keepdims=True) / window
    params = optuna.load_study(
        study_name=f"gotas_aex_{SCENARIO}_f{fold}", storage=STORAGE
    ).best_params
    if params["anchor"] == "last":
        out[..., 0] += 1.0
    else:
        out += 1.0 / window
    return out


def main() -> None:
    per_fold = [weights(k) for k in range(1, 6)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    lags = np.arange(1, LAGS + 1)
    for i, ax in enumerate(axes):
        for k in STEPS:
            w = np.stack([p[i, k - 1, :LAGS] for p in per_fold])
            ax.plot(lags, w.mean(0), label=f"k = {k}")
            ax.fill_between(
                lags, w.mean(0) - w.std(0), w.mean(0) + w.std(0), alpha=0.2
            )
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(NAMES[i], fontsize=10)
        ax.set_xlabel("atraso l (h)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("peso de $y_i(t-l+1)$")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=110)
    print(FIGURE)


if __name__ == "__main__":
    main()
