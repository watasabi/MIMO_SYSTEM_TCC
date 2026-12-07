"""Figuras de resultado da rodada de setpoint para o artigo.

Usa as previsões gravadas em `outputs/cv/preds_setpoint`, com as mesmas
origens válidas do relatório (`valid_origins`):

- `setpoint_r2_por_passo_h12.pdf`: R² médio das 3 saídas em cada passo
  do horizonte de 12 h, um painel por cenário, média dos 5 folds de
  teste (cada fold na média das sementes gravadas);
- `setpoint_r2_por_passo_sem_futuro_h12.pdf`: o mesmo, só no cenário
  `sem_futuro_h12`, o foco do artigo;
- `setpoint_serie_sem_futuro_h12_f5.pdf`: o teste do fold 5 no cenário
  `sem_futuro_h12`, medido e previsto pelo GOTA em previsões de 12 h sem
  sobreposição.

Uso (da raiz do repo):
    uv run python notebooks/training/scripts/figure_setpoint_results.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from report_cv_extended import BAD, FOLDS, N_FOLDS

from mimo_sys.training.benchmarks import valid_origins

ROOT = Path(__file__).resolve().parents[3]
PREDS = ROOT / "outputs" / "cv" / "preds_setpoint"
FIGURES = ROOT / "outputs" / "cv" / "figuras" / "artigo_setpoint"
WIDTH_IN = 6.3
H = 12
SCENARIOS = (
    ("sp_full_h12", "(a) sp_full"),
    ("sp_pumps_h12", "(b) sp_pumps"),
    ("sem_futuro_h12", "(c) sem futuro"),
)
# Modelo -> (rótulo, cor, estilo).
CURVES = {
    "gotaa_E": ("GOTA", "#c0392b", "-"),
    "xgboost": ("XGBoost", "#1f4e79", "-"),
    "catboost": ("CatBoost", "#2e86c1", "--"),
    "mpnn": ("MPNN", "#2e9e5b", "-"),
    "gru": ("GRU", "#27ae60", "-."),
    "sgn": ("Symbolic GN", "#8e44ad", ":"),
}
OUTPUTS = (
    ("Vazão de distribuição (l/s)", 0),
    ("Nível (m)", 1),
    ("Pressão (mca)", 2),
)

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
    }
)


# Os modelos do artigo, para a figura dos slides. O ARMAX fica de fora:
# a rodada de setpoint não gravou as previsões dele por origem.
ALL_CURVES = {
    "gotaa_E": ("GOTA", "#c0392b", "-"),
    "xgboost": ("XGBoost", "#1f4e79", "-"),
    "catboost": ("CatBoost", "#2e86c1", "--"),
    "mpnn": ("MPNN", "#2e9e5b", "-"),
    "gru": ("GRU", "#27ae60", "-."),
    "sgn": ("Symbolic GN", "#8e44ad", ":"),
    "mlp": ("MLP", "#d68910", "-"),
    "seq2seq_latent_gnn": ("Seq2SeqLatentGNN", "#a04000", "--"),
    "lstm": ("LSTM", "#17a589", ":"),
    "stemgnn": ("StemGNN", "#cb4335", ":"),
    "fourier_gnn": ("FourierGNN", "#5d6d7e", "--"),
}


def runs(model: str, scenario: str, fold: int) -> list[dict]:
    """Previsões gravadas de todas as sementes de um fold."""
    files = sorted(PREDS.glob(f"{model}_{scenario}_f{fold}_s*.npz"))
    return [dict(np.load(f)) for f in files]


def r2_steps(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """`(H,)` R² médio das saídas em cada passo, sobre as origens."""
    err = ((true - pred) ** 2).sum(axis=0)
    var = ((true - true.mean(axis=0)) ** 2).sum(axis=0)
    return (1 - err / var).mean(axis=1)


def horizon_curve(model: str, scenario: str) -> np.ndarray:
    """R² por passo, média dos folds de teste e das sementes."""
    per_fold = []
    for k in range(1, N_FOLDS + 1):
        rs = runs(model, scenario, k)
        n = len(rs[0]["test_true"])
        keep = valid_origins(BAD, FOLDS[k - 1].val_end, n, H)
        per_fold.append(
            np.mean(
                [
                    r2_steps(r["test_true"][keep], r["test_pred"][keep])
                    for r in rs
                ],
                axis=0,
            )
        )
    return np.mean(per_fold, axis=0)


def figure_horizon_one(scenario: str = "sem_futuro_h12") -> None:
    """R² por passo de um só cenário, o foco do artigo."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0))
    steps = np.arange(1, H + 1)
    for model, (label, color, style) in CURVES.items():
        curve = horizon_curve(model, scenario)
        ax.plot(steps, curve, style, color=color, lw=1.8, label=label)
    ax.set_xlabel("Passo do horizonte (horas)")
    ax.set_ylabel("R² médio das três saídas")
    ax.set_xticks(steps)
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"gota_r2_por_passo_{scenario}.pdf")
    plt.close(fig)


def figure_horizon_all(scenario: str = "sem_futuro_h12") -> None:
    """R² por passo dos modelos num cenário, para os slides."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4))
    steps = np.arange(1, H + 1)
    for model, (label, color, style) in ALL_CURVES.items():
        curve = horizon_curve(model, scenario)
        print(f"{scenario} {label} {curve[0]:.2f} -> {curve[-1]:.2f}")
        lw = 2.4 if model == "gotaa_E" else 1.4
        ax.plot(steps, curve, style, color=color, lw=lw, label=label)
    ax.set_xlabel("Passo do horizonte (horas)")
    ax.set_ylabel("R² médio das três saídas")
    ax.set_xticks(steps)
    ax.set_ylim(-1.5, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(
        ncol=1,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / f"todos_r2_por_passo_{scenario}.pdf")
    plt.close(fig)


def figure_horizon() -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(WIDTH_IN, 2.6), sharey=True, sharex=True
    )
    steps = np.arange(1, H + 1)
    for ax, (scenario, title) in zip(axes, SCENARIOS, strict=True):
        for model, (label, color, style) in CURVES.items():
            curve = horizon_curve(model, scenario)
            ax.plot(steps, curve, style, color=color, lw=1.6, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.grid(alpha=0.3)
        ax.set_xlabel("Passo (h)")
    axes[0].set_ylabel("R² médio das saídas")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=5,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "setpoint_r2_por_passo_h12.pdf")
    plt.close(fig)


def figure_series(
    scenario: str = "sem_futuro_h12",
    fold: int = 5,
    figsize: tuple[float, float] = (WIDTH_IN, 6.0),
    suffix: str = "",
    short_labels: bool = False,
) -> None:
    rs = runs("gotaa_E", scenario, fold)
    true = rs[0]["test_true"]
    pred = np.mean([r["test_pred"] for r in rs], axis=0)
    start = FOLDS[fold - 1].val_end
    origins = np.arange(0, len(true), H)
    hours = start + np.arange(len(origins) * H)
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    for ax, (label, i), letter in zip(axes, OUTPUTS, "abc", strict=True):
        ax.plot(hours, true[origins, :, i].ravel(), color="black", lw=1.2)
        ax.plot(hours, pred[origins, :, i].ravel(), color="#c0392b", lw=1.2)
        for o in origins:
            ax.axvline(start + o, color="0.85", lw=0.6, zorder=0)
        ax.set_ylabel(
            label.replace(" de distribuição", "") if short_labels else label
        )
        ax.text(0.01, 0.95, f"({letter})", transform=ax.transAxes, va="top")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Hora da série")
    fig.tight_layout()
    fig.savefig(FIGURES / f"gota_serie_{scenario}_f{fold}{suffix}.pdf")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_horizon()
    figure_horizon_one()
    figure_horizon_all()
    figure_series()
    figure_series(figsize=(10.0, 4.4), suffix="_slide", short_labels=True)
    for scenario, _ in SCENARIOS:
        for model, (label, *_) in CURVES.items():
            c = horizon_curve(model, scenario)
            print(scenario, label, f"{c[0]:.2f} -> {c[-1]:.2f}")
    print("figuras em", FIGURES)


if __name__ == "__main__":
    main()
