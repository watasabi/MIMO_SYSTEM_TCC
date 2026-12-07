"""Testes de correlação do `xcorrel` e de Billings nos resíduos do GOTA.

Não treina: usa os resíduos de um passo (semente 42) já salvos, nos três
cenários de 12 h, do GOTA, do XGBoost e do CatBoost. Grava em
`outputs/cv/figuras/xcorrel/`:

- `xcorrel_<saída>_<entrada>.pdf`: as seis funções do `xcorrel.m` (GOTA,
  sem futuro);
- `billings_<saída>_<entrada>.pdf`: os cinco testes de Billings e Voon;
- `resumo_correlacao.pdf`: % de atrasos fora da faixa de 95 %, por teste
  e modelo, média dos 12 pares saída x entrada (sem futuro);

e a tabela dos três cenários em `outputs/cv/report_xcorrel.txt`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_xcorrel.py
"""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import report_setpoint_stats as rss
from figure_style import (
    INPUT_NAMES,
    WIDTH,
    apply_style,
    panel_letter,
)

from mimo_sys.training.correlation_tests import (
    MAXLAG,
    billings_voon,
    confidence,
    xcorrel,
)

MODELS = {"gotaa_E": "GOTA", "xgboost": "XGBoost", "catboost": "CatBoost"}
SCENARIOS = ("sem_futuro_h12", "sp_pumps_h12", "sp_full_h12")
OUTPUT_SLUGS = ("vazao", "nivel", "pressao")
INPUT_SLUGS = ("bomba1", "bomba2", "bomba3", "entrada")
FIGS = rss.OUT / "figuras" / "xcorrel"
TABLE = rss.OUT / "report_xcorrel.txt"


def measured(model: str, scenario: str) -> np.ndarray:
    """Saída medida `(n, 3)` alinhada ao `residual_series` de um passo."""
    gap = np.full((rss.rrs.MAX_LAG + 1, 3), np.nan)
    parts = []
    for k in range(1, rss.N_FOLDS + 1):
        path = rss.PREDS / f"{model}_{scenario}_f{k}_s42.npz"
        parts += [np.load(path)["test_true"][:, 0], gap]
    return np.concatenate(parts)


def panels(
    tests: dict, band: float, ylabels: list[str], xlabel: str, name: str
) -> None:
    n = len(tests)
    rows = (n + 1) // 2
    fig, axes = plt.subplots(
        rows, 2, figsize=(WIDTH, 1.7 * rows), sharex=True, squeeze=False
    )
    for i, (ax, (lags, r), label) in enumerate(
        zip(axes.flat, tests.values(), ylabels)
    ):
        ax.axhspan(-band, band, color="0.85")
        ax.axhline(0, color="k", lw=0.5)
        ax.vlines(lags, 0, r, color="#0072b2", lw=1.2)
        ax.set_xlim(-MAXLAG - 1, MAXLAG + 1)
        top = max(1.2 * band, 1.1 * np.abs(r).max())
        ax.set_ylim(-top, top)
        ax.set_ylabel(label)
        panel_letter(ax, i)
    for ax in axes.flat[n:]:
        ax.remove()
    for ax in axes.flat[max(n - 2, 0) : n]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(FIGS / name)
    plt.close(fig)


def main() -> None:  # noqa: PLR0914 - linear report
    FIGS.mkdir(parents=True, exist_ok=True)
    apply_style()
    lines: list[str] = []
    summary: dict = {}
    for scenario in SCENARIOS:
        for model, label in MODELS.items():
            e, u = rss.residual_series(model, scenario, "1")
            y = measured(model, scenario)
            outside: dict[str, list] = {}
            for j in range(3):
                band = confidence(e[:, j])
                for q in range(len(INPUT_NAMES)):
                    six = xcorrel(e[:, j], u[:, q], y[:, j])
                    five = billings_voon(e[:, j], u[:, q])
                    lags = np.arange(-MAXLAG, MAXLAG + 1)
                    for i, r in enumerate(six.values(), 1):
                        outside.setdefault(f"F{i}", []).append(
                            np.mean(np.abs(r) > band)
                        )
                    for key, (_, r) in five.items():
                        outside.setdefault(key, []).append(
                            np.mean(np.abs(r) > band)
                        )
                    if (model, scenario) != ("gotaa_E", SCENARIOS[0]):
                        continue
                    pair = f"{OUTPUT_SLUGS[j]}_{INPUT_SLUGS[q]}.pdf"
                    panels(
                        {k: (lags, r) for k, r in six.items()},
                        band,
                        [rf"$r${k}" for k in six],
                        "atraso (h)",
                        f"xcorrel_{pair}",
                    )
                    panels(
                        five,
                        band,
                        [rf"$\phi$ {k}" for k in five],
                        r"atraso $\tau$ (h)",
                        f"billings_{pair}",
                    )
            summary[scenario, label] = {
                k: 100 * float(np.mean(v)) for k, v in outside.items()
            }
        keys = list(summary[scenario, "GOTA"])
        lines.append(
            f"# {scenario}: % de atrasos fora de ±1,96/√N "
            "(média dos 12 pares saída x entrada)"
        )
        lines.append(f"{'modelo':10s}" + "".join(f"{k:>10s}" for k in keys))
        for label in MODELS.values():
            lines.append(
                f"{label:10s}"
                + "".join(f"{summary[scenario, label][k]:10.1f}" for k in keys)
            )
        lines.append("")

    keys = list(summary[SCENARIOS[0], "GOTA"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    x = np.arange(len(keys))
    for i, (label, color) in enumerate(
        zip(MODELS.values(), ("#d55e00", "#0072b2", "#009e73"))
    ):
        values = [summary[SCENARIOS[0], label][k] for k in keys]
        ax.bar(x + 0.27 * (i - 1), values, 0.27, label=label, color=color)
    ax.axhline(5, color="k", lw=0.8, ls="--")
    ax.axvline(5.5, color="0.6", lw=0.8)
    ax.set_xticks(x, keys, rotation=45, ha="right")
    ax.set_ylabel("atrasos fora da faixa (%)")
    ax.legend(frameon=False, ncol=3)
    fig.savefig(FIGS / "resumo_correlacao.pdf")
    fig.savefig(FIGS / "resumo_correlacao.png", dpi=150)
    plt.close(fig)
    TABLE.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
