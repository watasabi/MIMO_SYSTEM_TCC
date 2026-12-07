"""Tabela e figura da ablação por componente do GOTA.

Lê as previsões do GOTA (`gotaa_E`) e de `run_gota_ablation.py`, sem
treinar. Cada bloco é um par cenário x fold, com o R² de teste médio das
3 saídas e das 3 sementes. Para cada peça retirada: média por cenário,
diferença para o GOTA, blocos em que o GOTA vence e Wilcoxon pareado com
correção de Holm. Grava `outputs/cv/report_gota_ablation.{txt,csv}` e
`outputs/cv/figuras/ablacao_gota.{pdf,png}`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_gota_ablation.py
"""

from __future__ import annotations

import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import run_setpoint as rs
from figure_style import WIDTH, apply_style
from run_gota_ablation import ABLATIONS, PREDS, SEEDS
from scipy import stats

SCENARIOS = (
    "sem_futuro_h6",
    "sem_futuro_h12",
    "sp_pumps_h6",
    "sp_pumps_h12",
    "sp_full_h6",
    "sp_full_h12",
)
OUT = rs.OUT / "report_gota_ablation"
FIG = rs.OUT / "figuras" / "ablacao_gota"


def blocks(name: str) -> np.ndarray:
    """`(cenário, fold)` R² de teste, média das saídas e das sementes."""
    return np.array(
        [
            [
                np.mean(
                    [
                        rs.test_r2(
                            dict(np.load(PREDS / f"{name}_{s}_f{k}_s{x}.npz")),
                            s,
                            k,
                        )
                        for x in SEEDS
                    ]
                )
                for k in range(1, 6)
            ]
            for s in SCENARIOS
        ]
    )


def main() -> None:
    full = blocks("gotaa_E")
    results = {p: blocks(f"gota_abl_{p}") for p in ABLATIONS}
    pvals = {
        p: stats.wilcoxon(full.ravel(), r.ravel()).pvalue
        for p, r in results.items()
    }
    # Holm: p ajustado, monotônico na ordem crescente.
    holm, running = {}, 0.0
    for i, p in enumerate(sorted(pvals, key=pvals.get)):
        running = max(running, min(1.0, (len(pvals) - i) * pvals[p]))
        holm[p] = running
    header = ["versão", *SCENARIOS, "média", "delta", "GOTA vence", "p Holm"]
    mean = [f"{v:.3f}" for v in full.mean(1)]
    rows = [["GOTA completo", *mean, f"{full.mean():.3f}", "", "", ""]]
    for p in sorted(results, key=lambda p: results[p].mean()):
        r = results[p]
        rows.append(
            [
                ABLATIONS[p][0],
                *[f"{v:.3f}" for v in r.mean(1)],
                f"{r.mean():.3f}",
                f"{r.mean() - full.mean():+.3f}",
                f"{int((full > r).sum())}/{full.size}",
                f"{holm[p]:.4f}",
            ]
        )
    with OUT.with_suffix(".csv").open("w", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header, *rows])
    text = "\n".join("\t".join(r) for r in [header, *rows])
    OUT.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(text)

    apply_style()
    order = sorted(results, key=lambda p: results[p].mean(), reverse=True)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    y = np.arange(len(order))
    for offset, h, color, cols in (
        (-0.2, "6 h", "#0072b2", slice(0, None, 2)),
        (0.2, "12 h", "#d55e00", slice(1, None, 2)),
    ):
        delta = [(results[p][cols] - full[cols]).mean() for p in order]
        ax.barh(y + offset, delta, 0.4, color=color, label=h)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [ABLATIONS[p][0] for p in order])
    ax.set_xlabel("variação do R² de teste em relação ao GOTA completo")
    ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
