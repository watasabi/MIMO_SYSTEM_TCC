"""Filtros aprendidos do GOTA: respostas ao impulso e tabela.

Carrega os modelos salvos da rodada de setpoint
(`outputs/cv/models_setpoint/gotaa_E_<cenario>_f<k>_s<semente>.pt`), sem
retreinar, e extrai o filtro explícito de cada aresta,
`h_ijk(tau) = g_ijk a_ijk(tau)` (`GOTASAttention.kernel`), levado às
unidades físicas pela faixa do MinMax do treino:

- `gota_filtros_<cenario>.pdf`: resposta ao impulso das seis arestas mais
  fortes, somada nos passos do horizonte, média dos folds e das sementes,
  com a faixa de desvio entre eles;
- a tabela dos ganhos por faixa de atraso, em `outputs/cv/
  report_gota_filtros.{json,txt}`, com o corpo LaTeX pronto.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/figure_gota_filtros.py
"""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import run_setpoint as rs
import torch
from matplotlib.patches import FancyArrowPatch

from mimo_sys.training.data import FEATURE_COLS

MODELS = rs.OUT / "models_setpoint"
FIGURES = rs.OUT / "figuras" / "artigo_setpoint"
OUT = rs.OUT / "report_gota_filtros"
NAME = "gotaa_E"
SCENARIOS = ("sem_futuro_h12", "sp_full_h12")
SEEDS = (42, 43, 44)
# Fold de referência do artigo: o do melhor R², já usado na figura da
# série e cujas arestas mantidas estão todas no prior físico.
FOLD = 5
TOP = 6
# Atrasos mostrados: duas voltas do ciclo diário.
MAX_LAG = 48
# Abaixo deste valor, a célula da tabela ganha uma casa decimal a mais.
SMALL = 0.01
# Períodos dos fasores da tabela, em horas.
PERIODS = (48, 24, 12, 6)
# Arestas com força abaixo disto saem do grafo.
KEEP = 0.1
N_INPUTS = 4  # bombas e vazão de entrada; o resto são saídas
# Faixas de atraso, em horas.
BANDS = ((1, 3), (4, 6), (7, 12), (13, 24))
LABELS = {
    "freq_b1": "bomba 1",
    "freq_b2": "bomba 2",
    "freq_b3": "bomba 3",
    "vazao_entrada": "vazão de entrada",
    "vazao_distribuicao": "vazão de distrib.",
    "nivel_res": "nível",
    "pressao": "pressão",
}
UNITS = {
    "freq_b1": "Hz",
    "freq_b2": "Hz",
    "freq_b3": "Hz",
    "vazao_entrada": "l/s",
    "vazao_distribuicao": "l/s",
    "nivel_res": "m",
    "pressao": "mca",
}

WIDTH = 6.3  # polegadas: 16 cm, a largura da página
BAR = "#c0392b"  # vermelho do TCC antigo


def apply_style() -> None:
    """O mesmo estilo das demais figuras do artigo: STIX de 10 pt."""
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def kernels(scenario: str, folds: tuple[int, ...]) -> tuple:
    """`(fisico, normalizado, saidas)` filtros somados nos passos.

    A janela muda de tamanho entre os folds, e os folds 3 e 5 têm o
    oitavo nó do desbalanço acumulado: os filtros são cortados nos
    atrasos comuns e nas sete séries comuns a todos.
    """
    runs = []
    norm = []
    targets: list[int] = []
    for fold in folds:
        for seed in SEEDS:
            pt = MODELS / f"{NAME}_{scenario}_f{fold}_s{seed}.pt"
            if not pt.exists():
                continue
            saved = torch.load(pt, weights_only=False, map_location="cpu")
            model = saved["model"].cpu().eval()
            core = getattr(model, "model", model)
            # (i, k, j, lag) -> soma dos passos: efeito total no horizonte.
            h = core.kernel().sum(1).numpy()
            # Unidades físicas: a saída i volta à faixa dela, e a entrada
            # j é dividida pela faixa dela.
            pp = saved["preprocessor"]
            span = np.asarray(pp.scaler.data_max_) - np.asarray(
                pp.scaler.data_min_
            )
            targets = core.target_idx.tolist()
            n = len(FEATURE_COLS)
            h = h[:, :n, :MAX_LAG]
            norm.append(h)
            runs.append(
                h * span[targets][:, None, None] / span[None, :n, None]
            )
    # A janela mais curta entre os folds define os atrasos comparáveis.
    lags = min(h.shape[-1] for h in runs)
    return (
        np.stack([h[..., :lags] for h in runs]),
        np.stack([h[..., :lags] for h in norm]),
        targets,
    )


def strongest(h: np.ndarray, targets: list[int]) -> list[tuple[int, int]]:
    """As `TOP` arestas cruzadas mais fortes, pela norma do filtro.

    Na escala normalizada do treino, em que as arestas são comparáveis
    entre si; em unidades físicas, a faixa de cada série dominaria.
    """
    force = np.linalg.norm(h.mean(0), axis=-1)  # (i, j)
    pairs = [
        (i, j)
        for i in range(force.shape[0])
        for j in range(force.shape[1])
        if j != targets[i]
    ]
    pairs.sort(key=lambda p: -force[p])
    return pairs[:TOP]


def figure(
    scenario: str,
    h: np.ndarray,
    edges: list[tuple[int, int]],
    targets: list[int],
) -> None:
    """Resposta ao impulso das arestas mais fortes, como no TCC antigo."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.4), sharex=True)
    lags = np.arange(1, h.shape[-1] + 1)
    for ax, (i, j) in zip(axes.flat, edges, strict=True):
        mean = h[:, i, j].mean(0)
        sd = h[:, i, j].std(0)
        ax.bar(lags, mean, color=BAR, width=0.8)
        ax.errorbar(lags, mean, yerr=sd, fmt="none", ecolor="0.45", lw=0.5)
        ax.axhline(0, color="0.5", lw=0.6)
        src, dst = FEATURE_COLS[j], FEATURE_COLS[targets[i]]
        ax.set_title(f"{LABELS[src]} → {LABELS[dst]}", fontsize=9, pad=3)
        ax.set_ylabel(f"{UNITS[dst]} por {UNITS[src]}", fontsize=8)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    for ax in axes[-1]:
        ax.set_xlabel(r"atraso $\tau$ (h)", fontsize=9)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.4)
    fig.savefig(FIGURES / f"gota_filtros_{scenario}.pdf")
    plt.close(fig)


def strength_figure(scenario: str, hn: np.ndarray, targets: list[int]) -> None:
    """Força de cada aresta por faixa de atraso, com barra de cor."""
    bands = np.stack(
        [np.abs(hn[..., a - 1 : b]).sum(-1) for a, b in BANDS], axis=-1
    )  # (run, i, j, banda)
    force = bands.mean(0)
    names = [LABELS[c] for c in FEATURE_COLS]
    ticks = [f"{a}\u2013{b}" for a, b in BANDS]
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.6), sharex=True)
    vmax = float(force.max())
    for i, ax in enumerate(axes):
        im = ax.imshow(
            force[i], vmin=0, vmax=vmax, cmap="viridis", aspect="auto"
        )
        ax.set_yticks(range(len(names)), names)
        ax.set_title(
            f"({chr(97 + i)}) {LABELS[FEATURE_COLS[targets[i]]]}",
            loc="left",
            pad=3,
        )
        ax.tick_params(length=0)
    axes[-1].set_xticks(range(len(ticks)), ticks)
    axes[-1].set_xlabel("Faixa de atraso (h)")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, label="Força da aresta", shrink=0.75)
    fig.savefig(FIGURES / f"gota_forca_{scenario}.pdf")
    plt.close(fig)


def den(col: str) -> str:
    """Unidade do denominador, entre parênteses se for composta."""
    return f"({UNITS[col]})" if "/" in UNITS[col] else UNITS[col]


def phasor(h: np.ndarray, period: float) -> complex:
    """`H(f) = sum_tau h(tau) e^{-j 2 pi tau / P}` de um filtro."""
    tau = np.arange(1, h.shape[-1] + 1)
    return complex((h * np.exp(-2j * np.pi * tau / period)).sum())


def table(
    h: np.ndarray, edges: list[tuple[int, int]], targets: list[int]
) -> tuple[list[str], dict]:
    """Fasor de cada aresta em cada período: módulo e fase."""
    lines: list[str] = []
    rows: list[str] = []
    data: dict = {}
    mean = h.mean(0)
    for i, j in edges:
        src, dst = FEATURE_COLS[j], FEATURE_COLS[targets[i]]
        name = f"{LABELS[src]} $\\to$ {LABELS[dst]} ({UNITS[dst]}/{den(src)})"
        cells, vals = [], {}
        for period in PERIODS:
            z = phasor(mean[i, j], period)
            mod, ang = abs(z), np.degrees(np.angle(z))
            vals[str(period)] = [mod, ang]
            digits = 4 if mod < SMALL else 3
            num = f"{mod:.{digits}f}".replace(".", ",")
            cells.append(f"{num} $\\angle{ang:.0f}^\\circ$".replace("-", "-"))
        rows.append(f"\t\t{name} & " + " & ".join(cells) + r" \\ \hline")
        data[f"{src}->{dst}"] = vals
        lines.append(f"{name:50s} " + "  ".join(cells))
    return lines, {"linhas": rows, "valores": data}


def graph_figure(scenario: str) -> None:  # noqa: PLR0914 - linear
    """Subgrafo: setas coloridas pela força relativa, com barra de cor.

    Força: norma do filtro na escala normalizada, média dos cinco folds
    e das sementes, relativa à aresta cruzada mais forte.
    """
    forces = []
    for fold in range(1, 6):
        _, hn, targets = kernels(scenario, (fold,))
        forces.append(np.linalg.norm(hn, axis=-1).mean(0))  # (i, j)
    force = np.mean(forces, 0)
    for i, t in enumerate(targets):
        force[i, t] = 0.0
    force /= force.max()
    cmap = plt.get_cmap("viridis_r")
    norm = mpl.colors.Normalize(0, 1)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.3, 7.6)
    ax.set_aspect("equal")
    ax.axis("off")
    n = len(FEATURE_COLS)
    ys = np.linspace(7.1, 0.2, n)
    pos_s = {j: (3.2, ys[j]) for j in range(n)}
    pos_t = {0: (8.6, 6.0), 1: (8.6, 3.65), 2: (8.6, 1.3)}
    order = sorted(
        ((i, j) for i in range(3) for j in range(n) if force[i, j] >= KEEP),
        key=lambda p: force[p],
    )
    for i, j in order:
        ax.add_patch(
            FancyArrowPatch(
                pos_s[j],
                pos_t[i],
                arrowstyle="-|>",
                mutation_scale=10,
                lw=0.8 + 3.5 * force[i, j],
                color=cmap(norm(force[i, j])),
                shrinkA=9,
                shrinkB=17,
                connectionstyle="arc3,rad=0.05",
            )
        )
    fill = {j: ("#f2d0cf" if j < N_INPUTS else "#e1d7e8") for j in range(n)}
    for j, col in enumerate(FEATURE_COLS):
        ax.add_patch(
            plt.Circle(pos_s[j], 0.36, fc=fill[j], ec="0.2", lw=0.9, zorder=5)
        )
        ax.text(
            pos_s[j][0] - 0.5,
            pos_s[j][1],
            LABELS[col],
            ha="right",
            va="center",
            fontsize=9,
        )
    for i, t in enumerate(targets):
        ax.add_patch(
            plt.Circle(
                pos_t[i], 0.55, fc="#e1d7e8", ec="0.2", lw=0.9, zorder=5
            )
        )
        ax.text(
            pos_t[i][0] + 0.75,
            pos_t[i][1],
            LABELS[FEATURE_COLS[t]],
            ha="left",
            va="center",
            fontsize=9,
        )
    ax.text(3.2, 7.65, "emissores", ha="center", fontsize=9, weight="bold")
    ax.text(8.6, 7.0, "saídas", ha="center", fontsize=9, weight="bold")
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(
        sm, ax=ax, shrink=0.7, pad=0.0, label="força relativa da aresta"
    )
    fig.savefig(FIGURES / f"gota_grafo_{scenario}.pdf")
    plt.close(fig)


def main() -> None:
    apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    text: list[str] = []
    for scenario in SCENARIOS:
        h, hn, targets = kernels(scenario, (FOLD,))
        edges = strongest(hn, targets)
        figure(scenario, h, edges, targets)
        graph_figure(scenario)
        lines, tab = table(h, edges, targets)
        head = "  ".join(f"{p} h" for p in PERIODS)
        text.append(
            f"\n# {scenario}, fold {FOLD} ({h.shape[0]} sementes)"
            f"\n{'':48s} {head}"
        )
        text.extend(lines)
        text.append("\n" + "\n".join(tab["linhas"]))
        report[scenario] = tab
    OUT.with_suffix(".json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False)
    )
    OUT.with_suffix(".txt").write_text("\n".join(text))
    print("\n".join(text))
    print("\nfiguras em", FIGURES)


if __name__ == "__main__":
    main()
