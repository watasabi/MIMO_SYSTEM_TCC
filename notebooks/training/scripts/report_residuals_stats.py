"""Diagnóstico dos resíduos, hiperparâmetros escolhidos e Friedman-Nemenyi.

Sugestões da banca (Leandro dos S. Coelho, 2026-11-24). Lê só o que já está
salvo (`outputs/cv/preds`, `optuna.db`, `report_extended.json`); não treina.

1. Hiperparâmetros escolhidos: `best_params` dos 10 estudos (5 folds x 2
   cenários) de cada modelo.
2. Autocorrelação dos resíduos: ACF até 24 h e Ljung-Box Q(24).
3. Correlação cruzada entrada-resíduo (Billings): r_ue(τ) e a versão não
   linear r_{u²'e}(τ), com u²' = u² - média.
4. Média zero (teste t) e normalidade (Shapiro-Wilk) e gráfico Q-Q.
5. Friedman + Nemenyi do R² de teste (12 h, média das 3 saídas) com os 10
   blocos fold x cenário, e o diagrama de diferença crítica (Demšar, 2006).

Resíduos: semente 42, nível já combinado (`model_runs`). Dois tipos:
- 1 passo: e(t) = y(t) - ŷ(t | t-1), uma origem por hora;
- 12 h: janelas de simulação livre sem sobreposição, emendadas no tempo.
Origens que tocam falha de sensor viram NaN; os folds são separados por
um intervalo de NaN, para nenhum atraso cruzar dois folds.

Uso (da raiz do repo):
    S=notebooks/training/scripts/report_residuals_stats.py
    uv run --extra ml --extra tune --extra boost python $S
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from figure_style import ARTICLE_IMAGES, apply_style  # noqa: E402
from report_cv_extended import (  # noqa: E402
    BAD,
    FOLDS,
    N_FOLDS,
    OUT,
    RAW,
    H,
    model_runs,
)
from run_cv_benchmark import LABELS, STORAGE  # noqa: E402

from mimo_sys.training.benchmarks import valid_origins  # noqa: E402
from mimo_sys.training.data import INPUT_IDX  # noqa: E402

MODELS = (
    "gotas_sa",
    "xgboost",
    "catboost",
    "mlp",
    "lstm",
    "gru",
    "mpnn",
    "sgn",
    "stemgnn",
    "seq2seq_latent_gnn",
    "fourier_gnn",
    "armax",
)
# O GOTA final usa a busca do `gotas_aex` (`docs/14`, revisão de 22/11).
STUDY_OF = {"gotas_sa": "gotas_aex"}
FOCUS = ("gotas_sa", "xgboost", "catboost", "armax")
SCENARIOS = ("full", "pumps")
OUTPUTS = ("Vazão", "Nível", "Pressão")
INPUTS = ("Bomba 1", "Bomba 2", "Bomba 3", "Vazão de entrada")
SEED_INDEX = 0  # semente 42
MAX_LAG = 24
ALPHA = 0.05
FIGS = OUT / "figuras" / "residuos"
REPORT = OUT / "report_residuos.json"
TABLE = OUT / "report_residuos.txt"


# --------------------------------------------------------------------------
# Séries de resíduos
# --------------------------------------------------------------------------
def residual_series(
    model: str, scenario: str, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Resíduo `(n, 3)` e entradas `(n, 4)` dos 5 folds, com NaN nas falhas.

    `kind`: '1' (um passo) ou '12' (janelas de 12 h emendadas).
    """
    gap = np.full((MAX_LAG + 1, 3), np.nan)
    gap_u = np.full((MAX_LAG + 1, len(INPUT_IDX)), np.nan)
    res, inp = [], []
    for k in range(1, N_FOLDS + 1):
        run = model_runs(model, scenario, k)[SEED_INDEX]
        start = FOLDS[k - 1].val_end
        true, pred = run["test_true"], run["test_pred"]
        n = len(true)
        if kind == "1":
            e = true[:, 0] - pred[:, 0]
            e[~valid_origins(BAD, start, n, 1)] = np.nan
            rows = start + np.arange(n)
        else:
            idx = np.arange(0, n - H + 1, H)
            ok = valid_origins(BAD, start, n, H)[idx]
            e = (true[idx] - pred[idx]).copy()
            e[~ok] = np.nan
            e = e.reshape(-1, 3)
            rows = start + np.arange(len(e))
        res += [e, gap]
        inp += [RAW[rows][:, INPUT_IDX], gap_u]
    return np.concatenate(res), np.concatenate(inp)


def xcorr(x: np.ndarray, y: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Correlação r_xy(τ) = corr(x(t-τ), y(t)), ignorando pares com NaN.

    Normaliza pelas variâncias de toda a série (como a ACF clássica), para
    que a faixa ±1,96/√N valha sob a hipótese de ruído branco.
    """
    xc, yc = x - np.nanmean(x), y - np.nanmean(y)
    n = np.sum(~np.isnan(x) & ~np.isnan(y))
    den = np.sqrt(np.nansum(xc**2) * np.nansum(yc**2)) / n
    out = []
    for tau in lags:
        if tau >= 0:
            a, b = xc[: len(xc) - tau], yc[tau:]
        else:
            a, b = xc[-tau:], yc[: len(yc) + tau]
        out.append(np.nanmean(a * b) / den)
    return np.array(out)


def ljung_box(e: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Q(24) de Ljung-Box sobre a ACF com NaN; devolve (Q, p, acf)."""
    lags = np.arange(1, MAX_LAG + 1)
    r = xcorr(e, e, lags)
    n = np.sum(~np.isnan(e))
    q = n * (n + 2) * np.sum(r**2 / (n - lags))
    return float(q), float(stats.chi2.sf(q, MAX_LAG)), r


# --------------------------------------------------------------------------
# 1. Hiperparâmetros escolhidos
# --------------------------------------------------------------------------
def chosen_hyperparameters() -> dict[str, dict[str, list]]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out: dict[str, dict[str, list]] = {}
    for model in MODELS:
        params: dict[str, list] = {}
        for scenario in SCENARIOS:
            for k in range(1, N_FOLDS + 1):
                name = f"{STUDY_OF.get(model, model)}_{scenario}_f{k}"
                best = optuna.load_study(
                    study_name=name, storage=STORAGE
                ).best_params
                for key, value in best.items():
                    params.setdefault(key, []).append(value)
        out[model] = params
    return out


def describe(values: list) -> str:
    """Moda (contagem/10) para categóricos e inteiros; mediana e faixa."""
    if all(isinstance(v, float) for v in values):
        v = np.array(values)
        return f"mediana {np.median(v):.3g} [{v.min():.3g}; {v.max():.3g}]"
    mode, count = Counter(values).most_common(1)[0]
    others = sorted({str(v) for v in values})
    return f"{mode} ({count}/{len(values)}); valores {', '.join(others)}"


# --------------------------------------------------------------------------
# 5. Friedman + Nemenyi
# --------------------------------------------------------------------------
def friedman_nemenyi(scenarios: tuple[str, ...]) -> dict:
    data = json.loads((OUT / "report_extended.json").read_text())
    # (blocos, modelos): R² médio das 3 saídas em 12 h, média das sementes.
    r2 = np.array(
        [
            [
                data[s]["modelos"][m]["test"]["r2"]["por_fold_media"][k]
                for m in MODELS
            ]
            for s in scenarios
            for k in range(N_FOLDS)
        ]
    )
    n_blocks, k_models = r2.shape
    ranks = np.array([stats.rankdata(-row) for row in r2])
    mean_rank = ranks.mean(axis=0)
    chi2, p = stats.friedmanchisquare(*r2.T)
    # Iman-Davenport: correção F do Friedman, menos conservadora.
    f_id = (n_blocks - 1) * chi2 / (n_blocks * (k_models - 1) - chi2)
    p_id = stats.f.sf(f_id, k_models - 1, (k_models - 1) * (n_blocks - 1))
    se = np.sqrt(k_models * (k_models + 1) / (6 * n_blocks))
    q_alpha = stats.studentized_range.ppf(1 - ALPHA, k_models, np.inf)
    cd = q_alpha / np.sqrt(2) * se
    pvals = np.ones((k_models, k_models))
    for i in range(k_models):
        for j in range(k_models):
            if i != j:
                z = abs(mean_rank[i] - mean_rank[j]) / se
                pvals[i, j] = stats.studentized_range.sf(
                    z * np.sqrt(2), k_models, np.inf
                )
    return {
        "blocos": n_blocks,
        "modelos": list(MODELS),
        "posicao_media": dict(zip(MODELS, mean_rank.round(3).tolist())),
        "friedman_chi2": round(float(chi2), 3),
        "friedman_p": float(p),
        "iman_davenport_F": round(float(f_id), 3),
        "iman_davenport_p": float(p_id),
        "cd": round(float(cd), 3),
        "nemenyi_p": {
            MODELS[i]: dict(zip(MODELS, pvals[i].round(4).tolist()))
            for i in range(k_models)
        },
    }


def cd_diagram(res: dict, name: str, path: Path | None = None) -> None:  # noqa: PLR0914
    """Diagrama de diferença crítica (Demšar, 2006).

    Régua das posições médias (1 = melhor, à esquerda); a metade melhor é
    rotulada à esquerda e a pior à direita; barras grossas ligam grupos de
    modelos cuja amplitude de posições fica abaixo da CD.
    """
    ranks = res["posicao_media"]
    order = sorted(ranks, key=ranks.get)
    k = len(order)
    cd = res["cd"]
    half = (k + 1) // 2
    # Grupos maximais de modelos cuja amplitude de posições é < CD.
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[order[j + 1]] - ranks[order[i]] < cd:
            j += 1
        if j > i and not any(g[0] <= i and j <= g[1] for g in groups):
            groups.append((i, j))
    y_axis, step = 0.0, 0.45
    y_bars = [-0.25 - 0.18 * g for g in range(len(groups))]
    y_first = min(y_bars, default=-0.2) - 0.45
    fig, ax = plt.subplots(figsize=(6.3, 0.45 * half + 1.6))
    ax.axis("off")
    ax.hlines(y_axis, 1, k, color="k", lw=0.8)
    for t in range(1, k + 1):
        ax.vlines(t, y_axis, y_axis + 0.12, color="k", lw=0.8)
        ax.text(t, y_axis + 0.2, str(t), ha="center", va="bottom")
    ax.hlines(y_axis + 0.75, 1, 1 + cd, color="k", lw=1.2)
    for x in (1, 1 + cd):
        ax.vlines(x, y_axis + 0.68, y_axis + 0.82, color="k", lw=1.2)
    ax.text(
        1 + cd / 2,
        y_axis + 0.85,
        f"CD = {cd:.2f}".replace(".", ","),
        ha="center",
        va="bottom",
    )
    for i, m in enumerate(order):
        left = i < half
        row = i if left else k - 1 - i
        yy = y_first - row * step
        xe = 0.2 if left else k + 0.8
        ax.plot([ranks[m], ranks[m], xe], [y_axis, yy, yy], color="k", lw=0.6)
        label = f"{LABELS[m]} ({ranks[m]:.1f})".replace(".", ",")
        ax.text(
            xe - 0.1 if left else xe + 0.1,
            yy,
            label,
            ha="right" if left else "left",
            va="center",
        )
    for y, (i, j) in zip(y_bars, groups, strict=True):
        ax.hlines(
            y,
            ranks[order[i]] - 0.08,
            ranks[order[j]] + 0.08,
            color="k",
            lw=2.2,
        )
    ax.set_xlim(-3.2, k + 4.2)
    ax.set_ylim(y_first - (half - 1) * step - 0.3, y_axis + 1.2)
    fig.savefig(path or FIGS / name, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figuras dos resíduos
# --------------------------------------------------------------------------
def acf_figure(
    series: dict,
    scenario: str,
    kind: str,
    models: tuple[str, ...] = FOCUS,
    path: Path | None = None,
) -> None:
    lags = np.arange(1, MAX_LAG + 1)
    fig, axes = plt.subplots(
        len(models),
        3,
        figsize=(6.3, 1.6 * len(models) + 0.6),
        sharex=True,
        sharey=True,
    )
    for i, model in enumerate(models):
        e, _ = series[model, scenario, kind]
        for j in range(3):
            ax = axes[i, j]
            r = xcorr(e[:, j], e[:, j], lags)
            band = 1.96 / np.sqrt(np.sum(~np.isnan(e[:, j])))
            ax.vlines(lags, 0, r, color="#1f4e79", lw=1.2)
            ax.axhspan(-band, band, color="0.85")
            ax.axhline(0, color="k", lw=0.5)
            if i == 0:
                ax.set_title(OUTPUTS[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(LABELS[model], fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("atraso (h)")
    fig.tight_layout()
    fig.savefig(path or FIGS / f"acf_{kind}h_{scenario}.png", dpi=200)
    plt.close(fig)


def ccf_figure(
    series: dict,
    scenario: str,
    nonlinear: bool,
    models: tuple[str, ...] = FOCUS,
    path: Path | None = None,
) -> None:
    """r_ue(τ) de cada entrada (linhas) com cada saída (colunas), 1 passo."""
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    colors = dict(zip(FOCUS, ("#c0392b", "#1f4e79", "#2e86c1", "#7f7f7f")))
    fig, axes = plt.subplots(
        len(INPUTS), 3, figsize=(6.3, 7), sharex=True, sharey=True
    )
    for model in models:
        e, u = series[model, scenario, "1"]
        for q in range(len(INPUTS)):
            x = u[:, q] ** 2 if nonlinear else u[:, q]
            for j in range(3):
                r = xcorr(x, e[:, j], lags)
                axes[q, j].plot(
                    lags, r, color=colors[model], lw=0.9, label=LABELS[model]
                )
    n = np.sum(~np.isnan(series[models[0], scenario, "1"][0][:, 0]))
    band = 1.96 / np.sqrt(n)
    for q in range(len(INPUTS)):
        for j in range(3):
            ax = axes[q, j]
            ax.axhspan(-band, band, color="0.85")
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.4, ls=":")
            if q == 0:
                ax.set_title(OUTPUTS[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(INPUTS[q], fontsize=9)
            if q == len(INPUTS) - 1:
                ax.set_xlabel("atraso τ (h)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    tag = "u2" if nonlinear else "u"
    fig.savefig(path or FIGS / f"ccf_{tag}_{scenario}.png", dpi=200)
    plt.close(fig)


def qq_figure(
    series: dict,
    scenario: str,
    models: tuple[str, ...] = FOCUS,
    path: Path | None = None,
) -> None:
    fig, axes = plt.subplots(
        len(models), 3, figsize=(6.3, 1.7 * len(models) + 0.6)
    )
    for i, model in enumerate(models):
        e, _ = series[model, scenario, "1"]
        for j in range(3):
            x = e[:, j][~np.isnan(e[:, j])]
            stats.probplot(x, dist="norm", plot=axes[i, j])
            ax = axes[i, j]
            ax.get_lines()[0].set(markersize=1.5, color="#1f4e79")
            ax.get_lines()[1].set(color="#c0392b", lw=0.8)
            ax.set_title(f"{LABELS[model]}, {OUTPUTS[j]}", fontsize=8)
            ax.set_xlabel("")
            ax.set_ylabel("")
    fig.supxlabel("quantis teóricos da normal", fontsize=9)
    fig.supylabel("quantis do resíduo", fontsize=9)
    fig.tight_layout()
    fig.savefig(path or FIGS / f"qq_1h_{scenario}.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> None:  # noqa: PLR0914, PLR0915
    FIGS.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    report: dict = {}

    hp = chosen_hyperparameters()
    report["hiperparametros"] = hp
    lines.append("# Hiperparâmetros escolhidos (10 estudos: 5 folds x 2)")
    for model, params in hp.items():
        lines.append(f"\n{LABELS[model]}")
        lines += [f"  {k:28s} {describe(v)}" for k, v in params.items()]

    series = {
        (m, s, kind): residual_series(m, s, kind)
        for m in MODELS
        for s in SCENARIOS
        for kind in ("1", "12")
    }
    lags = np.arange(0, MAX_LAG + 1)
    diag: dict = {}
    for s in SCENARIOS:
        lines.append(
            f"\n# {s}: resíduos (semente 42). LB = Ljung-Box Q(24), p; "
            "fora = % de atrasos 1-24 fora de ±1,96/√N; "
            "CCF = % de (entrada, τ=0..24) fora da faixa"
        )
        lines.append(
            f"{'modelo':18s} {'saída':8s} {'N':>5s} {'média':>9s} "
            f"{'p(t)':>7s} {'p(SW)':>7s} {'Q 1h':>8s} {'p':>7s} "
            f"{'fora':>5s} {'Q 12h':>8s} {'p':>7s} {'fora':>5s} "
            f"{'CCF u':>6s} {'CCF u²':>6s}"
        )
        billings: list[str] = []
        for m in MODELS:
            e1, u1 = series[m, s, "1"]
            e12, _ = series[m, s, "12"]
            for j in range(3):
                x = e1[:, j][~np.isnan(e1[:, j])]
                n = len(x)
                band1 = 1.96 / np.sqrt(n)
                t_p = stats.ttest_1samp(x, 0).pvalue
                sw_p = stats.shapiro(x).pvalue
                q1, p1, r1 = ljung_box(e1[:, j])
                q12, p12, r12 = ljung_box(e12[:, j])
                band12 = 1.96 / np.sqrt(np.sum(~np.isnan(e12[:, j])))
                ccf = np.array(
                    [xcorr(u1[:, q], e1[:, j], lags) for q in range(4)]
                )
                ccf2 = np.array(
                    [xcorr(u1[:, q] ** 2, e1[:, j], lags) for q in range(4)]
                )
                row = {
                    "n": int(n),
                    "media": float(x.mean()),
                    "desvio": float(x.std()),
                    "t_p": float(t_p),
                    "shapiro_p": float(sw_p),
                    "assimetria": float(stats.skew(x)),
                    "curtose_excesso": float(stats.kurtosis(x)),
                    "lb_q_1h": q1,
                    "lb_p_1h": p1,
                    "acf_fora_1h": float(np.mean(np.abs(r1) > band1)),
                    "acf_lag1_1h": float(r1[0]),
                    "lb_q_12h": q12,
                    "lb_p_12h": p12,
                    "acf_fora_12h": float(np.mean(np.abs(r12) > band12)),
                    "ccf_u_fora": float(np.mean(np.abs(ccf) > band1)),
                    "ccf_u_max": float(np.abs(ccf).max()),
                    "ccf_u2_fora": float(np.mean(np.abs(ccf2) > band1)),
                    "ccf_u2_max": float(np.abs(ccf2).max()),
                }
                # Os outros dois testes de Billings e Voon (1986):
                # φ_ε(εu)(τ) = E[ε(t) ε(t-1-τ) u(t-1-τ)], τ ≥ 0, e
                # φ_u²'ε²(τ), com ε² também centrado.
                ej = e1[:, j]
                eeu = np.array(
                    [xcorr(ej * u1[:, q], ej, lags + 1) for q in range(4)]
                )
                u2e2 = np.array(
                    [xcorr(u1[:, q] ** 2, ej**2, lags) for q in range(4)]
                )
                # Billings e Zhu (1995): resíduo cruzado entre saídas.
                cross = np.array(
                    [xcorr(e1[:, i], ej, lags) for i in range(3) if i != j]
                )
                row |= {
                    "phi_e_eu_fora": float(np.mean(np.abs(eeu) > band1)),
                    "phi_u2_e2_fora": float(np.mean(np.abs(u2e2) > band1)),
                    "phi_ei_ej_fora": float(np.mean(np.abs(cross) > band1)),
                    "phi_ei_ej_tau0": float(np.abs(cross[:, 0]).max()),
                }
                billings.append(
                    f"{LABELS[m][:18]:18s} {OUTPUTS[j]:8s} "
                    f"{100 * row['acf_fora_1h']:6.0f}% "
                    f"{100 * row['ccf_u_fora']:6.0f}% "
                    f"{100 * row['phi_e_eu_fora']:6.0f}% "
                    f"{100 * row['ccf_u2_fora']:6.0f}% "
                    f"{100 * row['phi_u2_e2_fora']:6.0f}% "
                    f"{100 * row['phi_ei_ej_fora']:6.0f}% "
                    f"{row['phi_ei_ej_tau0']:6.2f}"
                )
                diag[f"{s}/{m}/{OUTPUTS[j]}"] = row
                lines.append(
                    f"{LABELS[m][:18]:18s} {OUTPUTS[j]:8s} {n:5d} "
                    f"{row['media']:+9.3f} {t_p:7.3f} {sw_p:7.1e} "
                    f"{q1:8.1f} {p1:7.1e} {100 * row['acf_fora_1h']:4.0f}% "
                    f"{q12:8.1f} {p12:7.1e} "
                    f"{100 * row['acf_fora_12h']:4.0f}% "
                    f"{100 * row['ccf_u_fora']:5.0f}% "
                    f"{100 * row['ccf_u2_fora']:5.0f}%"
                )
        lines.append(
            f"\n# {s}: testes de Billings e Voon (1986) e Billings e Zhu "
            "(1995), 1 passo: % de atrasos (4 entradas x τ) fora de "
            "±1,96/√N; εε: atrasos 1-24; |εiεj(0)|: maior correlação "
            "instantânea com o resíduo das outras saídas"
        )
        lines.append(
            f"{'modelo':18s} {'saída':8s} {'εε':>7s} {'uε':>7s} "
            f"{'ε(εu)':>7s} {'u²ε':>7s} {'u²ε²':>7s} {'εiεj':>7s} "
            f"{'|εiεj(0)|':>9s}"
        )
        lines += billings
        acf_figure(series, s, "1")
        acf_figure(series, s, "12")
        ccf_figure(series, s, nonlinear=False)
        ccf_figure(series, s, nonlinear=True)
        qq_figure(series, s)
    report["residuos"] = diag

    report["friedman"] = {}
    for tag, scen in (
        ("ambos", SCENARIOS),
        ("full", ("full",)),
        ("pumps", ("pumps",)),
    ):
        res = friedman_nemenyi(scen)
        report["friedman"][tag] = res
        cd_diagram(res, f"cd_nemenyi_{tag}.png")
        lines.append(
            f"\n# Friedman-Nemenyi ({tag}, {res['blocos']} blocos): "
            f"chi2 = {res['friedman_chi2']}, p = {res['friedman_p']:.2e}; "
            f"Iman-Davenport F = {res['iman_davenport_F']}, "
            f"p = {res['iman_davenport_p']:.2e}; CD = {res['cd']}"
        )
        ranks = res["posicao_media"]
        for m in sorted(ranks, key=ranks.get):
            p_ref = res["nemenyi_p"]["gotas_sa"][m]
            lines.append(
                f"  {LABELS[m]:24s} posição {ranks[m]:5.2f}   "
                f"p Nemenyi vs GOTA = {p_ref:.3f}"
            )

    # Figuras do artigo: GOTA e árvores, cenário `full`, no estilo e no
    # tamanho da página (`figure_style.py`).
    apply_style()
    art = ("gotas_sa", "xgboost", "catboost")
    acf_figure(
        series, "full", "1", art, ARTICLE_IMAGES / "residuos_acf_full.pdf"
    )
    ccf_figure(
        series, "full", False, art, ARTICLE_IMAGES / "residuos_ccf_full.pdf"
    )
    qq_figure(series, "full", art, ARTICLE_IMAGES / "residuos_qq_full.pdf")
    cd_diagram(
        report["friedman"]["ambos"], "", ARTICLE_IMAGES / "friedman_cd.pdf"
    )
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    TABLE.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
