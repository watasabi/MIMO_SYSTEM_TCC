"""Testes estatísticos da tabela final do setpoint (`docs/resultados`).

Versão do `report_residuals_stats.py` para os cenários de setpoint
(`sp_full`, `sp_pumps`, `sem_futuro`, em 6 h e 12 h). Não treina: lê o
rastreio da tabela (`setpoint_ranking_final_rastreio.csv`) e as previsões
do retreino (`outputs/cv/preds_setpoint`, semente 42).

1. Hiperparâmetros escolhidos: os 30 estudos (6 cenários x 5 folds) de
   cada modelo, da coluna `melhores_params` do rastreio.
2. Friedman + Nemenyi do R² de teste (média das 3 saídas e das sementes)
   dos 20 modelos, com 30 blocos cenário x fold; também só 6 h e só 12 h.
3. Resíduos do GOTA, do XGBoost e do CatBoost: ACF e Ljung-Box Q(24),
   testes de Billings, teste t e Shapiro-Wilk, em 1 passo e no horizonte
   (janelas de H horas emendadas), nos 6 cenários.

Saídas: `outputs/cv/report_setpoint_stats.{json,txt}`, figuras em
`outputs/cv/figuras/residuos_setpoint/` e as do artigo (cenário
`sem_futuro_h12`) em `outputs/cv/figuras/artigo_setpoint/`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_setpoint_stats.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import report_residuals_stats as rrs  # noqa: E402
from figure_style import apply_style  # noqa: E402
from report_cv_extended import BAD, FOLDS, N_FOLDS, OUT, RAW  # noqa: E402
from run_cv_benchmark import _blend_weights, _split  # noqa: E402, PLC2701
from scipy import stats  # noqa: E402

from mimo_sys.training.benchmarks import valid_origins  # noqa: E402
from mimo_sys.training.data import INPUT_IDX  # noqa: E402
from mimo_sys.training.mass_balance_cascade import apply_level_blend  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "docs/resultados/setpoint_ranking_final_rastreio.csv"
PREDS = OUT / "preds_setpoint"
SCENARIOS = (
    "sp_full_h6",
    "sp_pumps_h6",
    "sem_futuro_h6",
    "sp_full_h12",
    "sp_pumps_h12",
    "sem_futuro_h12",
)
FOCUS = ("gotas_aex", "xgboost", "catboost")
ARTICLE_SCENARIO = "sem_futuro_h12"
FIGS = OUT / "figuras" / "residuos_setpoint"
# figuras no estilo do artigo; quem edita o artigo as copia para `imagens/`
ARTICLE_IMAGES = OUT / "figuras" / "artigo_setpoint"
REPORT = OUT / "report_setpoint_stats.json"
TABLE = OUT / "report_setpoint_stats.txt"

ROWS = list(csv.DictReader(TRACE.open(encoding="utf-8")))
LABELS = {r["chave"]: r["modelo"] for r in ROWS}
ORDER = list(dict.fromkeys(r["chave"] for r in ROWS))  # ordem da tabela
# as figuras de `rrs` leem os nomes e as cores destes dicionários
rrs.LABELS = LABELS
rrs.FOCUS = (*FOCUS, "")


def horizon(scenario: str) -> int:
    return int(scenario.rsplit("_h", 1)[1])


def residual_series(  # noqa: PLR0914
    model: str, scenario: str, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Resíduo `(n, 3)` e entradas `(n, 4)` dos 5 folds, NaN nas falhas.

    `kind`: '1' (um passo) ou 'H' (janelas de H horas emendadas). O nível
    usa a combinação com a cascata, com os pesos da validação.
    """
    h = horizon(scenario)
    gap = np.full((rrs.MAX_LAG + 1, 3), np.nan)
    gap_u = np.full((rrs.MAX_LAG + 1, len(INPUT_IDX)), np.nan)
    res, inp = [], []
    for k in range(1, N_FOLDS + 1):
        f = FOLDS[k - 1]
        arrays = dict(np.load(PREDS / f"{model}_{scenario}_f{k}_s42.npz"))
        val = _split(arrays, "val")
        keep = valid_origins(BAD, f.train_end, len(val["true"]), h)
        weights = _blend_weights({key: v[keep] for key, v in val.items()})
        pred = arrays["test_pred"].copy()
        pred[..., 1] = apply_level_blend(
            weights, arrays["test_pred"][..., 1], arrays["test_nivel_cascata"]
        )
        true, start, n = arrays["test_true"], f.val_end, len(pred)
        if kind == "1":
            e = true[:, 0] - pred[:, 0]
            e[~valid_origins(BAD, start, n, 1)] = np.nan
            rows = start + np.arange(n)
        else:
            idx = np.arange(0, n - h + 1, h)
            ok = valid_origins(BAD, start, n, h)[idx]
            e = (true[idx] - pred[idx]).copy()
            e[~ok] = np.nan
            e = e.reshape(-1, 3)
            rows = start + np.arange(len(e))
        res += [e, gap]
        inp += [RAW[rows][:, INPUT_IDX], gap_u]
    return np.concatenate(res), np.concatenate(inp)


def hyperparameters() -> dict[str, dict[str, list]]:
    out: dict[str, dict[str, list]] = {}
    for r in ROWS:
        params = out.setdefault(r["chave"], {})
        for key, value in json.loads(r["melhores_params"]).items():
            params.setdefault(key, []).append(value)
    return out


def friedman_nemenyi(scenarios: tuple[str, ...]) -> dict:
    """Friedman, Iman-Davenport e Nemenyi sobre os blocos cenário x fold."""
    r2 = {
        (r["chave"], r["cenario"], int(r["fold"])): float(r["r2_teste_medio"])
        for r in ROWS
    }
    data = np.array(
        [
            [r2[m, s, k] for m in ORDER]
            for s in scenarios
            for k in range(1, N_FOLDS + 1)
        ]
    )
    n_blocks, k_models = data.shape
    ranks = np.array([stats.rankdata(-row) for row in data])
    mean_rank = ranks.mean(axis=0)
    chi2, p = stats.friedmanchisquare(*data.T)
    f_id = (n_blocks - 1) * chi2 / (n_blocks * (k_models - 1) - chi2)
    p_id = stats.f.sf(f_id, k_models - 1, (k_models - 1) * (n_blocks - 1))
    se = np.sqrt(k_models * (k_models + 1) / (6 * n_blocks))
    q_alpha = stats.studentized_range.ppf(1 - rrs.ALPHA, k_models, np.inf)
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
        "modelos": ORDER,
        "posicao_media": dict(zip(ORDER, mean_rank.round(3).tolist())),
        "friedman_chi2": round(float(chi2), 3),
        "friedman_p": float(p),
        "iman_davenport_F": round(float(f_id), 3),
        "iman_davenport_p": float(p_id),
        "cd": round(float(q_alpha / np.sqrt(2) * se), 3),
        "nemenyi_p": {
            ORDER[i]: dict(zip(ORDER, pvals[i].round(4).tolist()))
            for i in range(k_models)
        },
    }


def residual_row(e1: np.ndarray, u1: np.ndarray, eh: np.ndarray) -> dict:
    """Testes de uma saída: t, Shapiro-Wilk, Ljung-Box e Billings."""
    lags = np.arange(0, rrs.MAX_LAG + 1)
    x = e1[~np.isnan(e1)]
    band = 1.96 / np.sqrt(len(x))
    q1, p1, r1 = rrs.ljung_box(e1)
    qh, ph, rh = rrs.ljung_box(eh)
    band_h = 1.96 / np.sqrt(np.sum(~np.isnan(eh)))
    ccf = np.array([rrs.xcorr(u1[:, q], e1, lags) for q in range(4)])
    ccf2 = np.array([rrs.xcorr(u1[:, q] ** 2, e1, lags) for q in range(4)])
    return {
        "n": len(x),
        "media": float(x.mean()),
        "desvio": float(x.std()),
        "t_p": float(stats.ttest_1samp(x, 0).pvalue),
        "shapiro_p": float(stats.shapiro(x).pvalue),
        "lb_q_1h": q1,
        "lb_p_1h": p1,
        "acf_lag1_1h": float(r1[0]),
        "acf_fora_1h": float(np.mean(np.abs(r1) > band)),
        "lb_q_H": qh,
        "lb_p_H": ph,
        "acf_fora_H": float(np.mean(np.abs(rh) > band_h)),
        "ccf_u_fora": float(np.mean(np.abs(ccf) > band)),
        "ccf_u2_fora": float(np.mean(np.abs(ccf2) > band)),
    }


def main() -> None:  # noqa: PLR0914
    FIGS.mkdir(parents=True, exist_ok=True)
    ARTICLE_IMAGES.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    lines: list[str] = []

    hp = hyperparameters()
    report["hiperparametros"] = hp
    lines.append("# Hiperparâmetros escolhidos (30 estudos: 6 cenários x 5)")
    for model in ORDER:
        lines.append(f"\n{LABELS[model]}")
        lines += [f"  {k:28s} {rrs.describe(v)}" for k, v in hp[model].items()]

    report["friedman"] = {}
    for tag, scen in (
        ("todos", SCENARIOS),
        ("h6", SCENARIOS[:3]),
        ("h12", SCENARIOS[3:]),
    ):
        res = friedman_nemenyi(scen)
        report["friedman"][tag] = res
        rrs.cd_diagram(res, "", FIGS / f"cd_nemenyi_{tag}.png")
        lines.append(
            f"\n# Friedman-Nemenyi ({tag}, {res['blocos']} blocos): "
            f"chi2 = {res['friedman_chi2']}, p = {res['friedman_p']:.2e}; "
            f"Iman-Davenport F = {res['iman_davenport_F']}, "
            f"p = {res['iman_davenport_p']:.2e}; CD = {res['cd']}"
        )
        ranks = res["posicao_media"]
        for m in sorted(ranks, key=ranks.get):
            lines.append(
                f"  {LABELS[m]:20s} posição {ranks[m]:5.2f}   p Nemenyi vs "
                f"GOTA = {res['nemenyi_p']['gotas_aex'][m]:.3f}   vs "
                f"XGBoost = {res['nemenyi_p']['xgboost'][m]:.3f}"
            )

    series = {
        (m, s, kind): residual_series(m, s, kind)
        for m in FOCUS
        for s in SCENARIOS
        for kind in ("1", "H")
    }
    diag: dict = {}
    for s in SCENARIOS:
        lines.append(
            f"\n# {s}: resíduos (semente 42). LB = Ljung-Box Q(24) e p; "
            "fora = % dos atrasos 1-24 fora de ±1,96/√N; CCF = % de "
            "(entrada, τ = 0..24) fora da faixa"
        )
        lines.append(
            f"{'modelo':10s} {'saída':8s} {'N':>5s} {'média':>8s} "
            f"{'p(t)':>6s} {'p(SW)':>7s} {'ACF1':>5s} {'Q 1h':>7s} "
            f"{'fora':>5s} {'Q H':>6s} {'p':>7s} {'fora':>5s} "
            f"{'CCF u':>6s} {'u²':>5s}"
        )
        for m in FOCUS:
            e1, u1 = series[m, s, "1"]
            eh, _ = series[m, s, "H"]
            for j, out in enumerate(rrs.OUTPUTS):
                row = residual_row(e1[:, j], u1, eh[:, j])
                diag[f"{s}/{m}/{out}"] = row
                lines.append(
                    f"{LABELS[m][:10]:10s} {out:8s} {row['n']:5d} "
                    f"{row['media']:+8.3f} {row['t_p']:6.3f} "
                    f"{row['shapiro_p']:7.1e} {row['acf_lag1_1h']:5.2f} "
                    f"{row['lb_q_1h']:7.0f} "
                    f"{100 * row['acf_fora_1h']:4.0f}% "
                    f"{row['lb_q_H']:6.1f} {row['lb_p_H']:7.1e} "
                    f"{100 * row['acf_fora_H']:4.0f}% "
                    f"{100 * row['ccf_u_fora']:5.0f}% "
                    f"{100 * row['ccf_u2_fora']:4.0f}%"
                )
        rrs.acf_figure(series, s, "1", FOCUS, FIGS / f"acf_1h_{s}.png")
        rrs.acf_figure(series, s, "H", FOCUS, FIGS / f"acf_H_{s}.png")
        rrs.ccf_figure(series, s, False, FOCUS, FIGS / f"ccf_u_{s}.png")
        rrs.qq_figure(series, s, FOCUS, FIGS / f"qq_1h_{s}.png")
    report["residuos"] = diag

    apply_style()
    s = ARTICLE_SCENARIO
    rrs.acf_figure(
        series, s, "1", FOCUS, ARTICLE_IMAGES / "residuos_acf_setpoint.pdf"
    )
    rrs.ccf_figure(
        series, s, False, FOCUS, ARTICLE_IMAGES / "residuos_ccf_setpoint.pdf"
    )
    rrs.qq_figure(
        series, s, FOCUS, ARTICLE_IMAGES / "residuos_qq_setpoint.pdf"
    )
    rrs.cd_diagram(
        report["friedman"]["todos"],
        "",
        ARTICLE_IMAGES / "friedman_cd_setpoint.pdf",
    )
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    TABLE.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
