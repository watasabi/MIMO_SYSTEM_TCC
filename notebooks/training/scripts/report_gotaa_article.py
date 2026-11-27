"""Estatísticas do artigo com o GOTAA (GOTAA-E) entre os modelos.

Reaproveita `report_setpoint_stats.py` (Friedman, Nemenyi, testes dos
resíduos e figuras) e acrescenta o GOTAA (`gotaa_E`, 3 sementes) aos 20
modelos da tabela oficial:

- Friedman, Iman-Davenport e Nemenyi nos 30 blocos (cenário x fold), com
  os p de Nemenyi contra o GOTAA, e o diagrama de diferença crítica;
- resíduos de um passo (semente 42) do GOTAA, do GOTA e do XGBoost nos
  três cenários de 12 h (Ljung-Box, ACF(1), Billings, t e Shapiro-Wilk);
- figuras de ACF, CCF e Q-Q no cenário sem futuro de 12 h.

As figuras vão para `outputs/cv/figuras/artigo_setpoint/*_gota.pdf`, e o
texto, para `outputs/cv/report_gotaa_article.{json,txt}`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_gotaa_article.py
"""

from __future__ import annotations

import json

import numpy as np
import report_residuals_stats as rrs
import report_setpoint_stats as rss
import run_setpoint as rs

NAME = "gotaa_E"
FOCUS = (NAME, "xgboost", "catboost")
H12 = ("sp_full_h12", "sp_pumps_h12", "sem_futuro_h12")
TCC = {
    NAME, "xgboost", "catboost", "mlp", "lstm", "gru",
    "mpnn", "sgn", "stemgnn", "seq2seq_latent_gnn", "fourier_gnn", "armax",
}  # fmt: skip
OUT = rs.OUT / "report_gotaa_article"
IMAGES = rss.ARTICLE_IMAGES


def add_gotaa() -> None:
    """Põe o GOTAA nos blocos, nos nomes e nas cores das figuras."""
    for s in rss.SCENARIOS:
        for k in range(1, 6):
            r2 = [
                np.mean(
                    rs.test_r2(
                        dict(
                            np.load(rss.PREDS / f"{NAME}_{s}_f{k}_s{seed}.npz")
                        ),
                        s,
                        k,
                    )
                )
                for seed in (42, 43, 44)
            ]
            rss.ROWS.append(
                {
                    "chave": NAME,
                    "cenario": s,
                    "fold": str(k),
                    "r2_teste_medio": str(np.mean(r2)),
                }
            )
    rss.ORDER.insert(0, NAME)
    # Só os modelos do TCC: o GOTA e os de comparação (o GOTA-AE saiu).
    rss.ORDER[:] = [m for m in rss.ORDER if m in TCC]
    rss.ROWS[:] = [r for r in rss.ROWS if r["chave"] in TCC]
    # Nomes do artigo: o modelo proposto é o GOTA; o GOTA antigo
    # (autoencoder por banda), GOTA-AE.
    names = {
        NAME: "GOTA",
        "gotas_aex": "GOTA-AE",
        "gotas_aex_att": "GOTA-AE com atenção",
        "gota_rx": "GOTA-AE-RX",
    }
    for labels in (rss.LABELS, rrs.LABELS):
        labels.update(names)
    rrs.FOCUS = (*FOCUS, "")


def main() -> None:  # noqa: PLR0914 - linear report
    add_gotaa()
    report: dict = {}
    lines: list[str] = []
    res = rss.friedman_nemenyi(rss.SCENARIOS)
    report["friedman"] = res
    rrs.cd_diagram(res, "", IMAGES / "friedman_cd_gota.pdf")
    lines.append(
        f"# Friedman-Nemenyi ({res['blocos']} blocos, {len(res['modelos'])} "
        f"modelos): chi2 = {res['friedman_chi2']}, "
        f"p = {res['friedman_p']:.2e}; "
        f"Iman-Davenport F = {res['iman_davenport_F']}, "
        f"p = {res['iman_davenport_p']:.2e}; CD = {res['cd']}"
    )
    ranks = res["posicao_media"]
    for m in sorted(ranks, key=ranks.get):
        lines.append(
            f"  {rss.LABELS[m]:20s} posição {ranks[m]:5.2f}   p Nemenyi vs "
            f"GOTA = {res['nemenyi_p'][NAME][m]:.3f}"
        )

    series = {
        (m, s, kind): rss.residual_series(m, s, kind)
        for m in FOCUS
        for s in H12
        for kind in ("1", "H")
    }
    diag: dict = {}
    for s in H12:
        lines.append(f"\n# {s}: resíduos de um passo (semente 42)")
        lines.append(
            f"{'modelo':10s} {'saída':8s} {'média':>8s} {'p(t)':>6s} "
            f"{'p(SW)':>7s} {'ACF1':>5s} {'Q 1h':>7s} {'CCF u':>6s}"
        )
        for m in FOCUS:
            e1, u1 = series[m, s, "1"]
            eh, _ = series[m, s, "H"]
            for j, out in enumerate(rrs.OUTPUTS):
                row = rss.residual_row(e1[:, j], u1, eh[:, j])
                diag[f"{s}/{m}/{out}"] = row
                lines.append(
                    f"{rss.LABELS[m][:10]:10s} {out:8s} {row['media']:+8.3f} "
                    f"{row['t_p']:6.3f} {row['shapiro_p']:7.1e} "
                    f"{row['acf_lag1_1h']:5.2f} {row['lb_q_1h']:7.0f} "
                    f"{100 * row['ccf_u_fora']:5.0f}%"
                )
    report["residuos"] = diag
    rss.apply_style()
    s = "sem_futuro_h12"
    rrs.acf_figure(series, s, "1", FOCUS, IMAGES / "residuos_acf_gota.pdf")
    rrs.ccf_figure(series, s, False, FOCUS, IMAGES / "residuos_ccf_gota.pdf")
    rrs.qq_figure(series, s, FOCUS, IMAGES / "residuos_qq_gota.pdf")
    OUT.with_suffix(".json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False)
    )
    OUT.with_suffix(".txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
