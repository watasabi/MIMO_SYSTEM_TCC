"""Métricas completas da rodada de setpoint, das previsões gravadas.

A tabela oficial (`docs/resultados/setpoint_ranking_final.md`) só traz o
R². Este script lê as previsões de `outputs/cv/preds_setpoint` e calcula,
por modelo, cenário, fold e semente gravada, as métricas do artigo (R²,
R² espectral, RMSE, MAE, MAPE, sMAPE, MASE e KGE) com as mesmas origens
e a mesma combinação do nível de `run_setpoint.test_r2`:

- origens horárias cujo horizonte não toca falha de sensor;
- o nível combinado com a cascata do balanço de massa, com os pesos
  ajustados na validação do fold.

O R² espectral precisa da ordem no tempo e usa uma origem a cada H
horas, sem sobreposição. O resultado é a média das sementes gravadas em
cada fold e, depois, a média e o desvio entre os 5 folds. Grava
`outputs/cv/report_setpoint_metrics.{json,txt}`.

Uso (da raiz do repo):
    S=notebooks/training/scripts/report_setpoint_metrics.py
    uv run --extra ml --extra tune --extra boost python $S
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import run_cv_benchmark as bench
from report_cv_extended import extended_metrics
from run_improvements import (
    _blend_weights,  # noqa: PLC2701
    _levels,  # noqa: PLC2701
    _split,  # noqa: PLC2701
)
from run_setpoint import SCENARIOS

from mimo_sys.training.benchmarks import seasonal_scale, valid_origins
from mimo_sys.training.data import TARGET_IDX

ROOT = Path(__file__).resolve().parents[3]
PREDS = ROOT / "outputs" / "cv" / "preds_setpoint"
OUT = ROOT / "outputs" / "cv" / "report_setpoint_metrics"
N_FOLDS = 5
CENARIOS = (
    "sp_full_h6",
    "sp_pumps_h6",
    "sem_futuro_h6",
    "sp_full_h12",
    "sp_pumps_h12",
    "sem_futuro_h12",
)
MODELOS = {
    "gotaa_E": "GOTAA",
    "gotas_aex": "GOTA",
    "gotas_aex_att": "GOTA com atenção",
    "xgboost": "XGBoost",
    "gota_rx": "GOTA-RX",
    "gotas_a": "GOTAS-A",
    "gotas_ae": "GOTAS-AE",
    "catboost": "CatBoost",
    "gotas_ss": "GOTAS-SS",
    "gotas_w": "GOTAS-W",
    "gotas_lpv": "GOTAS-LPV",
    "gotas": "GOTAS-ARX",
    "mpnn": "MPNN",
    "gru": "GRU",
    "sgn": "SGN",
    "mlp": "MLP",
    "seq2seq_latent_gnn": "Seq2seq-GNN",
    "lstm": "LSTM",
    "stemgnn": "StemGNN",
    "fourier_gnn": "FourierGNN",
}


def test_metrics(arrays: dict, scenario: str, fold: int) -> dict:
    """Métricas de teste por saída de uma semente gravada."""
    h, f = SCENARIOS[scenario]["output_window"], bench.FOLDS[fold - 1]
    val = _split(arrays, "val")
    test = _split(arrays, "test")
    weights = _blend_weights(
        {
            k: v[valid_origins(bench.BAD, f.train_end, len(v), h)]
            for k, v in val.items()
        }
    )
    pred = _levels(test, weights)
    keep = valid_origins(bench.BAD, f.val_end, len(test["true"]), h)
    scale = seasonal_scale(bench.RAW[: f.train_end][:, TARGET_IDX])
    out = extended_metrics(test["true"][keep], pred[keep], scale)
    # Espectro: uma origem a cada h horas, para formar uma série.
    idx = np.arange(0, len(test["true"]), h)
    idx = idx[keep[idx]]
    out["r2_espectral"] = extended_metrics(
        test["true"][idx], pred[idx], scale
    )["r2_espectral"]
    return out


def model_scenario(model: str, scenario: str) -> dict | None:
    """Média das sementes em cada fold; média e desvio entre folds."""
    per_fold, seeds = [], set()
    for k in range(1, N_FOLDS + 1):
        files = sorted(PREDS.glob(f"{model}_{scenario}_f{k}_s*.npz"))
        if not files:
            return None
        seeds.add(len(files))
        runs = [test_metrics(dict(np.load(p)), scenario, k) for p in files]
        per_fold.append(
            {m: np.mean([r[m] for r in runs], axis=0) for m in runs[0]}
        )
    out: dict = {"sementes": sorted(seeds)}
    for m in per_fold[0]:
        values = np.stack([pf[m] for pf in per_fold])  # (folds, saídas)
        out[m] = {
            "media": float(np.nanmean(values)),
            "desvio": float(np.nanmean(values, axis=1).std()),
            "por_saida": np.nanmean(values, axis=0).tolist(),
            "desvio_por_saida": values.std(axis=0).tolist(),
        }
    return out


def main() -> None:
    report: dict = {}
    lines = []
    for scenario in CENARIOS:
        report[scenario] = {}
        lines.append(f"# {scenario}")
        lines.append(
            f"{'modelo':<18}{'sem':>4}{'R2':>7}{'R2esp':>7}{'RMSE':>7}"
            f"{'MAE':>7}{'MAPE':>7}{'sMAPE':>7}{'MASE':>7}{'KGE':>7}"
            "   R2 por saída"
        )
        for model, label in MODELOS.items():
            res = model_scenario(model, scenario)
            if res is None:
                continue
            report[scenario][label] = res
            r2s = " / ".join(f"{v:.3f}" for v in res["r2"]["por_saida"])
            lines.append(
                f"{label:<18}{max(res['sementes']):>4}"
                + "".join(
                    f"{res[m]['media']:>7.3f}"
                    for m in (
                        "r2",
                        "r2_espectral",
                        "rmse",
                        "mae",
                        "mape",
                        "smape",
                        "mase",
                        "kge",
                    )
                )
                + f"   {r2s}"
            )
        lines.append("")
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1))
    OUT.with_suffix(".txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
