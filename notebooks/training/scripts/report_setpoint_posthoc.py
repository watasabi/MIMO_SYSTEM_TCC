"""Testes pós-hoc contra o GOTAA (`gotaa_E`) na rodada de setpoint (12 h).

Lê as previsões de `outputs/cv/preds_setpoint`, com as origens e a
combinação do nível de `run_setpoint.test_r2`, concatena as origens de
teste válidas dos 5 folds e compara cada modelo ao GOTA pelo
*bootstrap* pareado em blocos e pelo teste de Diebold-Mariano
(`mimo_sys.training.evaluation`). Os dois lados são pareados por
semente, até o menor número de sementes gravadas. Grava
`outputs/cv/report_setpoint_posthoc.{json,txt}`.

Uso (da raiz do repo):
    S=notebooks/training/scripts/report_setpoint_posthoc.py
    uv run --extra ml --extra tune --extra boost python $S
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import run_cv_benchmark as bench
from run_improvements import (
    _blend_weights,  # noqa: PLC2701
    _levels,  # noqa: PLC2701
    _split,  # noqa: PLC2701
)

from mimo_sys.training.benchmarks import valid_origins
from mimo_sys.training.evaluation import (
    diebold_mariano,
    paired_block_bootstrap,
)

ROOT = Path(__file__).resolve().parents[3]
PREDS = ROOT / "outputs" / "cv" / "preds_setpoint"
OUT = ROOT / "outputs" / "cv" / "report_setpoint_posthoc"
H = 12
N_FOLDS = 5
CENARIOS = ("sp_full_h12", "sp_pumps_h12", "sem_futuro_h12")
REFERENCE = "gotaa_E"
MODELOS = {
    "gotas_aex": "GOTA",
    "xgboost": "XGBoost",
    "gota_rx": "GOTA-RX",
    "gotas_a": "GOTAS-A",
    "catboost": "CatBoost",
    "mpnn": "MPNN",
    "gru": "GRU",
    "mlp": "MLP",
    "lstm": "LSTM",
}


def fold_runs(model: str, scenario: str, fold: int) -> list[tuple]:
    """(true, pred) de teste válidos de cada semente gravada do fold."""
    f = bench.FOLDS[fold - 1]
    out = []
    for path in sorted(PREDS.glob(f"{model}_{scenario}_f{fold}_s*.npz")):
        arrays = dict(np.load(path))
        val, test = _split(arrays, "val"), _split(arrays, "test")
        keep_val = valid_origins(bench.BAD, f.train_end, len(val["true"]), H)
        weights = _blend_weights({k: v[keep_val] for k, v in val.items()})
        keep = valid_origins(bench.BAD, f.val_end, len(test["true"]), H)
        out.append((test["true"][keep], _levels(test, weights)[keep]))
    return out


def paired(model: str, scenario: str) -> tuple[np.ndarray, ...]:
    trues, base, other = [], [], []
    for k in range(1, N_FOLDS + 1):
        ref = fold_runs(REFERENCE, scenario, k)
        runs = fold_runs(model, scenario, k)
        n = min(len(ref), len(runs))
        trues.append(ref[0][0])
        base.append(np.stack([ref[s][1] for s in range(n)]))
        other.append(np.stack([runs[s][1] for s in range(n)]))
    return (
        np.concatenate(trues, axis=0),
        np.concatenate(base, axis=1),
        np.concatenate(other, axis=1),
    )


def main() -> None:
    report: dict = {}
    lines = []
    for scenario in CENARIOS:
        report[scenario] = {}
        lines.append(f"# {scenario}  (dR2 = modelo - GOTAA)")
        for model, label in MODELOS.items():
            true, gota, other = paired(model, scenario)
            boot = paired_block_bootstrap(true, gota, other)
            stat, p = diebold_mariano(true, gota, other)
            res = {
                "delta_r2": round(float(boot["delta_mean"]), 4),
                "ic95": [
                    round(float(boot["ci_low_mean"]), 4),
                    round(float(boot["ci_high_mean"]), 4),
                ],
                "dm": round(float(stat), 3),
                "p": float(p),
                "origens": int(len(true)),
                "sementes": int(gota.shape[0]),
            }
            report[scenario][label] = res
            lines.append(
                f"  {label:<10} dR2 {res['delta_r2']:+.3f} "
                f"IC [{res['ic95'][0]:+.3f}; {res['ic95'][1]:+.3f}] "
                f"DM {res['dm']:+.2f} p {res['p']:.4f} "
                f"({res['origens']} origens, {res['sementes']} sem.)"
            )
        lines.append("")
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1))
    OUT.with_suffix(".txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
