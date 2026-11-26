"""Retreina os modelos da tabela final do setpoint e grava as previsões.

O `run_setpoint.py` só grava métricas. Para os testes dos resíduos
(ACF, Ljung-Box, Billings, t, Shapiro-Wilk), este script retreina cada
modelo × cenário × fold com a semente 42 e os hiperparâmetros do rastreio
(`docs/resultados/setpoint_ranking_final_rastreio.csv`), e grava as
previsões de validação e teste em
`outputs/cv/preds_setpoint/{modelo}_{cenario}_f{fold}_s42.npz`, no mesmo
formato de `outputs/cv/preds`.

Também confere o R² de teste do retreino contra o R² da semente 42 no
jsonl de origem (`preds_setpoint/conferencia.jsonl`). Jobs já gravados
são pulados, então dá para interromper e retomar.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_setpoint_preds.py \
        [--modelos a,b] [--cenarios x,y] [--shard i/n]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import optuna
import run_setpoint as rs

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "docs/resultados/setpoint_ranking_final_rastreio.csv"
PREDS = rs.OUT / "preds_setpoint"
CHECK = PREDS / "conferencia.jsonl"
SEED = 42
# os que entram no diagnóstico dos resíduos: os 5 primeiros e o CatBoost
DEFAULT = "gotas_aex,gotas_aex_att,xgboost,gota_rx,gotas_a,catboost"


def reference_r2(path: str, model: str, scenario: str, fold: int) -> list:
    """R² de teste da semente 42 no jsonl de origem."""
    for row in map(json.loads, Path(path).open(encoding="utf-8")):
        if (row["modelo"], row["cenario"], row["fold"], row["semente"]) == (
            model,
            scenario,
            fold,
            SEED,
        ):
            return row["r2"]
    return []


def main() -> None:  # noqa: PLR0914
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", default=DEFAULT)
    parser.add_argument("--cenarios", default=",".join(rs.NEW))
    parser.add_argument("--shard", default="1/1")
    args = parser.parse_args()
    models = args.modelos.split(",")
    scenarios = args.cenarios.split(",")
    PREDS.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    rows = [
        r
        for r in csv.DictReader(TRACE.open(encoding="utf-8"))
        if r["chave"] in models and r["cenario"] in scenarios
    ]
    shard, n_shards = map(int, args.shard.split("/"))
    rows = rows[shard - 1 :: n_shards]
    for i, r in enumerate(rows, 1):
        model, scenario, fold = r["chave"], r["cenario"], int(r["fold"])
        out = PREDS / f"{model}_{scenario}_f{fold}_s{SEED}.npz"
        if out.exists():
            continue
        t0 = time.time()
        trial = optuna.trial.FixedTrial(json.loads(r["melhores_params"]))
        arrays = rs.fit(model, scenario, fold, trial, SEED, ("val", "test"))
        np.savez(out, **arrays)
        r2 = rs.test_r2(arrays, scenario, fold)
        ref = reference_r2(r["resultados"], model, scenario, fold)
        row = {
            "modelo": model,
            "cenario": scenario,
            "fold": fold,
            "r2": r2,
            "r2_tabela": ref,
            "dif_max": max(abs(a - b) for a, b in zip(r2, ref, strict=True))
            if ref
            else None,
            "segundos": round(time.time() - t0, 1),
        }
        print(f"[{i}/{len(rows)}]", row, flush=True)
        with CHECK.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
