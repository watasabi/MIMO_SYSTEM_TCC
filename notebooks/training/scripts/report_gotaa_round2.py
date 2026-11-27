"""Tabela final da rodada 2 do GOTAA: variantes ao lado dos 20 modelos.

Junta ao rastreio da tabela oficial (`setpoint_ranking_final_rastreio.csv`,
R² de teste por modelo, cenário e fold, média das sementes) o GOTAA
original (`gotaas_cheb`) e as variantes da rodada 2 (`gotaa_<V>`), com o
R² de teste de `run_setpoint.test_r2` na média das 3 sementes. Mostra a
média por cenário, a posição média no Friedman sobre os 30 blocos
(cenário x fold) e a diferença crítica de Nemenyi.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_gotaa_round2.py \
        [--variantes E,EC2,B,C2]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import run_setpoint as rs
from scipy.stats import friedmanchisquare, rankdata, studentized_range

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "docs/resultados/setpoint_ranking_final_rastreio.csv"
PREDS = rs.OUT / "preds_setpoint"
SCENARIOS = (
    "sp_full_h6",
    "sp_pumps_h6",
    "sem_futuro_h6",
    "sp_full_h12",
    "sp_pumps_h12",
    "sem_futuro_h12",
)
SEEDS = (42, 43, 44)


def fold_r2(name: str, scenario: str, fold: int) -> float | None:
    files = [PREDS / f"{name}_{scenario}_f{fold}_s{s}.npz" for s in SEEDS]
    if not all(f.exists() for f in files):
        return None
    return float(
        np.mean(
            [
                np.mean(rs.test_r2(dict(np.load(f)), scenario, fold))
                for f in files
            ]
        )
    )


def main() -> None:  # noqa: PLR0914 - linear report
    parser = argparse.ArgumentParser()
    parser.add_argument("--variantes", default="E,EC2,B,C2")
    args = parser.parse_args()
    blocks: dict = {}
    for r in csv.DictReader(TRACE.open(encoding="utf-8")):
        key = (r["modelo"], r["cenario"], int(r["fold"]))
        blocks[key] = float(r["r2_teste_medio"])
    extra = {"gotaas_cheb": "GOTAA"} | {
        f"gotaa_{v}": f"GOTAA-{v}" for v in args.variantes.split(",")
    }
    for name, label in extra.items():
        for s in SCENARIOS:
            for k in range(1, 6):
                v = fold_r2(name, s, k)
                if v is not None:
                    blocks[label, s, k] = v
    models = sorted(
        {m for m, _, _ in blocks}
        & {
            m
            for m in {m for m, _, _ in blocks}
            if all((m, s, k) in blocks for s in SCENARIOS for k in range(1, 6))
        }
    )
    missing = sorted(set(extra.values()) - set(models))
    if missing:
        print("incompletos (fora da tabela):", ", ".join(missing))
    matrix = np.array(
        [
            [blocks[m, s, k] for m in models]
            for s in SCENARIOS
            for k in range(1, 6)
        ]
    )
    ranks = np.array([rankdata(-row) for row in matrix]).mean(0)
    mean = matrix.mean(0)
    print(
        f"{'modelo':<18}{'média':>7}{'posição':>9}  "
        + "".join(f"{s:>15}" for s in SCENARIOS)
    )
    for i in np.argsort(-mean):
        per = [
            np.mean([blocks[models[i], s, k] for k in range(1, 6)])
            for s in SCENARIOS
        ]
        print(
            f"{models[i]:<18}{mean[i]:7.3f}{ranks[i]:9.2f}  "
            + "".join(f"{v:15.3f}" for v in per)
        )
    stat, p = friedmanchisquare(*matrix.T)
    n_models = len(models)
    q = studentized_range.ppf(0.95, n_models, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(n_models * (n_models + 1) / (6 * matrix.shape[0]))
    print(
        f"\nFriedman: {n_models} modelos, {matrix.shape[0]} blocos, "
        f"chi2 = {stat:.1f}, p = {p:.1e}; CD de Nemenyi = {cd:.2f}"
    )


if __name__ == "__main__":
    main()
