"""Retreina os modelos da tabela final do setpoint e grava as previsões.

O `run_setpoint.py` só grava métricas. Para os testes dos resíduos
(ACF, Ljung-Box, Billings, t, Shapiro-Wilk), este script retreina cada
modelo × cenário × fold com a semente 42 e os hiperparâmetros do rastreio
(`docs/resultados/setpoint_ranking_final_rastreio.csv`), e grava as
previsões de validação e teste em
`outputs/cv/preds_setpoint/{modelo}_{cenario}_f{fold}_s42.npz`, no mesmo
formato de `outputs/cv/preds`, e o modelo treinado em
`outputs/cv/models_setpoint/{modelo}_{cenario}_f{fold}_s42.pt`.

O `.pt` guarda `model` (a rede, já em CPU e em `eval`, ou o booster),
`preprocessor`, `config` (o `TrainConfig`), `params` e, nas redes,
`state_dict`. Para carregar:
    torch.load(caminho, weights_only=False)

Os hiperparâmetros da rodada rápida vêm da busca antiga, que tinha opções
que saíram do espaço atual (ex.: `latent_dim=8`); por isso a tentativa
fixa aceita qualquer valor gravado. O patience segue a rodada de origem:
25 na rápida e 10 na do Optuna.

Também confere o R² de teste do retreino contra o R² da semente 42 no
jsonl de origem (`preds_setpoint/conferencia.jsonl`). Jobs já gravados
são pulados, então dá para interromper e retomar.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_setpoint_preds.py \
        [--modelos a,b] [--cenarios x,y] [--shard i/n] [--sementes 42,43]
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
import torch

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "docs/resultados/setpoint_ranking_final_rastreio.csv"
PREDS = rs.OUT / "preds_setpoint"
MODELS = rs.OUT / "models_setpoint"
CHECK = PREDS / "conferencia.jsonl"
SEED = 42
# os que entram no diagnóstico dos resíduos: os 5 primeiros e o CatBoost
DEFAULT = "gotas_aex,gotas_aex_att,xgboost,gota_rx,gotas_a,catboost"


class RecordedTrial(optuna.trial.FixedTrial):
    """Tentativa fixa que aceita valores fora da lista de opções atual."""

    def suggest_categorical(self, name: str, choices: object) -> object:
        # `self.params` só tem os já sugeridos; os dados vêm em `_params`
        self._suggested_params[name] = self._params[name]
        return self._params[name]


def capture_model(store: dict) -> None:
    """Faz o `bench.evaluate` guardar a rede e o pré-processador em `store`."""
    original = rs.bench.evaluate

    def evaluate(cfg: object, net: object, pp: object, splits: tuple) -> dict:
        store.update(config=cfg, model=net, preprocessor=pp)
        return original(cfg, net, pp, splits)

    rs.bench.evaluate = evaluate


def reference_r2(
    path: str, model: str, scenario: str, fold: int, seed: int
) -> list:
    """R² de teste da semente 42 no jsonl de origem."""
    for row in map(json.loads, Path(path).open(encoding="utf-8")):
        if (row["modelo"], row["cenario"], row["fold"], row["semente"]) == (
            model,
            scenario,
            fold,
            seed,
        ):
            return row["r2"]
    return []


def main() -> None:  # noqa: PLR0914
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", default=DEFAULT)
    parser.add_argument("--cenarios", default=",".join(rs.NEW))
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--sementes", default=str(SEED))
    args = parser.parse_args()
    models = args.modelos.split(",")
    scenarios = args.cenarios.split(",")
    PREDS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    trained: dict = {}
    capture_model(trained)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    rows = [
        r
        for r in csv.DictReader(TRACE.open(encoding="utf-8"))
        if r["chave"] in models and r["cenario"] in scenarios
    ]
    seeds = [int(x) for x in args.sementes.split(",")]
    jobs = [(r, seed) for r in rows for seed in seeds]
    shard, n_shards = map(int, args.shard.split("/"))
    jobs = jobs[shard - 1 :: n_shards]
    for i, (r, seed) in enumerate(jobs, 1):
        model, scenario, fold = r["chave"], r["cenario"], int(r["fold"])
        name = f"{model}_{scenario}_f{fold}_s{seed}"
        out = PREDS / f"{name}.npz"
        if out.exists() and (MODELS / f"{name}.pt").exists():
            continue
        t0 = time.time()
        params = json.loads(r["melhores_params"])
        # a rodada rápida treinou com patience 25; a do Optuna, com 10
        rs.BASE["patience"] = 25 if r["caminho"] == "rapido" else rs.PATIENCE
        trained.clear()
        arrays = rs.fit(
            model, scenario, fold, RecordedTrial(params), seed, ("val", "test")
        )
        net = trained.get("model")
        if isinstance(net, torch.nn.Module):
            trained["state_dict"] = net.state_dict()
        torch.save({**trained, "params": params}, MODELS / f"{name}.pt")
        np.savez(out, **arrays)
        r2 = rs.test_r2(arrays, scenario, fold)
        ref = reference_r2(r["resultados"], model, scenario, fold, seed)
        row = {
            "modelo": model,
            "cenario": scenario,
            "fold": fold,
            "semente": seed,
            "r2": r2,
            "r2_tabela": ref,
            "dif_max": max(abs(a - b) for a, b in zip(r2, ref, strict=True))
            if ref
            else None,
            "segundos": round(time.time() - t0, 1),
        }
        print(f"[{i}/{len(jobs)}]", row, flush=True)
        with CHECK.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
