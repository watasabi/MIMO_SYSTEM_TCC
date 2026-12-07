"""Ablação por componente do GOTA: retira uma peça por vez e retreina.

Parte do GOTA final (`gotaa_E`) e, para cada componente, retreina nos 6
cenários, 5 folds e 3 sementes com os mesmos hiperparâmetros do GOTA
(rastreio do `gotas_a`). Grava `preds_setpoint/gota_abl_<peça>_*.npz`.
Jobs já gravados são pulados.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_gota_ablation.py [--pecas a,b]
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import optuna
import run_setpoint as rs
import torch
from run_gotaas_cheb import CHEB, MODELS, PREDS, TRACE, VARIANTS
from run_setpoint_preds import RecordedTrial, capture_model

FULL = {**CHEB, **VARIANTS["E"]}
# peça retirada -> (rótulo, mudança no modelo, mudança no TrainConfig)
ABLATIONS: dict[str, tuple[str, dict, dict]] = {
    "grafo": ("sem o grafo", {"cross_edges": False}, {}),
    "atencao": (
        "atenção trocada pela média",
        {"uniform_attention": True},
        {},
    ),
    "consulta": (
        "sem consulta pelo ponto de operação",
        {"operating_query": False},
        {},
    ),
    "residuo": (
        "sem o resíduo",
        {"residual_kind": "mlp", "residual_hidden": 0},
        {},
    ),
    "cheb_linear": ("resíduo linear (grau 1)", {"residual_degree": 1}, {}),
    "memoria": ("sem penalizar a memória própria", {"own_penalty": 0.0}, {}),
    "prior": ("sem o prior físico", {"prior_weight": 0.0}, {}),
    "esparsidade": (
        "sem regularização esparsa",
        {},
        {"message_l1_weight": 0.0},
    ),
    "falhas": ("sem falhas simuladas", {}, {}),
}
SEEDS = (42, 43, 44)


def register(piece: str) -> str:
    _, model_kwargs, fields = ABLATIONS[piece]
    name = f"gota_abl_{piece}"
    rs.MODELS[name] = (
        "gotas_a",
        rs._strategy(  # noqa: SLF001
            model_kwargs={**FULL, **model_kwargs}, **fields
        ),
    )
    if piece != "falhas":
        rs.GOTA_FAILURES.add(name)
    return name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pecas", default=",".join(ABLATIONS))
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rs.bench.memory_guard()
    rs.bench.isolate_mlflow()
    trained: dict = {}
    capture_model(trained)
    rows = [
        r
        for r in csv.DictReader(TRACE.open(encoding="utf-8"))
        if r["chave"] == "gotas_a" and r["cenario"] in rs.NEW
    ]
    for piece in args.pecas.split(","):
        name = register(piece)
        for r in rows:
            scenario, fold = r["cenario"], int(r["fold"])
            params = json.loads(r["melhores_params"])
            rs.BASE["patience"] = (
                25 if r["caminho"] == "rapido" else rs.PATIENCE
            )
            for seed in SEEDS:
                stem = f"{name}_{scenario}_f{fold}_s{seed}"
                out = PREDS / f"{stem}.npz"
                if out.exists():
                    continue
                trained.clear()
                arrays = rs.fit(
                    name,
                    scenario,
                    fold,
                    RecordedTrial(params),
                    seed,
                    ("val", "test"),
                )
                np.savez(out, **arrays)
                torch.save(
                    {**trained, "params": params}, MODELS / f"{stem}.pt"
                )
                r2 = np.mean(rs.test_r2(arrays, scenario, fold))
                print(f"FEITO {stem} {r2:.3f}", flush=True)


if __name__ == "__main__":
    main()
