"""GOTAA: o GOTAS-A com o resíduo de Chebyshev do GOTA.

Retreina o GOTAS-A com os hiperparâmetros que a busca escolheu em cada
fold e cenário (`docs/resultados/setpoint_ranking_final_rastreio.csv`),
trocando só o resíduo: em vez do MLP, o polinômio de Chebyshev explícito
do GOTA (`residual_kind="chebyshev"`, 48 atrasos, grau 5, os valores
mais escolhidos para o GOTA). Assim o modelo inteiro fica uma equação.
Grava as previsões em `outputs/cv/preds_setpoint/gotaas_cheb_*.npz` e
compara o R² de teste com o do GOTAS-A na mesma semente.

Com `--niveis n` (n > 0), o passado de cada série é decomposto em
`n + 1` bandas à trous, com atenção e ganho por banda (`levels` em
`GOTASAttention`); as previsões vão para `gotaa_wavelet{n}_*`.

Com `--variante V`, roda uma versão da ablação do GOTAA (`VARIANTS`:
falhas simuladas, memória própria penalizada, estados latentes, grafo
por regime e prior físico), com prefixo `gotaa_<V>_*`.

Com `--optuna`, busca os hiperparâmetros do GOTAA com o Optuna (TPE, as
mesmas tentativas por fold e cenário dos outros modelos), no espaço do
GOTAS-A mais os do GOTAA: atrasos e grau do Chebyshev e o número de
bandas *wavelet* (0 = sem bandas). Depois treina a melhor configuração
com as sementes pedidas e grava `gotaa_opt_*`.

Uso (da raiz do repo):
    S=notebooks/training/scripts/run_gotaas_cheb.py
    uv run --extra ml --extra tune --extra boost python $S \
        [--cenarios sem_futuro_h12] [--sementes 42]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import run_setpoint as rs
import torch
from run_setpoint_preds import RecordedTrial, capture_model

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "docs/resultados/setpoint_ranking_final_rastreio.csv"
PREDS = rs.OUT / "preds_setpoint"
MODELS = rs.OUT / "models_setpoint"
CHEB = {
    "residual_kind": "chebyshev",
    "residual_lags": 48,
    "residual_degree": 5,
}


# Grafo físico da análise exploratória: (saída, nó). Saídas: 0 vazão de
# distribuição, 1 nível, 2 pressão. Nós: 0-2 bombas, 3 vazão de entrada,
# 4 vazão de distribuição, 5 nível, 6 pressão, 7 balanço acumulado.
PRIOR = (
    (0, 0), (0, 1), (0, 2), (0, 6),
    (1, 3), (1, 4), (1, 7),
    (2, 0), (2, 1), (2, 2), (2, 4), (2, 5),
)  # fmt: skip
OWN = {"own_penalty": 1.0}
# Ablação do plano: A_f = GOTAA com falhas simuladas; B = memória própria
# penalizada; C = B + estados latentes; D = B + regimes; E = B + prior.
VARIANTS = {
    "Af": {},
    "B": OWN,
    "C2": {**OWN, "latent_states": 2},
    "C3": {**OWN, "latent_states": 3},
    "D2": {**OWN, "regimes": 2},
    "D3": {**OWN, "regimes": 3},
    "E": {**OWN, "prior_edges": PRIOR, "prior_weight": 2.0},
    "EC2": {
        **OWN,
        "prior_edges": PRIOR,
        "prior_weight": 2.0,
        "latent_states": 2,
    },
}


# GOTAA-E com n níveis de wavelet: Ew = diferença ao último valor antes
# da decomposição; Ewc = diferença em cada componente.
_E = {**OWN, "prior_edges": PRIOR, "prior_weight": 2.0}
VARIANTS |= {f"Ew{n}": {**_E, "levels": n} for n in range(1, 6)}
VARIANTS |= {
    f"Ewc{n}": {**_E, "levels": n, "band_diff": "componentes"}
    for n in range(1, 6)
}


def register(levels: int, variant: str = "") -> str:
    """Registra a variante em `run_setpoint.MODELS` e devolve o nome."""
    if variant:
        name = f"gotaa_{variant}"
        extra = VARIANTS[variant]
        # Como o GOTA: treino com falhas simuladas no passado.
        rs.GOTA_FAILURES.add(name)
    else:
        name = f"gotaa_wavelet{levels}" if levels else "gotaas_cheb"
        extra = {"levels": levels}
    rs.MODELS[name] = (
        "gotas_a",
        rs._strategy(model_kwargs={**CHEB, **extra}),  # noqa: SLF001
    )
    return name


OPT = "gotaa_opt"
STATE: dict = {}


def tuned(cfg: object) -> object:
    """Hiperparâmetros próprios do GOTAA, sugeridos na tentativa atual."""
    trial = STATE["trial"]
    extra = {
        "residual_kind": "chebyshev",
        "residual_lags": trial.suggest_categorical(
            "residual_lags", [12, 24, 48]
        ),
        "residual_degree": trial.suggest_categorical(
            "residual_degree", [2, 3, 5]
        ),
        "levels": trial.suggest_categorical("levels", [0, 2, 3, 4]),
    }
    return replace(cfg, model_kwargs={**cfg.model_kwargs, **extra})


def optimize(scenarios: list[str], seeds: list[int], trials: int) -> None:
    """Busca com o Optuna e treino final da melhor configuração."""
    rs.MODELS[OPT] = ("gotas_a", tuned)
    fit = rs.fit

    def fit_with_trial(*args: object, **kwargs: object) -> dict:
        STATE["trial"] = args[3]
        return fit(*args, **kwargs)

    rs.fit = fit_with_trial
    rs.bench.memory_guard()
    rs.bench.isolate_mlflow()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trained: dict = {}
    capture_model(trained)
    for scenario in scenarios:
        for fold in range(1, 6):
            best = rs.tune(OPT, scenario, fold, trials)
            print(f"{scenario} f{fold}: melhor {best}", flush=True)
            for seed in seeds:
                out = PREDS / f"{OPT}_{scenario}_f{fold}_s{seed}.npz"
                pt = MODELS / f"{OPT}_{scenario}_f{fold}_s{seed}.pt"
                if not (out.exists() and pt.exists()):
                    trained.clear()
                    arrays = rs.fit(
                        OPT,
                        scenario,
                        fold,
                        RecordedTrial(best),
                        seed,
                        ("val", "test"),
                    )
                    np.savez(out, **arrays)
                    torch.save({**trained, "params": best}, pt)
                r2 = rs.test_r2(dict(np.load(out)), scenario, fold)
                print(
                    f"{scenario} f{fold} s{seed}: {OPT} "
                    f"{np.mean(r2):.3f} {np.round(r2, 3).tolist()}",
                    flush=True,
                )


def main() -> None:  # noqa: PLR0914 - linear script
    parser = argparse.ArgumentParser()
    parser.add_argument("--cenarios", default="sem_futuro_h12")
    parser.add_argument("--sementes", default="42")
    parser.add_argument("--niveis", type=int, default=0)
    parser.add_argument("--variante", choices=sorted(VARIANTS), default="")
    parser.add_argument("--optuna", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    if args.optuna:
        optimize(
            args.cenarios.split(","),
            [int(s) for s in args.sementes.split(",")],
            args.trials,
        )
        return
    name = register(args.niveis, args.variante)
    scenarios = args.cenarios.split(",")
    seeds = [int(s) for s in args.sementes.split(",")]
    trained: dict = {}
    capture_model(trained)
    rows = [
        r
        for r in csv.DictReader(TRACE.open(encoding="utf-8"))
        if r["chave"] == "gotas_a" and r["cenario"] in scenarios
    ]
    for r in rows:
        scenario, fold = r["cenario"], int(r["fold"])
        params = json.loads(r["melhores_params"])
        rs.BASE["patience"] = 25 if r["caminho"] == "rapido" else rs.PATIENCE
        for seed in seeds:
            out = PREDS / f"{name}_{scenario}_f{fold}_s{seed}.npz"
            pt = MODELS / f"{name}_{scenario}_f{fold}_s{seed}.pt"
            if not (out.exists() and pt.exists()):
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
                torch.save({**trained, "params": params}, pt)
            new = rs.test_r2(dict(np.load(out)), scenario, fold)
            ref_path = PREDS / f"gotas_a_{scenario}_f{fold}_s{seed}.npz"
            ref = rs.test_r2(dict(np.load(ref_path)), scenario, fold)
            print(
                f"{scenario} f{fold} s{seed}: {name} "
                f"{np.mean(new):.3f} {np.round(new, 3).tolist()} | "
                f"GOTAS-A {np.mean(ref):.3f} {np.round(ref, 3).tolist()}",
                flush=True,
            )


if __name__ == "__main__":
    main()
