"""Teste rápido: os modelos sem nenhuma entrada futura conhecida.

Cenário `sem_futuro`: nem a programação das bombas nem a vazão de
entrada do horizonte entram (`future_known=()`). Sem busca: cada modelo
usa a melhor configuração do cenário `pumps` de cada fold, 1 semente. O
GOTA usa a média no lugar da atenção e o treino com falhas simuladas,
como no modelo final. A cascata do nível usa a vazão de entrada do dia
anterior, como no `pumps`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_sem_futuro.py [modelo ...]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import optuna
import run_cv_benchmark as bench
from run_cv_all import OUT
from run_decomposition import SCENARIOS
from run_gotas_v2 import FailureInjection
from run_improvements import _blend_weights, _levels, _split  # noqa: PLC2701

from mimo_sys.training.augmentations import Compose
from mimo_sys.training.evaluation import r2_per_output

SCENARIOS["sem_futuro"] = {"future_known": ()}
STORAGE = f"sqlite:///{OUT / 'optuna.db'}"
RESULTS = OUT / "sem_futuro.jsonl"
SEED = 42
MODELS = ("gotas_aex", "xgboost", "catboost", "mlp")
train_module = sys.modules["mimo_sys.training.train"]


def run(model: str, fold: int) -> dict:
    """Treina com a melhor configuração do `pumps` e mede val e teste."""
    study = optuna.load_study(
        study_name=f"{model}_pumps_f{fold}", storage=STORAGE
    )
    trial = optuna.trial.FixedTrial(study.best_params)
    original_cfg, original_aug = (
        bench.neural_config,
        train_module._augmentations,
    )  # noqa: SLF001
    if model == "gotas_aex":
        # GOTA: média no lugar da atenção e falhas simuladas no treino.
        def gota_config(*args: object, **kwargs: object) -> object:
            cfg = original_cfg(*args, **kwargs)
            cfg.model_kwargs["attention"] = "mean"
            return cfg

        bench.neural_config = gota_config
        train_module._augmentations = lambda cfg: Compose(  # noqa: SLF001
            [FailureInjection(cfg.input_window)], p=1.0
        )
    try:
        arrays = bench.fit_predict(
            trial, model, "sem_futuro", fold, SEED, ("val", "test")
        )
    finally:
        bench.neural_config = original_cfg
        train_module._augmentations = original_aug  # noqa: SLF001
    f = bench.FOLDS[fold - 1]
    weights = _blend_weights(bench.usable(_split(arrays, "val"), f.train_end))
    test = bench.usable(_split(arrays, "test"), f.val_end)
    r2 = r2_per_output(test["true"], _levels(test, weights))
    return {"modelo": model, "fold": fold, "r2": [float(v) for v in r2]}


def main() -> None:
    bench.memory_guard()
    bench.isolate_mlflow()
    done = set()
    if RESULTS.exists():
        done = {
            (r["modelo"], r["fold"]) for r in map(json.loads, RESULTS.open())
        }
    for model in sys.argv[1:] or MODELS:
        for fold in range(1, 6):
            if (model, fold) in done:
                continue
            row = run(model, fold)
            with RESULTS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(row, flush=True)
    rows = [json.loads(line) for line in RESULTS.open()]
    for model in sorted({r["modelo"] for r in rows}):
        r2 = np.array([r["r2"] for r in rows if r["modelo"] == model])
        print(
            f"{model:10s} R² médio {r2.mean():.3f} ± {r2.mean(1).std():.3f}"
            f"  vazão {r2[:, 0].mean():.3f}  nível {r2[:, 1].mean():.3f}"
            f"  pressão {r2[:, 2].mean():.3f}  (folds: {len(r2)})"
        )


if __name__ == "__main__":
    main()
