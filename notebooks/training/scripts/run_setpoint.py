"""Entradas futuras como setpoint em `t + H`, e sem nenhum futuro.

Na operação, sabe-se só o valor que cada entrada terá no fim do
horizonte (o setpoint), não a trajetória hora a hora. No modo
`setpoint`, as entradas conhecidas só aparecem na linha `t + H` do
horizonte; as horas `t+1 .. t+H-1` ficam desconhecidas, e a cascata do
nível usa a vazão de entrada do dia anterior. Cenários, cada um em 6 h
(`u(t+6)`) e 12 h (`u(t+12)`):

- `sp_pumps`, `sp_full`: setpoint das bombas (e da vazão de entrada);
- `sem_futuro`: nenhuma entrada futura;
- `pumps`, `full`: trajetória completa; continuam registrados (o
  caminho `rapido` já os rodou), mas saíram da lista padrão.

Dois caminhos:

- `rapido`: sem busca; cada modelo usa a melhor configuração da busca
  de trajetória (`pumps` ou `full`; `pumps` para o `sem_futuro`) de
  cada fold, 1 semente (`setpoint_rapido.jsonl`);
- `optuna`: busca própria por modelo, cenário e fold, só na validação
  (mesmo objetivo de `run_cv_benchmark.tune`), e o teste com as 3
  sementes finais (`setpoint_optuna.jsonl`, `optuna_setpoint.db`).

Modelos: as arquiteturas da validação cruzada, as variantes do GOTA
(`gotas_aex` com a média no lugar da atenção, `gotas_aex_att` com a
atenção, `gota_rx` com FIR, ARX e lag sazonal sob L2; todas com falhas
simuladas no treino) e as estratégias do GOTAS antigo que fazem sentido
sem futuro (`gotas+...`). Redes em `bf16-mixed`, menos StemGNN e SGN.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_setpoint.py rapido|optuna \
        [--shard i/n] [--modelos a,b] [--cenarios x,y] [--trials 30]
    ... run_setpoint.py status    # progresso e tabela parcial
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import run_cv_benchmark as bench
from optuna_integration import PyTorchLightningPruningCallback
from run_cv_all import FINAL_SEEDS, OUT
from run_decomposition import BASE, PUMPS, SCENARIOS
from run_gotas_v2 import FailureInjection
from run_improvements import (
    _blend_weights,  # noqa: PLC2701
    _crossfit_val,  # noqa: PLC2701
    _levels,  # noqa: PLC2701
    _split,  # noqa: PLC2701
)

from mimo_sys.training.augmentations import Compose
from mimo_sys.training.data import INPUT_COLS
from mimo_sys.training.evaluation import r2_per_output
from mimo_sys.training.train import (
    TrainConfig,
    inflow_trajectory_known,
    setpoint_column,
)

TRAJECTORY = {"full": tuple(INPUT_COLS), "pumps": PUMPS}
HORIZONS = (6, 12)
NEW: list[str] = []
for _h in HORIZONS:
    for _name, _known in TRAJECTORY.items():
        SCENARIOS[f"{_name}_h{_h}"] = {
            "future_known": _known,
            "output_window": _h,
        }
        SCENARIOS[f"sp_{_name}_h{_h}"] = {
            "future_known": _known,
            "future_known_mode": "setpoint",
            "output_window": _h,
        }
        NEW.append(f"sp_{_name}_h{_h}")  # só o setpoint u(t+H)
    SCENARIOS[f"sem_futuro_h{_h}"] = {"future_known": (), "output_window": _h}
    NEW.append(f"sem_futuro_h{_h}")

SOURCE_STORAGE = f"sqlite:///{OUT / 'optuna.db'}"
STORAGE = f"sqlite:///{OUT / 'optuna_setpoint.db'}"
RESULTS = {
    "rapido": OUT / "setpoint_rapido.jsonl",
    "optuna": OUT / "setpoint_optuna.jsonl",
}
SEED = 42
FP32 = {"stemgnn", "sgn"}  # bf16 falha (StemGNN) ou erra 65 % (SGN)
# Early stopping mais curto que o da validação cruzada (25): o
# treino é limitado pelo Python a cada época, e a busca roda centenas
# de vezes. Vale para a busca e para as sementes finais (o `rapido`,
# rodado antes desta mudança, usou 25).
PATIENCE = 10
BASE["patience"] = PATIENCE


def _strategy(**fields: object) -> Callable[[TrainConfig], TrainConfig]:
    """Campos do `TrainConfig` (e `model_kwargs`) sobre o GOTAS antigo."""
    kwargs = fields.pop("model_kwargs", {})

    def apply(cfg: TrainConfig) -> TrainConfig:
        cfg = replace(cfg, **fields)
        extra = {k: v(cfg) if callable(v) else v for k, v in kwargs.items()}
        return replace(cfg, model_kwargs={**cfg.model_kwargs, **extra})

    return apply


# Nome -> (modelo do benchmark, ajuste da configuração).
MODELS: dict[str, tuple[str, Callable[[TrainConfig], TrainConfig] | None]] = {
    name: (name, None)
    for name in (
        "gotas",
        "gotas_w",
        "gotas_lpv",
        "gotas_a",
        "gotas_ss",
        "gotas_ae",
        "gota_rx",
        "xgboost",
        "catboost",
        "armax",
        "mlp",
        "lstm",
        "gru",
        "mpnn",
        "sgn",
        "stemgnn",
        "seq2seq_latent_gnn",
        "fourier_gnn",
    )
}
MODELS["gotas_aex"] = (
    "gotas_aex",
    _strategy(model_kwargs={"attention": "mean"}),
)
MODELS["gotas_aex_att"] = ("gotas_aex", None)
# Estratégias do GOTAS antigo (`run_improvements`, `run_decomposition`).
MODELS |= {
    # I4: o grafo prevê a vazão de entrada futura, que é desconhecida.
    "gotas+vazao_prevista": (
        "gotas",
        _strategy(clean_train=True, predict_inflow=True),
    ),
    # R1: setpoint de pressão estimado (mediana da mesma hora, 7 dias).
    "gotas+setpoint_pressao": ("gotas", _strategy(setpoint_feature=True)),
    # R2: três regimes escolhidos a cada passo por esse setpoint.
    "gotas+regimes": (
        "gotas",
        _strategy(
            setpoint_feature=True,
            model_kwargs={
                "n_regimes": 3,
                "regime_per_step": True,
                "gate_idx": lambda cfg: (setpoint_column(cfg),),
            },
        ),
    ),
    # C5: base sazonal y(t-24), conhecida na origem.
    "gotas+sazonal24": ("gotas", _strategy(target_decomposition="seasonal24")),
    # I5: curva das bombas (Hammerstein) com o treino limpo.
    "gotas+hammerstein": (
        "gotas",
        _strategy(
            clean_train=True, model_kwargs={"input_nonlinearity_degree": 3}
        ),
    ),
}
GOTA_FAILURES = {"gotas_aex", "gotas_aex_att"}  # o gota_rx já treina assim


def applicable(model: str, scenario: str) -> bool:
    """A vazão prevista só existe onde a trajetória dela não é conhecida."""
    if model != "gotas+vazao_prevista":
        return True
    spec = SCENARIOS[scenario]
    cfg = TrainConfig(future_exog=True, **spec)
    return not inflow_trajectory_known(cfg)


def fit(  # noqa: PLR0913
    model: str,
    scenario: str,
    fold: int,
    trial: optuna.Trial,
    seed: int,
    splits: tuple[str, ...],
    callbacks: list | None = None,
) -> dict[str, np.ndarray]:
    """Treina um candidato com as mudanças do modelo e devolve `splits`."""
    bench_model, adjust = MODELS[model]
    original_cfg = bench.neural_config
    original_aug = bench.train.__globals__["_augmentations"]
    original_h, original_prec = bench.H, BASE.get("precision")
    bench.H = SCENARIOS[scenario]["output_window"]
    BASE["precision"] = "32-true" if bench_model in FP32 else "bf16-mixed"

    def config(*args: object, **kwargs: object) -> TrainConfig:
        cfg = original_cfg(*args, **kwargs)
        return adjust(cfg) if adjust else cfg

    bench.neural_config = config
    if model in GOTA_FAILURES:
        bench.train.__globals__["_augmentations"] = lambda cfg: Compose(
            [FailureInjection(cfg.input_window)], p=1.0
        )
    try:
        return bench.fit_predict(
            trial, bench_model, scenario, fold, seed, splits, callbacks
        )
    finally:
        bench.neural_config = original_cfg
        bench.train.__globals__["_augmentations"] = original_aug
        bench.H = original_h
        if original_prec is None:
            BASE.pop("precision", None)
        else:
            BASE["precision"] = original_prec


def test_r2(arrays: dict, scenario: str, fold: int) -> list[float]:
    """R² do teste por saída, com a combinação do nível da validação."""
    h, f = SCENARIOS[scenario]["output_window"], bench.FOLDS[fold - 1]
    original, bench.H = bench.H, h
    try:
        val = bench.usable(_split(arrays, "val"), f.train_end)
        test = bench.usable(_split(arrays, "test"), f.val_end)
    finally:
        bench.H = original
    r2 = r2_per_output(test["true"], _levels(test, _blend_weights(val)))
    return [float(v) for v in r2]


def source_params(model: str, scenario: str, fold: int) -> dict:
    """Melhor configuração da busca de trajetória (caminho rápido)."""
    source = scenario.removeprefix("sp_").split("_h")[0]
    source = "pumps" if source == "sem_futuro" else source
    study = optuna.load_study(
        study_name=f"{MODELS[model][0]}_{source}_f{fold}",
        storage=SOURCE_STORAGE,
    )
    return study.best_params


def tune(model: str, scenario: str, fold: int, n_trials: int) -> dict:
    """Busca retomável na validação; devolve a melhor configuração."""
    bench_model = MODELS[model][0]
    start = bench.FOLDS[fold - 1].train_end
    study = optuna.create_study(
        study_name=f"{model}_{scenario}_f{fold}",
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=bench.TUNE_SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=10
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        callbacks = (
            [PyTorchLightningPruningCallback(trial, monitor="val_r2")]
            if bench_model in bench.NEURAL
            else None
        )
        arrays = fit(
            model,
            scenario,
            fold,
            trial,
            bench.TUNE_SEED,
            ("val",),
            callbacks,
        )
        original, bench.H = bench.H, SCENARIOS[scenario]["output_window"]
        try:
            val = bench.usable(_split(arrays, "val"), start)
        finally:
            bench.H = original
        return float(r2_per_output(val["true"], _crossfit_val(val)).mean())

    states = (
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.FAIL,
    )
    done = len(study.get_trials(deepcopy=False, states=states))
    study.optimize(
        objective,
        n_trials=max(0, n_trials - done),
        catch=(RuntimeError, ValueError),
        gc_after_trial=True,
    )
    return study.best_params


def jobs(models: list[str], scenarios: list[str]) -> list[tuple]:
    return [
        (m, s, f)
        for m in models
        for s in scenarios
        for f in range(1, len(bench.FOLDS) + 1)
        if applicable(m, s)
    ]


def seeds_of(path: str, model: str) -> tuple[int, ...]:
    seeds = (SEED,) if path == "rapido" else FINAL_SEEDS
    return seeds[:1] if MODELS[model][0] == "armax" else seeds


def worker_state(path: str, shard: int) -> Path:
    """Fila, job atual e pulados de um worker (lido pelo painel)."""
    return OUT / f"setpoint_{path}_worker{shard}.json"


def run(path: str, args: argparse.Namespace) -> None:
    results = RESULTS[path]
    done = set()
    if results.exists():
        done = {
            (r["modelo"], r["cenario"], r["fold"], r["semente"])
            for r in map(json.loads, results.open())
        }
    shard, n_shards = map(int, args.shard.split("/"))
    todo = jobs(args.modelos, args.cenarios)[shard - 1 :: n_shards]
    state = {
        "jobs": [[m, s, f, len(seeds_of(path, m))] for m, s, f in todo],
        "atual": None,
        "pulados": [],
    }
    state_file = worker_state(path, shard)

    def save_state() -> None:
        state_file.write_text(json.dumps(state))

    save_state()
    for model, scenario, fold in todo:
        seeds = seeds_of(path, model)
        if all((model, scenario, fold, s) in done for s in seeds):
            continue
        t0 = time.time()
        state["atual"] = [model, scenario, fold, t0]
        save_state()
        try:
            params = (
                source_params(model, scenario, fold)
                if path == "rapido"
                else tune(model, scenario, fold, args.trials)
            )
        except (KeyError, ValueError) as err:  # busca de origem ausente
            print(f"pula {model} {scenario} f{fold}: {err}", flush=True)
            state["pulados"].append([model, scenario, fold])
            save_state()
            continue
        for seed in seeds:
            if (model, scenario, fold, seed) in done:
                continue
            trial = optuna.trial.FixedTrial(params)
            arrays = fit(model, scenario, fold, trial, seed, ("val", "test"))
            row = {
                "modelo": model,
                "cenario": scenario,
                "fold": fold,
                "semente": seed,
                "r2": test_r2(arrays, scenario, fold),
                "segundos": round(time.time() - t0, 1),
            }
            print(row, flush=True)
            with results.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            t0 = time.time()
    state["atual"] = None
    save_state()


def status(args: argparse.Namespace) -> None:
    """Progresso de cada caminho e a tabela parcial (média dos folds)."""
    for path, results in RESULTS.items():
        rows = (
            list(map(json.loads, results.open())) if results.exists() else []
        )
        total = len(jobs(args.modelos, args.cenarios))
        cells = {(r["modelo"], r["cenario"], r["fold"]) for r in rows}
        spent = sum(r["segundos"] for r in rows)
        rate = spent / max(len(cells), 1)
        left = (total - len(cells)) * rate / 3600
        print(
            f"\n== {path}: {len(cells)}/{total} (modelo, cenário, fold) "
            f"feitos, {spent / 3600:.1f} h de treino, "
            f"faltam ~{left:.1f} h num processo"
        )
        table: dict[tuple[str, str], list] = {}
        for r in rows:
            table.setdefault((r["modelo"], r["cenario"]), []).append(r["r2"])
        scen = [s for s in args.cenarios if any(k[1] == s for k in table)]
        if not scen:
            continue
        print(f"{'R² médio':24}" + "".join(f"{s:>15}" for s in scen))
        for model in args.modelos:
            if not any((model, s) in table for s in scen):
                continue
            cells_txt = ""
            for s in scen:
                r2 = np.array(table.get((model, s), []))
                cells_txt += (
                    f"{r2.mean():>11.3f}({len(r2)})" if len(r2) else " " * 15
                )
            print(f"{model:24}" + cells_txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("caminho", choices=("rapido", "optuna", "status"))
    parser.add_argument("--shard", default="1/1", help="i/n: parte i de n")
    parser.add_argument("--modelos", default=",".join(MODELS))
    parser.add_argument("--cenarios", default=",".join(NEW))
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    args.modelos = args.modelos.split(",")
    args.cenarios = args.cenarios.split(",")
    unknown = set(args.modelos) - set(MODELS) | set(args.cenarios) - set(NEW)
    if unknown:
        parser.error(f"desconhecido: {sorted(unknown)}")
    if args.caminho == "status":
        status(args)
        return
    bench.memory_guard()
    bench.isolate_mlflow()
    run(args.caminho, args)


if __name__ == "__main__":
    main()
