"""Painel ao vivo do GOTAA: teste com wavelet e busca com o Optuna.

Só lê o que o `run_gotaas_cheb.py` escreve, sem importar torch:

- o log do teste com wavelet (`--niveis`), com o R² de cada fold contra o
  GOTAA sem bandas;
- os estudos `gotaa_opt_<cenario>_f<fold>` do `optuna_setpoint.db`
  (tentativas feitas e melhor R² de validação);
- o log da busca, com o R² de teste de cada semente final.

Mostra uma barra de progresso e uma tabela cenário x fold: `busca 7/15`
enquanto o Optuna procura (com o melhor R² de validação), e o R² de teste
médio das sementes quando o treino final termina.

Uso (da raiz do repo):
    uv run --extra tune python notebooks/training/scripts/gotaa_live.py \
        [--logs <pasta dos logs>] [--trials 15] [--sementes 3]

Ctrl+C fecha só o painel; o treino continua.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import optuna
from rich.console import Group
from rich.live import Live
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

ROOT = Path(__file__).resolve().parents[3]
STORAGE = f"sqlite:///{ROOT / 'outputs' / 'cv' / 'optuna_setpoint.db'}"
SCENARIOS = (
    "sem_futuro_h12",
    "sem_futuro_h6",
    "sp_full_h12",
    "sp_pumps_h12",
    "sp_full_h6",
    "sp_pumps_h6",
)
LINE = re.compile(r"^(\S+) f(\d) s(\d+): (\S+) ([-\d.]+)")
DONE = (
    optuna.trial.TrialState.COMPLETE,
    optuna.trial.TrialState.PRUNED,
    optuna.trial.TrialState.FAIL,
)


def read_tests(path: Path, model: str) -> dict:
    """`(cenário, fold) -> [R² de cada semente]` do log."""
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(line)
        if m and m.group(4) == model:
            key = (m.group(1), int(m.group(2)))
            out.setdefault(key, []).append(float(m.group(5)))
    return out


def read_studies() -> dict:
    """`(cenário, fold) -> (tentativas feitas, melhor R² de validação)`."""
    out = {}
    try:
        names = {
            s.study_name
            for s in optuna.get_all_study_summaries(STORAGE)
            if s.study_name.startswith("gotaa_opt_")
        }
    except Exception:  # noqa: BLE001 - banco ainda não criado
        return out
    for name in names:
        scenario, fold = name.removeprefix("gotaa_opt_").rsplit("_f", 1)
        study = optuna.load_study(study_name=name, storage=STORAGE)
        trials = study.get_trials(deepcopy=False, states=DONE)
        done = [t for t in trials if t.value is not None]
        best = max((t.value for t in done), default=None)
        out[scenario, int(fold)] = (len(trials), best)
    return out


def cell(
    key: tuple, studies: dict, tests: dict, trials: int, seeds: int
) -> str:
    r2 = tests.get(key, [])
    if len(r2) >= seeds:
        return f"[bold green]{sum(r2) / len(r2):.3f}[/]"
    if r2:
        return f"[green]teste {len(r2)}/{seeds}[/]"
    n, best = studies.get(key, (0, None))
    if n == 0:
        return "[dim]-[/]"
    best_txt = f" ({best:.3f})" if best is not None else ""
    return f"[yellow]busca {n}/{trials}[/]{best_txt}"


def build(args: argparse.Namespace, progress: Progress, task: int) -> Group:
    studies = read_studies()
    tests = read_tests(args.logs / "gotaa_optuna.log", "gotaa_opt")
    wave = read_tests(args.logs / "gotaa_wavelet.log", "gotaa_wavelet3")

    table = Table(
        title="GOTAA com Optuna: busca (melhor R² de validação) / "
        "R² de teste médio das sementes"
    )
    table.add_column("cenário")
    for f in range(1, 6):
        table.add_column(f"fold {f}", justify="center")
    table.add_column("média", justify="center")
    for s in SCENARIOS:
        cells = [
            cell((s, f), studies, tests, args.trials, args.sementes)
            for f in range(1, 6)
        ]
        folds = [tests.get((s, f), []) for f in range(1, 6)]
        full = all(len(r) >= args.sementes for r in folds)
        mean = (
            f"[bold]{sum(sum(r) / len(r) for r in folds) / 5:.3f}[/]"
            if full
            else ""
        )
        table.add_row(s, *cells, mean)

    wave_table = Table(
        title="Teste com wavelet (n_w = 3), sem futuro 12 h, semente 42"
    )
    for f in range(1, 6):
        wave_table.add_column(f"fold {f}", justify="center")
    wave_table.add_column("média", justify="center")
    vals = [wave.get(("sem_futuro_h12", f), []) for f in range(1, 6)]
    row = [f"{v[0]:.3f}" if v else "[dim]-[/]" for v in vals]
    done = [v[0] for v in vals if v]
    row.append(
        f"[bold]{sum(done) / len(done):.3f}[/] (sem bandas: 0,659)"
        if len(done) == 5  # noqa: PLR2004
        else f"{len(done)}/5"
    )
    wave_table.add_row(*row)

    total = len(SCENARIOS) * 5 * (args.trials + args.sementes)
    finished = sum(
        min(studies.get((s, f), (0, None))[0], args.trials)
        + min(len(tests.get((s, f), [])), args.sementes)
        for s in SCENARIOS
        for f in range(1, 6)
    )
    progress.update(task, total=total, completed=finished)
    return Group(wave_table, progress, table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--sementes", type=int, default=3)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    progress = Progress(
        TextColumn("tentativas + treinos finais"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    )
    task = progress.add_task("gotaa", total=1)
    with Live(build(args, progress, task), refresh_per_second=1) as live:
        try:
            while True:
                time.sleep(10)
                live.update(build(args, progress, task))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
