"""Roda o `run_setpoint.py` em vários workers com um painel ao vivo.

Um único comando: lança `--workers` processos (`--shard i/n`), guarda a
saída de cada um em `outputs/cv/setpoint_<caminho>_<i>.log` e mostra uma
barra de progresso, o que cada worker treina agora e uma tabela modelo x
cenário (`3/5` = folds feitos; o número é o R² médio das 3 saídas quando
os 5 folds terminam; `pula` = sem a busca de origem). Este processo não
importa torch: só lê os arquivos que os workers escrevem.

Por padrão, só treina os modelos: cada um usa a melhor configuração da
busca que já existe (trajetória completa), 1 semente. Com `--optuna`,
faz a busca própria por modelo, cenário e fold, só na validação
(`--trials`), e o teste com as 3 sementes finais.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/run_setpoint_live.py \
        [--optuna] [--trials 30] [--workers 2] [--modelos a,b] \
        [--cenarios x,y]
    ... run_setpoint_live.py --assistir   # só o painel

Ctrl+C fecha o painel e para os workers; rodar de novo retoma de onde
parou (o que já está no `.jsonl` é pulado).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import optuna
from rich.console import Group
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

SCRIPTS = Path(__file__).resolve().parent
OUT = Path(
    os.environ.get("MIMO_CV_OUT", SCRIPTS.parents[2] / "outputs" / "cv")
)
N_FOLDS = 5
TITLES = {"rapido": "treino", "optuna": "com Optuna"}
REFRESH_S = 5


def short(scenario: str) -> str:
    """`sp_pumps_h12` -> `sp_pumps 12`, para caber na tabela."""
    name, h = scenario.rsplit("_h", 1)
    return f"{name.replace('sem_futuro', 'sem_fut')} {h}"


def read_rows(path: str) -> list[dict]:
    results = OUT / f"setpoint_{path}.jsonl"
    if not results.exists():
        return []
    rows = []
    for line in results.open():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # linha sendo escrita
            continue
    return rows


def read_workers(path: str, n: int) -> list[dict]:
    states = []
    for i in range(1, n + 1):
        f = OUT / f"setpoint_{path}_worker{i}.json"
        try:
            states.append(json.loads(f.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            states.append({"jobs": [], "atual": None, "pulados": []})
    return states


def tally(states: list[dict], rows: list[dict]) -> dict:
    """Fila de todos os workers e o que já está no `.jsonl`."""
    jobs = {(m, s, f): k for st in states for m, s, f, k in st["jobs"]}
    skipped = {tuple(j) for st in states for j in st["pulados"]}
    seeds: dict[tuple, int] = {}
    r2: dict[tuple, list] = {}
    for r in rows:
        key = (r["modelo"], r["cenario"], r["fold"])
        if key in jobs:
            seeds[key] = seeds.get(key, 0) + 1
            r2.setdefault(key[:2], []).append(sum(r["r2"]) / 3)
    done = sum(min(v, jobs[k]) for k, v in seeds.items())
    done += sum(jobs[k] for k in skipped if k in jobs)
    return {
        "jobs": jobs,
        "skipped": skipped,
        "seeds": seeds,
        "r2": r2,
        "total": sum(jobs.values()),
        "done": done,
    }


def cell(t: dict, model: str, scenario: str) -> str:
    folds = [k for k in t["jobs"] if k[:2] == (model, scenario)]
    if not folds:
        return "—"
    full = sum(t["seeds"].get(k, 0) >= t["jobs"][k] for k in folds)
    miss = sum(k in t["skipped"] for k in folds)
    if full == len(folds):
        vals = t["r2"][(model, scenario)]
        return f"[green]{sum(vals) / len(vals):.3f}"
    if full + miss == len(folds):
        return f"[yellow]{full}/{len(folds)} pula"
    return f"{full}/{len(folds)}" if full else "[dim]·"


def build_table(path: str, t: dict) -> Table:
    models = list(dict.fromkeys(m for m, _, _ in t["jobs"]))
    scenarios = list(dict.fromkeys(s for _, s, _ in t["jobs"]))
    title = TITLES[path]
    table = Table(title=f"{title}: folds feitos / R² médio dos 5 folds")
    table.add_column("modelo", style="bold")
    for s in scenarios:
        table.add_column(short(s), justify="right")
    for m in models:
        table.add_row(m, *(cell(t, m, s) for s in scenarios))
    return table


def worker_lines(path: str, states: list[dict], procs: list) -> str:
    now, lines = time.time(), []
    for i, (st, proc) in enumerate(zip(states, procs, strict=True), 1):
        code = proc.poll() if proc else None
        if code not in {None, 0}:
            log = OUT / f"setpoint_{path}_{i}.log"
            lines.append(f"[red]worker {i} parou (código {code}): {log}")
        elif st["atual"]:
            m, s, f, t0 = st["atual"]
            lines.append(
                f"worker {i}: {m} · {s} · fold {f} ({now - t0:.0f} s)"
            )
        else:
            lines.append(f"worker {i}: [dim]ocioso")
    return "\n".join(lines)


def watch(path: str, n: int, procs: list, keep: bool) -> None:
    """Atualiza o painel até os workers terminarem (ou para sempre)."""
    progress = Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("restam"),
        TimeRemainingColumn(),
        speed_estimate_period=1800,
    )
    task = None
    with Live(refresh_per_second=1, screen=False) as live:
        while True:
            states = read_workers(path, n)
            t = tally(states, read_rows(path))
            if task is None and t["total"]:
                # O que já estava feito ao retomar não conta na
                # velocidade (nem no tempo restante).
                task = progress.add_task(
                    "treinos", total=t["total"], completed=t["done"]
                )
            if task is not None:
                progress.update(task, total=t["total"], completed=t["done"])
            live.update(
                Group(
                    progress,
                    worker_lines(path, states, procs),
                    build_table(path, t),
                )
            )
            if not keep and all(
                p is None or p.poll() is not None for p in procs
            ):
                return
            time.sleep(REFRESH_S)


def launch(path: str, n: int, args: argparse.Namespace) -> list:
    """Lança os `n` workers de um caminho, com a saída em log."""
    extra = []
    for flag in ("modelos", "cenarios", "trials"):
        if getattr(args, flag) is not None:
            extra += [f"--{flag}", str(getattr(args, flag))]
    if path == "optuna":
        # cria as tabelas antes: dois workers criando o mesmo SQLite
        # ao mesmo tempo colidem ("table ... already exists")
        optuna.storages.RDBStorage(f"sqlite:///{OUT / 'optuna_setpoint.db'}")
    procs = []
    for i in range(1, n + 1):
        (OUT / f"setpoint_{path}_worker{i}.json").unlink(missing_ok=True)
        log = (OUT / f"setpoint_{path}_{i}.log").open("a")
        procs.append(
            subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    str(SCRIPTS / "run_setpoint.py"),
                    path,
                    "--shard",
                    f"{i}/{n}",
                    *extra,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"},
            )
        )
    return procs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--optuna",
        action="store_true",
        help="busca do Optuna por cenário (padrão: só treinar)",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--assistir", action="store_true")
    parser.add_argument("--modelos")
    parser.add_argument("--cenarios")
    parser.add_argument("--trials", type=int, help="só com --optuna")
    args = parser.parse_args()
    if args.trials is not None and not args.optuna:
        parser.error("--trials só vale com --optuna")
    path = "optuna" if args.optuna else "rapido"

    procs: list = []
    try:
        procs = (
            [None] * args.workers
            if args.assistir
            else launch(path, args.workers, args)
        )
        watch(path, args.workers, procs, keep=args.assistir)
    except KeyboardInterrupt:
        for p in procs:
            if p and p.poll() is None:
                p.terminate()
        print("parado; rode o mesmo comando para retomar")


if __name__ == "__main__":
    main()
