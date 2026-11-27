"""Equação, ganhos do setpoint e subgrafo do GOTA da rodada de setpoint.

Carrega os modelos salvos por `run_setpoint_preds.py`
(`outputs/cv/models_setpoint/gotas_aex_<cenario>_f<k>_s42.pt`), sem
retreinar, e extrai de cada fold, só na validação:

- a equação afim exata (`GOTASAutoencoder.equation`), com a atenção
  fixada na média da validação e sem o resíduo MLP (o de Chebyshev é
  explícito e fica);
- a fidelidade: R² entre a previsão da equação e a do modelo completo;
- os ganhos do setpoint `D_k` em unidades físicas: como o modelo lê só
  u(t+H), o ganho do passo k sobre a entrada q é `g[k, i, H-1, q]`,
  levado às unidades do MinMax do treino;
- o subgrafo (força das arestas, com corte de 10% da mais forte).

Grava `outputs/cv/report_setpoint_equacao.{json,txt}`.

Uso (da raiz do repo):
    S=notebooks/training/scripts/extract_setpoint_equation.py
    uv run --extra ml --extra tune --extra boost python $S
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import run_cv_benchmark as bench
import torch
from run_improvements import evaluate

from mimo_sys.training.data import FEATURE_COLS

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "outputs" / "cv" / "models_setpoint"
OUT = ROOT / "outputs" / "cv" / "report_setpoint_equacao"
CENARIOS = ("sp_full_h12", "sp_pumps_h12")
N_FOLDS = 5
KEEP = 0.1


def r2(true: np.ndarray, pred: np.ndarray) -> float:
    """R² médio das saídas, sobre todas as origens e passos."""
    true = true.reshape(-1, true.shape[-1])
    pred = pred.reshape(true.shape)
    num = ((true - pred) ** 2).sum(0)
    den = ((true - true.mean(0)) ** 2).sum(0)
    return float((1 - num / den).mean())


def one_fold(scenario: str, fold: int) -> dict:  # noqa: PLR0914
    saved = torch.load(
        MODELS / f"gotas_aex_{scenario}_f{fold}_s42.pt",
        weights_only=False,
        map_location="cpu",
    )
    cfg, model, pp = saved["config"], saved["model"], saved["preprocessor"]
    model = model.cpu().eval()
    bench.H = cfg.output_window

    model.attention_log = []
    full = evaluate(cfg, model, pp, ("val",))
    total = sum(t for t, _ in model.attention_log)
    attention = total / sum(n for _, n in model.attention_log)
    model.attention_log = None

    offset, h, g = model.equation(attention)
    residual = model.residual
    model.residual, model.fixed_attention = None, attention
    eq = evaluate(cfg, model, pp, ("val",))
    model.residual, model.fixed_attention = residual, None

    n_nodes = h.shape[-1]
    names = FEATURE_COLS + ["balanco_acumulado"][: n_nodes - len(FEATURE_COLS)]
    targets = model.target_idx.tolist()
    known = model.known_idx.tolist()
    lo = np.asarray(pp.scaler.data_min_)
    hi = np.asarray(pp.scaler.data_max_)
    rng = hi - lo
    # Ganho do setpoint u(t+H) em cada passo k, em unidades físicas.
    d = g[:, :, -1, :].numpy()  # (K, i, q)
    d_phys = d * rng[targets][None, :, None] / rng[known][None, None, :]
    strength, kept = model.subgraph(h, g, model.known_idx, KEEP)
    # Força só do passado (h) por origem do nó: saídas, entradas, balanço.
    past = h.pow(2).sum((0, 2)).sqrt().numpy()
    # Sem o nó do balanço, completa com zero para alinhar os folds.
    pad = len(FEATURE_COLS) + 1 - n_nodes
    strength = np.pad(strength.numpy(), ((0, 0), (0, pad)))
    kept = np.pad(kept.numpy(), ((0, 0), (0, pad)))
    past = np.pad(past, ((0, 0), (0, pad)))
    names = [*FEATURE_COLS, "balanco_acumulado"]
    return {
        "fidelidade": r2(full["val_pred"], eq["val_pred"]),
        "r2_val_modelo": r2(full["val_true"], full["val_pred"]),
        "r2_val_equacao": r2(eq["val_true"], eq["val_pred"]),
        "nos": names,
        "saidas": [names[i] for i in targets],
        "entradas": [names[q] for q in known],
        "ganho_setpoint": d_phys.tolist(),
        "forca": strength.tolist(),
        "mantida": kept.tolist(),
        "forca_passado": past.tolist(),
        "no_balanco": pad == 0,
        "residuo_grau": int(cfg.model_kwargs.get("residual_degree", 0)),
    }


def same_sign(values: np.ndarray) -> int:
    """Folds com o mesmo sinal da média."""
    return int((np.sign(values) == np.sign(values.mean())).sum())


def main() -> None:
    report = {}
    lines = []
    for scenario in CENARIOS:
        folds = [one_fold(scenario, k) for k in range(1, N_FOLDS + 1)]
        report[scenario] = folds
        d = np.array([f["ganho_setpoint"] for f in folds])  # (F, K, i, q)
        lines.append(f"# {scenario}")
        lines.append(
            "fidelidade: " + " ".join(f"{f['fidelidade']:.4f}" for f in folds)
        )
        lines.append(
            "R² val modelo/equação: "
            + " ".join(
                f"{f['r2_val_modelo']:.3f}/{f['r2_val_equacao']:.3f}"
                for f in folds
            )
        )
        ent, sai = folds[0]["entradas"], folds[0]["saidas"]
        for k in (0, 5, d.shape[1] - 1):
            lines.append(f"ganho do setpoint, passo {k + 1} (média ± dp):")
            for i, s in enumerate(sai):
                cells = "  ".join(
                    f"{ent[q][:10]}={d[:, k, i, q].mean():+.4f}"
                    f"±{d[:, k, i, q].std():.4f}"
                    for q in range(len(ent))
                )
                lines.append(f"  {s:20s} {cells}")
        lines.append("ganho médio sobre os passos (média ± dp entre folds):")
        dm = d.mean(axis=1)
        for i, s in enumerate(sai):
            cells = "  ".join(
                f"{ent[q][:10]}={dm[:, i, q].mean():+.4f}"
                f"±{dm[:, i, q].std():.4f}"
                f"(sinal {same_sign(dm[:, i, q])}/5)"
                for q in range(len(ent))
            )
            lines.append(f"  {s:20s} {cells}")
        nos = folds[0]["nos"]
        lines.append("força do passado por nó (média entre folds):")
        fp = np.array([f["forca_passado"] for f in folds]).mean(0)
        for i, s in enumerate(sai):
            lines.append(
                f"  {s:20s} "
                + " ".join(
                    f"{n[:8]}={fp[i, j]:.3f}" for j, n in enumerate(nos)
                )
            )
        lines.append("arestas mantidas (folds em que a aresta fica):")
        kept = np.array([f["mantida"] for f in folds]).sum(0)
        fr = np.array([f["forca"] for f in folds])
        frel = (fr / fr.max(axis=2, keepdims=True)).mean(0)
        for i, s in enumerate(sai):
            lines.append(
                f"  {s:20s} "
                + " ".join(
                    f"{n[:8]}={kept[i, j]}({frel[i, j]:.2f})"
                    for j, n in enumerate(nos)
                )
            )
        lines.append("")
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1))
    OUT.with_suffix(".txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
