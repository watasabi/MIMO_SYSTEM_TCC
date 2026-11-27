"""Relatório da ablação do GOTAA (rodada 1 do plano).

Para cada variante (`run_gotaas_cheb.VARIANTS`, mais o GOTAA original
`gotaas_cheb` e o GOTA `gotas_aex` como referências) e cenário, com a
semente 42 e os 5 folds, lê as previsões e os modelos salvos e mede:

- R² de teste (`run_setpoint.test_r2`, média das 3 saídas);
- na validação, o R² do modelo completo, sem o grafo (arestas j -> i,
  j != i) e sem a memória própria (aresta i -> i e resíduo), zerando a
  parte em `GOTASAttention.parts`, sem retreinar;
- fidelidade da equação: R² entre a previsão com a atenção fixa (sem o
  deslocamento do *setpoint* na consulta) e a do modelo completo;
- arestas cruzadas mantidas (força >= 10% da mais forte da saída),
  dentro e fora do prior físico (`run_gotaas_cheb.PRIOR`);
- nas versões com regimes, o peso médio de cada regime na validação.

Grava `outputs/cv/report_gotaa_ablacao.{json,txt}`.

Uso (da raiz do repo):
    uv run --extra ml --extra tune --extra boost python \
        notebooks/training/scripts/report_gotaa_ablation.py
"""

from __future__ import annotations

import json
import types

import numpy as np
import run_cv_benchmark as bench
import run_setpoint as rs
import torch
from run_gotaas_cheb import PRIOR, VARIANTS
from run_improvements import evaluate

PREDS = rs.OUT / "preds_setpoint"
MODELS = rs.OUT / "models_setpoint"
OUT = rs.OUT / "report_gotaa_ablacao"
SCENARIOS = ("sem_futuro_h12", "sp_pumps_h12", "sp_full_h12")
NAMES = {
    "gotas_aex": "GOTA",
    "gotaas_cheb": "A (GOTAA)",
    **{f"gotaa_{v}": v for v in VARIANTS if not v.startswith("Ew")},
}
KEEP = 0.1


def r2(true: np.ndarray, pred: np.ndarray) -> float:
    true = true.reshape(-1, true.shape[-1])
    pred = pred.reshape(true.shape)
    num = ((true - pred) ** 2).sum(0)
    den = ((true - true.mean(0)) ** 2).sum(0)
    return float((1 - num / den).mean())


def val_r2(cfg: object, model: torch.nn.Module, pp: object) -> tuple:
    e = evaluate(cfg, model, pp, ("val",))
    return r2(e["val_true"], e["val_pred"]), e["val_pred"]


def without(model: torch.nn.Module, drop: str) -> None:
    """Faz o `forward` somar as partes, menos `drop`."""

    def forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        parts = self.parts(x)
        return sum(v for k, v in parts.items() if k != drop).transpose(1, 2)

    model.forward = types.MethodType(forward, model)


def edge_strength(model: torch.nn.Module) -> torch.Tensor:
    """`(i, j)` força das arestas no filtro explícito."""
    with torch.no_grad():
        attn = model.attention()[0]  # (i, k, j, l)
        gain = model.gain
        if getattr(model, "regimes", 0):
            gain = gain.abs().mean(0)
        direct = (attn * gain[..., None]).pow(2).sum((1, 3)).sqrt()
        if getattr(model, "latent_states", 0):
            scores = torch.einsum("rkd,jld->rkjl", model.query_z, model.key)
            attn_z = torch.softmax(scores * model.scale, dim=-1)
            equiv = torch.einsum(
                "ikr,rkj,rkjl->ikjl", model.decoder, model.gain_z, attn_z
            )
            cross = equiv.pow(2).sum((1, 3)).sqrt()
            own = model._own()  # noqa: SLF001
            return direct * own + cross * (1 - own)
        return direct


def analyse(name: str, scenario: str, fold: int) -> dict:  # noqa: PLR0914
    out: dict = {}
    npz = PREDS / f"{name}_{scenario}_f{fold}_s42.npz"
    if not npz.exists():
        return out
    out["r2_teste"] = float(
        np.mean(rs.test_r2(dict(np.load(npz)), scenario, fold))
    )
    pt = MODELS / f"{name}_{scenario}_f{fold}_s42.pt"
    if name == "gotas_aex" or not pt.exists():
        return out
    saved = torch.load(pt, weights_only=False, map_location="cpu")
    cfg, model, pp = saved["config"], saved["model"], saved["preprocessor"]
    model = model.cpu().eval()
    # Nos cenários de setpoint, o GOTAS-A vem dentro do
    # `SetpointGainWrapper`: as partes e a atenção são do modelo interno,
    # e o termo do setpoint continua somado por fora.
    core = getattr(model, "model", model)
    bench.H = cfg.output_window
    full, full_pred = val_r2(cfg, model, pp)
    out["r2_val"] = full
    for drop, key in (("grafo", "sem_grafo"), ("propria", "sem_propria")):
        without(core, drop)
        out[key] = val_r2(cfg, model, pp)[0]
        del core.forward
    if getattr(core, "regimes", 0):
        weights = []
        original = core.regime_weights

        def log_weights(x: torch.Tensor) -> torch.Tensor:
            pi = original(x)
            weights.append(pi.detach())
            return pi

        core.regime_weights = log_weights
        val_r2(cfg, model, pp)
        del core.regime_weights
        out["pi"] = torch.cat(weights).mean(0).tolist()
    # Fidelidade: atenção fixa, sem o deslocamento do setpoint.
    attention = core.attention
    core.attention = lambda x=None: attention(None)  # noqa: ARG005
    _, fixed_pred = val_r2(cfg, model, pp)
    del core.attention
    out["fidelidade"] = r2(full_pred, fixed_pred)
    strength = edge_strength(core)
    targets = core.target_idx.tolist()
    rel = strength / strength.max(dim=1, keepdim=True).values
    prior = {(i, j) for i, j in PRIOR}
    kept_in = kept_out = 0
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            if j == targets[i] or rel[i, j] < KEEP:
                continue
            if (i, j) in prior:
                kept_in += 1
            else:
                kept_out += 1
    out["arestas_prior"] = kept_in
    out["arestas_fora"] = kept_out
    return out


def main() -> None:
    report: dict = {}
    lines = []
    keys = (
        "r2_teste",
        "r2_val",
        "sem_grafo",
        "sem_propria",
        "fidelidade",
        "arestas_prior",
        "arestas_fora",
    )
    for scenario in SCENARIOS:
        lines.append(f"# {scenario} (semente 42; média dos 5 folds)")
        lines.append(
            f"{'versão':<11}{'teste':>7}{'val':>7}{'s/grafo':>9}"
            f"{'s/própria':>10}{'Δgrafo':>8}{'Δprópria':>9}{'fidel.':>8}"
            f"{'prior':>7}{'fora':>6}  regimes"
        )
        report[scenario] = {}
        for name, label in NAMES.items():
            folds = [analyse(name, scenario, k) for k in range(1, 6)]
            if not all(folds):
                continue
            report[scenario][label] = folds
            mean = {
                k: float(np.mean([f[k] for f in folds]))
                for k in keys
                if all(k in f for f in folds)
            }

            def fmt(k: str, w: int, d: int = 3) -> str:
                return f"{mean[k]:>{w}.{d}f}" if k in mean else " " * w

            dg = (
                f"{mean['r2_val'] - mean['sem_grafo']:>8.3f}"
                if "sem_grafo" in mean
                else " " * 8
            )
            dp = (
                f"{mean['r2_val'] - mean['sem_propria']:>9.3f}"
                if "sem_propria" in mean
                else " " * 9
            )
            pi = ""
            if all("pi" in f for f in folds):
                pi = str(np.round(np.mean([f["pi"] for f in folds], 0), 2))
            lines.append(
                f"{label:<11}{fmt('r2_teste', 7)}{fmt('r2_val', 7)}"
                f"{fmt('sem_grafo', 9)}{fmt('sem_propria', 10)}{dg}{dp}"
                f"{fmt('fidelidade', 8)}{fmt('arestas_prior', 7, 1)}"
                f"{fmt('arestas_fora', 6, 1)}  {pi}"
            )
        lines.append("")
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1))
    OUT.with_suffix(".txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
