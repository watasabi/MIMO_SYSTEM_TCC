"""Testes de correlação para validar modelos não lineares.

Porte de `crossco.m` e `xcorrel.m` do NNSYSID 2.0 (M. Nørgaard, DTU,
2000; `data/external/nnsysid-1.0.0.zip`), mais os cinco testes de
Billings e Voon (1986). Referências:

- Billings, S. A.; Voon, W. S. F. Correlation based model validity tests
  for non-linear models. Int. J. Control, v. 44, p. 235-244, 1986.
- Billings, S. A.; Jamaluddin, H. B.; Chen, S. Properties of neural
  networks with applications to modelling non-linear dynamical systems.
  Int. J. Control, v. 55, p. 193-224, 1992.
- Billings, S. A.; Zhu, Q. M. Nonlinear model validation using
  correlation tests. Int. J. Control, v. 60, p. 1107-1120, 1994.

Diferenças do original: aqui os sinais chegam prontos e alinhados no
tempo (o `.m` recalcula a rede e usa `U(1:N)` contra `Y(nmax+1:Ndat)`),
e amostras `NaN` (falhas de sensor) não entram nas somas.
"""

from __future__ import annotations

import numpy as np

__all__ = ["billings_voon", "confidence", "crossco", "xcorrel"]

MAXLAG = 25  # o mesmo do xcorrel.m


def crossco(v: np.ndarray, w: np.ndarray, maxlag: int = MAXLAG) -> np.ndarray:
    """Coeficientes de correlação cruzada, como o `crossco.m`.

    O atraso `k` correlaciona `v(t)` com `w(t + k)`: `k > 0` quer dizer
    que `v` vem antes de `w`.

    Args:
        v: Primeiro sinal (1-D); `NaN` marca amostra ausente.
        w: Segundo sinal, do mesmo tamanho.
        maxlag: Maior atraso, reduzido a `len(v) - 1` se preciso.

    Returns:
        Vetor de `2 * maxlag + 1` coeficientes, de `-maxlag` a `maxlag`.

    Raises:
        ValueError: Se os sinais têm tamanhos diferentes.
    """
    v, w = np.ravel(v).astype(float), np.ravel(w).astype(float)
    if v.shape != w.shape:
        raise ValueError("v and w must have the same length")
    maxlag = min(maxlag, len(v) - 1)
    # Sem NaN, é exatamente o original; com NaN, o par não soma nada.
    v = np.nan_to_num(v - np.nanmean(v))
    w = np.nan_to_num(w - np.nanmean(w))
    norm = np.sqrt((v @ v) * (w @ w))
    n = len(v)
    return np.array(
        [
            (v[: n - k] @ w[k:] if k >= 0 else w[: n + k] @ v[-k:]) / norm
            for k in range(-maxlag, maxlag + 1)
        ]
    )


def confidence(e: np.ndarray) -> float:
    """Faixa de 95 %, `1,96 / sqrt(N)`, com `N` amostras válidas."""
    return float(1.96 / np.sqrt(np.sum(~np.isnan(e))))


def xcorrel(
    e: np.ndarray, u: np.ndarray, y: np.ndarray, maxlag: int = MAXLAG
) -> dict[str, np.ndarray]:
    """As seis funções do `xcorrel.m` para uma entrada e uma saída.

    A ordem dos argumentos do `crossco` é a do original, então em 1-4 o
    atraso positivo correlaciona o resíduo com a entrada **posterior**
    (o contrário de `phi_ue(tau)` dos artigos, ver `billings_voon`).

    Args:
        e: Resíduo de um passo.
        u: Entrada, alinhada a `e`.
        y: Saída medida, alinhada a `e`.
        maxlag: Maior atraso.

    Returns:
        Nome da função -> coeficientes de `-maxlag` a `maxlag`.
    """
    e2, u2, alpha, beta = e * e, u * u, y * e, u * e
    pairs = {
        "(e, u)": (e, u),
        "(e², u²)": (e2, u2),
        "(e, u²)": (e, u2),
        "(e, ue)": (e, beta),
        "(e², ye)": (e2, alpha),
        "(u², ye)": (u2, alpha),
    }
    return {k: crossco(a, b, maxlag) for k, (a, b) in pairs.items()}


def billings_voon(
    e: np.ndarray, u: np.ndarray, maxlag: int = MAXLAG
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Os cinco testes de Billings e Voon, na convenção dos artigos.

    `phi_ab(tau)` correlaciona `a(t - tau)` com `b(t)`. Um modelo
    adequado tem `phi_ee` nula fora de `tau = 0`, e as outras quatro
    nulas (`phi_e(eu)` só se exige em `tau >= 0`).

    Args:
        e: Resíduo de um passo.
        u: Entrada, alinhada a `e`.
        maxlag: Maior atraso.

    Returns:
        Nome do teste -> (atrasos testados, coeficientes).
    """
    lags = np.arange(-maxlag, maxlag + 1)
    e2, u2 = e * e, u * u
    eu = np.append((e * u)[1:], np.nan)  # (eu)(t) = e(t+1) u(t+1)
    every = np.ones_like(lags, dtype=bool)
    out = {
        "ee": (lags != 0, crossco(e, e, maxlag)),
        "ue": (every, crossco(u, e, maxlag)),
        "e(eu)": (lags >= 0, crossco(eu, e, maxlag)),
        "u²'e": (every, crossco(u2, e, maxlag)),
        "u²'e²": (every, crossco(u2, e2, maxlag)),
    }
    return {k: (lags[m], r[m]) for k, (m, r) in out.items()}
