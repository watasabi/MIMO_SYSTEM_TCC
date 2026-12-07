"""GOTAS-A: graph of attention filters, direct multi-step forecast.

Plan: `docs/18_plano-gotas-w.md` (exploração). Idea from the
encoder-decoder with dot-product attention of
`data/external/seq2seq attention.ipynb`: at every horizon step the
model spreads one weight per past hour, and the attention map tells
which hours it reads. Here the attention lives on each edge of the
graph, and the forecast is **direct** (every step from the observed
past, no recursion) and **anchored on the last observed value**, the two
choices that make the tree ensembles robust in the cross-validation:

    y_i(t+k) = y_i(t-1) + b_ik
               + sum_j g_ijk * sum_tau a_ijk(tau) * [s_j(t-tau) - s_j(t-1)]
               + sum_{j known} sum_{k' <= k} c_ijkk' * [u_j(t+k') - u_j(t-1)]

`a_ijk` is a softmax over the lags `tau = 1..W` (sums to 1), from a
query of target `i` at step `k` against a key of sender `j` at lag
`tau`. With `operating_query=False` the attention is fixed after
training and every edge is the explicit kernel `g_ijk * a_ijk(tau)`
(`kernel`). With `operating_query=True` the query also reads the known
inputs at step `k` (the pump schedule), so the lags each step reads
change with the operating point; `attention` returns the map.

Shape:
    - Input: `(batch, past + horizon, n_nodes)` (known future in input)
    - Output: `(batch, horizon, len(target_idx))`
"""

from __future__ import annotations

import math

import torch
from torch import nn

from mimo_sys.architectures.gotas_wavelet import atrous

__all__ = ["GOTASAttention"]

DEFAULT_KNOWN_FUTURE = (0, 1, 2, 3)


class GOTASAttention(nn.Module):
    """Direct graph forecaster with one attention filter per edge and step.

    Args:
        n_nodes: Number of series.
        input_window: Length of `x`: past window plus the horizon.
        output_window: Forecast horizon `K`.
        target_idx: Output nodes, in return order.
        attention_dim: Size of queries and keys.
        operating_query: Queries also read the known inputs at the step.
        residual_hidden: Width of a nonlinear residual MLP on each
            output's own past (0 disables), zero-initialised.
        residual_kind: `mlp` (the MLP above) or `chebyshev`: an explicit
            Chebyshev polynomial of the last `residual_lags` values of
            each output, degree `residual_degree`, as in the GOTA; it
            ignores `residual_hidden` and keeps the model an equation.
        residual_lags: Lags of the Chebyshev residual.
        residual_degree: Degree of the Chebyshev residual.
        levels: Causal Haar à trous levels of the past (0 disables).
            With `levels > 0` every series is split into `levels + 1`
            bands and each band has its own query, key and gain; the
            band messages add up, so each edge is still one linear
            filter of the past.
        band_diff: Where the difference to the last value is taken with
            bands. `antes`: decompose `s(t-tau) - s(t)` (the constant
            goes to the approximation, details are unchanged); `componentes`:
            decompose the series and subtract from every band its own
            value at `t`.
        own_penalty: Extra L1 weight (relative to the group lasso) on the
            Chebyshev residual, so a series' own memory pays like the
            graph does (B).
        latent_states: Number of latent states `r` (0 disables). Cross
            edges `j -> i` (j is not output `i`) go through `r` states,
            each one a filtered sum of the senders, and a linear decoder
            `C`: the equivalent edge filter is `sum_r C g a`, explicit and
            of low rank (C). Own edges `i -> i` stay direct.
        regimes: Number of edge-gain regimes `M` (0 disables). The gain
            of every edge is `sum_m pi_m(rho) g^m`, with `rho` the on/off
            state of the `regime_idx` nodes at the origin and `pi` a
            softmax of it: one explicit graph per operating point (D).
        regime_idx: Nodes whose on/off state selects the regime.
        prior_edges: `(target position, sender node)` pairs of the
            physical prior graph; cross edges outside it pay
            `prior_weight` more in the group lasso (E).
        prior_weight: Extra group-lasso weight of non-prior cross edges.
        known_future_idx: Nodes whose future values are real inputs.
        cross_edges: `False` drops every edge `j -> i`, `j != i` (ablation).
        uniform_attention: `True` replaces the learned attention by the
            plain mean over the lags (ablation).
    """

    def __init__(  # noqa: PLR0913, PLR0915 - every knob is a config field
        self,
        n_nodes: int,
        input_window: int,
        output_window: int,
        target_idx: list[int],
        *,
        attention_dim: int = 8,
        operating_query: bool = False,
        residual_hidden: int = 0,
        residual_kind: str = "mlp",
        residual_lags: int = 24,
        residual_degree: int = 3,
        levels: int = 0,
        band_diff: str = "antes",
        own_penalty: float = 0.0,
        latent_states: int = 0,
        regimes: int = 0,
        regime_idx: tuple[int, ...] = (0, 1, 2),
        prior_edges: tuple[tuple[int, int], ...] = (),
        prior_weight: float = 0.0,
        known_future_idx: tuple[int, ...] = DEFAULT_KNOWN_FUTURE,
        cross_edges: bool = True,
        uniform_attention: bool = False,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.output_window = output_window
        self.past_len = input_window - output_window
        if self.past_len < 2:  # noqa: PLR2004
            raise ValueError("input_window must leave at least 2 past rows")
        self.register_buffer(
            "target_idx", torch.tensor(target_idx, dtype=torch.long)
        )
        self.register_buffer(
            "known_idx", torch.tensor(known_future_idx, dtype=torch.long)
        )
        n_t, n_k, h = len(target_idx), len(known_future_idx), output_window
        lags = self.past_len - 1  # tau = 1..W-1 (tau = 0 is the anchor)
        self.scale = 1 / math.sqrt(attention_dim)
        self.levels = levels
        if band_diff not in {"antes", "componentes"}:
            raise ValueError(f"unknown band_diff: {band_diff!r}")
        self.band_diff = band_diff
        # Com bandas, um eixo `m` à frente de consulta, chave e ganho.
        band = (levels + 1,) if levels > 0 else ()
        self.query = nn.Parameter(
            0.1 * torch.randn(*band, n_t, h, attention_dim)
        )
        self.key = nn.Parameter(
            0.1 * torch.randn(*band, n_nodes, lags, attention_dim)
        )
        self.operating = (
            nn.Linear(n_k, n_t * attention_dim, bias=False)
            if operating_query
            else None
        )
        self.gain = nn.Parameter(0.01 * torch.randn(*band, n_t, h, n_nodes))
        # Known future inputs, causal over the horizon: (i, k, j, k').
        self.future = nn.Parameter(torch.zeros(n_t, h, n_k, h))
        self.register_buffer("future_causal", torch.tril(torch.ones(h, h)))
        self.bias = nn.Parameter(torch.zeros(n_t, h))
        self.residual = None
        self.residual_coeffs = None
        if residual_kind not in {"mlp", "chebyshev"}:
            raise ValueError(f"unknown residual_kind: {residual_kind!r}")
        if residual_kind == "chebyshev":
            self.residual_coeffs = nn.Parameter(
                torch.zeros(
                    n_t,
                    h,
                    min(residual_lags, self.past_len),
                    residual_degree,
                )
            )
        elif residual_hidden > 0:
            self.residual = nn.Sequential(
                nn.Linear(self.past_len, residual_hidden),
                nn.Tanh(),
                nn.Linear(residual_hidden, output_window),
            )
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        self._last_attention: torch.Tensor | None = None
        if levels > 0 and (latent_states or regimes):
            raise ValueError("bands are not combined with latent/regimes")
        if latent_states and regimes:
            raise ValueError("latent_states and regimes are separate tests")
        self.own_penalty = own_penalty
        # (i, j): 1 where sender j is output i itself (own memory).
        own = torch.zeros(n_t, n_nodes)
        own[torch.arange(n_t), torch.tensor(target_idx)] = 1.0
        self.register_buffer("own_mask", own)
        self.latent_states = latent_states
        if latent_states:
            r = latent_states
            self.query_z = nn.Parameter(0.1 * torch.randn(r, h, attention_dim))
            self.gain_z = nn.Parameter(0.01 * torch.randn(r, h, n_nodes))
            self.decoder = nn.Parameter(0.1 * torch.randn(n_t, h, r))
        self.regimes = regimes
        if regimes:
            self.gain = nn.Parameter(
                0.01 * torch.randn(regimes, n_t, h, n_nodes)
            )
            self.register_buffer(
                "regime_idx", torch.tensor(regime_idx, dtype=torch.long)
            )
            self.gate = nn.Linear(len(regime_idx), regimes)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        prior = torch.zeros(n_t, n_nodes)
        for i, j in prior_edges:
            if j < n_nodes:  # o nó do balanço é opcional
                prior[i, j] = 1.0
        self.register_buffer("prior_mask", prior)
        self.prior_weight = prior_weight
        if levels > 0 and not cross_edges:
            raise ValueError("cross_edges=False is not combined with bands")
        self.cross_edges = cross_edges
        self.uniform_attention = uniform_attention

    def _own(self) -> torch.Tensor:
        """`(i, j)` own-edge mask; rebuilt for models saved before it."""
        own = getattr(self, "own_mask", None)
        if own is None:
            own = torch.zeros(len(self.target_idx), self.n_nodes)
            own[torch.arange(len(self.target_idx)), self.target_idx.cpu()] = 1
            own = own.to(self.gain.device)
        return own

    def regime_weights(self, x: torch.Tensor) -> torch.Tensor:
        """`(b, M)` weight of each regime from the on/off state at `t`."""
        last = x[:, self.past_len - 1, self.regime_idx]
        return torch.softmax(self.gate((last > 0.05).float()), dim=-1)  # noqa: PLR2004

    def parts(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # noqa: PLR0914
        """`(b, i, K)` additive parts of the forecast (no bands).

        `ancora` (last value and bias), `setpoint` (known future),
        `propria` (own edge `i -> i` plus the residual) and `grafo`
        (cross edges `j -> i`); their sum is the forecast.
        """
        past = x[:, : self.past_len]
        last = past[:, -1]
        history = past[:, :-1].flip(1) - last[:, None]  # (b, W-1, n)
        attn = self.attention(x)  # (b|1, i, k, j, l)
        self._last_attention = attn.detach()
        summary = torch.einsum("bikjl,blj->bikj", attn, history)
        if getattr(self, "regimes", 0):
            pi = self.regime_weights(x)  # (b, M)
            gain = torch.einsum("bm,mikj->bikj", pi, self.gain)
        else:
            gain = self.gain[None]
        edges = summary * gain  # (b, i, k, j)
        own = self._own()[None, :, None]
        propria = (edges * own).sum(-1)
        if getattr(self, "latent_states", 0):
            scores = torch.einsum("rkd,jld->rkjl", self.query_z, self.key)
            attn_z = torch.softmax(scores * self.scale, dim=-1)
            s_z = torch.einsum("rkjl,blj->brkj", attn_z, history)
            # Filtro equivalente j -> i pelos estados, sem a aresta i -> i.
            grafo = torch.einsum(
                "ikr,rkj,ij,brkj->bik",
                self.decoder,
                self.gain_z,
                1 - self._own(),
                s_z,
            )
        else:
            grafo = (edges * (1 - own)).sum(-1)
        # `getattr`: modelos salvos antes da opção não têm o atributo.
        if not getattr(self, "cross_edges", True):
            grafo = torch.zeros_like(grafo)
        known = (
            x[:, self.past_len :, self.known_idx]
            - last[:, None, self.known_idx]
        )
        setpoint = torch.einsum(
            "ikjm,km,bmj->bik", self.future, self.future_causal, known
        )
        target_past = (
            past[..., self.target_idx] - last[:, None, self.target_idx]
        )
        if self.residual_coeffs is not None:
            propria += self._chebyshev_residual(target_past)
        elif self.residual is not None:
            propria += self.residual(target_past.transpose(1, 2))
        ancora = (self.bias + last[:, self.target_idx, None]).expand_as(
            propria
        )
        return {
            "ancora": ancora,
            "setpoint": setpoint,
            "propria": propria,
            "grafo": grafo,
        }

    def attention(self, x: torch.Tensor | None = None) -> torch.Tensor:
        """`(batch, target, step, sender, lag)` softmax over the lags.

        Without `x` (or without `operating_query`) the batch axis is 1:
        the fixed attention of the trained model.
        """
        if getattr(self, "levels", 0) > 0:
            return self._band_attention(x)
        query = self.query[None]  # (1, i, k, d)
        if self.operating is not None and x is not None:
            known = x[:, self.past_len :, self.known_idx]  # (b, k, n_k)
            shift = self.operating(known)  # (b, k, i * d)
            shift = shift.view(
                x.shape[0], self.output_window, -1, query.shape[-1]
            )
            # Não `+=`: `query` é uma visão do parâmetro.
            query = query + shift.transpose(1, 2)  # noqa: PLR6104
        scores = torch.einsum("bikd,jld->bikjl", query, self.key) * self.scale
        if getattr(self, "uniform_attention", False):
            scores = torch.zeros_like(scores)
        return torch.softmax(scores, dim=-1)

    def _band_attention(self, x: torch.Tensor | None) -> torch.Tensor:
        """`(batch, band, target, step, sender, lag)` per-band softmax."""
        query = self.query[None]  # (1, m, i, k, d)
        if self.operating is not None and x is not None:
            known = x[:, self.past_len :, self.known_idx]  # (b, k, n_k)
            shift = self.operating(known).view(
                x.shape[0], self.output_window, -1, query.shape[-1]
            )
            query = query + shift.transpose(1, 2)[:, None]  # noqa: PLR6104
        scores = torch.einsum("bmikd,mjld->bmikjl", query, self.key)
        return torch.softmax(scores * self.scale, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "levels", 0) == 0:
            return sum(self.parts(x).values()).transpose(1, 2)
        past = x[:, : self.past_len]  # (b, W, n)
        last = past[:, -1]  # (b, n)
        attn = self.attention(x)  # (b|1, [m,] i, k, j, l)
        self._last_attention = attn.detach()
        if getattr(self, "levels", 0) > 0:
            # Bandas do passado centrado no último valor, mais recente
            # primeiro, sem a linha t (atraso 0).
            if getattr(self, "band_diff", "antes") == "componentes":
                # Decompõe a série e tira de cada banda o seu valor em t.
                bands = atrous(past, self.levels)
                history = bands[:, :-1].flip(1) - bands[:, -1:]
            else:
                bands = atrous(past - last[:, None], self.levels)
                history = bands[:, :-1].flip(1)  # (b, W-1, n, m)
            summary = torch.einsum("bmikjl,bljm->bmikj", attn, history)
            message = (summary * self.gain).sum((1, -1))  # (b, i, k)
        else:
            # Lag tau = 1..W-1 relative to the last row, newest first.
            history = past[:, :-1].flip(1) - last[:, None]  # (b, W-1, n)
            summary = torch.einsum("bikjl,blj->bikj", attn, history)
            message = (summary * self.gain).sum(-1)  # (b, i, k)
        known = (
            x[:, self.past_len :, self.known_idx]
            - last[:, None, self.known_idx]
        )
        future = torch.einsum(
            "ikjm,km,bmj->bik", self.future, self.future_causal, known
        )
        out = message + future + self.bias  # (b, i, k)
        target_past = (
            past[..., self.target_idx] - last[:, None, self.target_idx]
        )
        if self.residual_coeffs is not None:
            out += self._chebyshev_residual(target_past)
        elif self.residual is not None:
            out += self.residual(target_past.transpose(1, 2))
        return (out + last[:, self.target_idx, None]).transpose(1, 2)

    def _chebyshev_residual(self, target_past: torch.Tensor) -> torch.Tensor:
        """`(b, i, K)` explicit polynomial of each output's own past."""
        lags = self.residual_coeffs.shape[2]
        z = target_past[:, -lags:].flip(1).clamp(-1, 1)  # (b, l, i)
        terms = [z]
        if self.residual_coeffs.shape[3] > 1:
            terms.append(2 * z * z - 1)
        for _ in range(3, self.residual_coeffs.shape[3] + 1):
            terms.append(2 * z * terms[-1] - terms[-2])
        basis = torch.stack(terms, dim=-1)  # (b, l, i, d)
        return torch.einsum("blid,ikld->bik", basis, self.residual_coeffs)

    @torch.no_grad()
    def kernel(self) -> torch.Tensor:
        """`(target, step, sender, lag)` explicit filter `g * a` per edge.

        Only an equation when `operating_query=False`; otherwise it is the
        kernel at the mean operating point (zero query shift).
        """
        return self.attention()[0] * self.gain[..., None]

    def group_l1(self, alpha: float = 0.5) -> torch.Tensor:
        """Sparse gains: single (edge, step) terms and whole edges."""
        per_term = self.gain.abs().sum() + self.future.abs().sum()
        # Um grupo por aresta (i, j): todos os passos e bandas.
        steps = (0, 2) if getattr(self, "levels", 0) > 0 else (1,)
        if getattr(self, "regimes", 0):
            steps = (0, 2)  # regimes and steps
        edge_norm = self.gain.pow(2).sum(dim=steps).sqrt()  # (i, j)
        if getattr(self, "latent_states", 0):
            # Arestas cruzadas pelo filtro equivalente sum_r C g.
            equiv = torch.einsum("ikr,rkj->ikj", self.decoder, self.gain_z)
            per_term += equiv.abs().sum()
            cross = equiv.pow(2).sum(dim=1).sqrt() * (1 - self.own_mask)
            edge_norm = edge_norm * self.own_mask + cross
        per_edge = edge_norm.sum()
        penalty = alpha * per_term + (1 - alpha) * per_edge
        prior_w = getattr(self, "prior_weight", 0.0)
        if prior_w:
            outside = (1 - self.prior_mask) * (1 - self.own_mask)
            penalty += prior_w * (edge_norm * outside).sum()
        own_w = getattr(self, "own_penalty", 0.0)
        if own_w and self.residual_coeffs is not None:
            penalty += own_w * self.residual_coeffs.abs().sum()
        return penalty
