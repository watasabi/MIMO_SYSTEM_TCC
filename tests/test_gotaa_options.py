"""Opções do GOTAA no `GOTASAttention`: memória própria, latente, regimes
e prior físico."""

import pytest
import torch

from mimo_sys.architectures import GOTASAttention

N_NODES, WINDOW, H = 8, 60, 12
TARGETS = [4, 5, 6]
CHEB = {
    "residual_kind": "chebyshev",
    "residual_lags": 24,
    "residual_degree": 3,
}


def make(**kwargs: object) -> GOTASAttention:
    torch.manual_seed(0)
    return GOTASAttention(N_NODES, WINDOW, H, TARGETS, **CHEB, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"own_penalty": 1.0},
        {"latent_states": 2},
        {"regimes": 3},
        {"prior_edges": ((0, 0), (1, 3)), "prior_weight": 2.0},
    ],
)
def test_parts_add_up_and_train(kwargs: dict) -> None:
    model = make(**kwargs)
    x = torch.rand(4, WINDOW, N_NODES)
    out = model(x)
    assert out.shape == (4, H, len(TARGETS))
    parts = model.parts(x)
    total = sum(parts.values()).transpose(1, 2)
    torch.testing.assert_close(total, out)
    loss = out.pow(2).mean() + model.group_l1()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.key.grad is not None


def test_options_off_match_plain_model() -> None:
    x = torch.rand(3, WINDOW, N_NODES)
    plain = make()
    off = make(own_penalty=0.0, latent_states=0, regimes=0)
    torch.testing.assert_close(plain(x), off(x))


def test_latent_graph_ignores_own_memory() -> None:
    model = make(latent_states=2)
    x = torch.rand(2, WINDOW, N_NODES)
    x2 = x.clone()
    # Mexe só no passado da saída 0 (nó 4): o grafo da saída 0 não muda.
    x2[:, : WINDOW - H - 1, 4] += 0.3
    g1 = model.parts(x)["grafo"][:, 0]
    g2 = model.parts(x2)["grafo"][:, 0]
    torch.testing.assert_close(g1, g2)


def test_regime_weights_sum_to_one() -> None:
    model = make(regimes=2)
    x = torch.rand(5, WINDOW, N_NODES)
    pi = model.regime_weights(x)
    assert pi.shape == (5, 2)
    torch.testing.assert_close(pi.sum(-1), torch.ones(5))


def test_penalties_grow_with_their_weights() -> None:
    base = make()
    with torch.no_grad():
        base.residual_coeffs.fill_(0.1)
    own = make(own_penalty=1.0)
    with torch.no_grad():
        own.residual_coeffs.fill_(0.1)
    assert own.group_l1() > base.group_l1()
    prior = make(prior_edges=(), prior_weight=1.0)
    assert prior.group_l1() > make().group_l1()


def test_bands_and_latent_are_exclusive() -> None:
    with pytest.raises(ValueError, match="bands"):
        make(levels=2, latent_states=2)


def test_ablation_without_cross_edges() -> None:
    model = make(cross_edges=False)
    x = torch.rand(4, WINDOW, N_NODES)
    assert not model.parts(x)["grafo"].any()


def test_ablation_uniform_attention() -> None:
    attn = make(uniform_attention=True).attention()
    torch.testing.assert_close(
        attn, torch.full_like(attn, 1 / (WINDOW - H - 1))
    )
