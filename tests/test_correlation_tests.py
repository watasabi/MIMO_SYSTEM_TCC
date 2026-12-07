"""Porte do `crossco.m` e do `xcorrel.m` e testes de Billings."""

import numpy as np

from mimo_sys.training.correlation_tests import (
    billings_voon,
    confidence,
    crossco,
    xcorrel,
)


def matlab_crossco(v: np.ndarray, w: np.ndarray, maxlag: int) -> np.ndarray:
    """Transcrição literal, laço a laço, do `crossco.m`."""
    v, w = v - v.mean(), w - w.mean()
    norm = np.sqrt(np.sum(v * v) * np.sum(w * w))
    n = len(v)
    pos = [np.sum(v[: n - k] * w[k:]) / norm for k in range(maxlag + 1)]
    neg = [np.sum(w[: n - k] * v[k:]) / norm for k in range(1, maxlag + 1)]
    return np.array(neg[::-1] + pos)


def test_matches_matlab() -> None:
    v, w = np.random.default_rng(0).random((2, 200))
    np.testing.assert_allclose(crossco(v, w), matlab_crossco(v, w, 25))


def test_lag_sign() -> None:
    v = np.random.default_rng(1).standard_normal(500)
    w = np.roll(v, 3)  # w(t) = v(t - 3): v vem antes
    assert np.argmax(crossco(v, w, 10)) - 10 == 3  # noqa: PLR2004


def test_detects_nonlinear_term_missed_by_linear_test() -> None:
    rng = np.random.default_rng(2)
    u = rng.standard_normal(5000)
    e = 0.2 * rng.standard_normal(5000) + np.roll(u, 2) ** 2
    tests = billings_voon(e, u, 10)
    band = confidence(e)
    assert np.abs(tests["ue"][1]).max() < 3 * band
    lags, r = tests["u²'e"]
    assert lags[np.argmax(np.abs(r))] == 2  # noqa: PLR2004


def test_nan_samples_are_ignored() -> None:
    e, u, y = np.random.default_rng(3).random((3, 300))
    e[50:80] = np.nan
    assert all(np.isfinite(r).all() for r in xcorrel(e, u, y).values())
