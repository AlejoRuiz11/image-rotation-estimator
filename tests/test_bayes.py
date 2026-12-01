# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Bayesian estimator tests on synthetic point sets (no images, fixed seeds)."""

import importlib.util

import numpy as np
import pytest

from rotest import bayes
from rotest.bayes import (
    BayesDiagnosticsError,
    BayesFit,
    BayesUnavailableError,
    bayes_warnings,
    fit_bayes,
)
from rotest.geometry import from_matrix, to_matrix
from rotest.register import Result, fit_similarity
from rotest.uncertainty import angle_ci95

FAST = {"chains": 2, "draws": 300, "tune": 300}


def _make_result(
    true_angle: float, noise: float = 0.5, outliers: float = 0.0, seed: int = 1, n: int = 200
) -> Result:
    rng = np.random.default_rng(seed)
    src = rng.uniform(0, 1000, size=(n, 2))
    m_true = to_matrix(true_angle, 1.1, 30.0, -20.0)
    dst = src @ m_true[:, :2].T + m_true[:, 2] + rng.normal(0, noise, size=(n, 2))
    k = int(outliers * n)
    if k:
        radius = 3.0 * np.sqrt(rng.uniform(0, 1, size=k))  # uniform in a disc of 3 px
        phi = rng.uniform(0, 2 * np.pi, size=k)
        dst[:k] += np.stack([radius * np.cos(phi), radius * np.sin(phi)], axis=1)
    m = fit_similarity(src, dst)
    angle, scale, tx, ty = from_matrix(m)
    return Result(angle, scale, (tx, ty), n, n, noise, m, src, dst)


def _fake_fit(**overrides: float) -> BayesFit:
    values: dict = {
        "angles": np.zeros(8),
        "angle_median_deg": 0.0,
        "angle_mean_deg": 0.0,
        "ci95": (-1.0, 1.0),
        "nu": 20.0,
        "sigma_px": 0.5,
        "r_hat_max": 1.0,
        "ess_bulk_min": 900.0,
        "ess_tail_min": 900.0,
        "divergences": 0,
        "chains": 4,
        "draws": 1000,
        "tune": 1000,
    }
    values.update(overrides)
    return BayesFit(**values)


# --- fast tests (no PyMC) ---


def test_warnings_healthy_fit_is_empty() -> None:
    assert bayes_warnings(_fake_fit()) == []


def test_warnings_exact_texts_and_order() -> None:
    fit = _fake_fit(r_hat_max=1.0234, ess_bulk_min=250.0, ess_tail_min=399.0, divergences=3)
    assert bayes_warnings(fit) == [
        "bayes: max R-hat 1.023 > 1.01; chains may not have converged",
        "bayes: min ESS 250 < 400; interval may be imprecise",
        "bayes: 3 divergent transitions; posterior may be biased",
    ]


def test_fit_bayes_without_pymc_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "pymc" else real_find_spec(name, *a)
    )
    assert not bayes.bayes_available()
    with pytest.raises(BayesUnavailableError, match=r"uv sync --all-extras \(or: pip install 'rotest\[bayes\]'\)"):
        fit_bayes(_make_result(10.0))


# --- PyMC tests ---


@pytest.mark.bayes
def test_credible_interval_contains_truth_and_matches_bootstrap_width() -> None:
    pytest.importorskip("pymc")
    res = _make_result(37.0)
    fit = fit_bayes(res, **FAST)
    boot_lo, boot_hi = angle_ci95(res)
    assert fit.ci95[0] <= 37.0 <= fit.ci95[1]
    ratio = (fit.ci95[1] - fit.ci95[0]) / (boot_hi - boot_lo)
    assert 0.5 <= ratio <= 2.0
    assert fit.nu > 8
    assert len(fit.angles) == 2 * 300
    assert fit.ci95[0] <= fit.angle_median_deg <= fit.ci95[1]


@pytest.mark.bayes
def test_outliers_make_tails_heavy() -> None:
    pytest.importorskip("pymc")
    fit = fit_bayes(_make_result(37.0, outliers=0.2), **FAST)
    assert fit.ci95[0] <= 37.0 <= fit.ci95[1]
    assert fit.nu < 10


@pytest.mark.bayes
def test_interval_near_180_is_contiguous() -> None:
    pytest.importorskip("pymc")
    fit = fit_bayes(_make_result(179.9, noise=5.0), **FAST)
    low, high = fit.ci95
    assert low <= high
    assert low <= fit.angle_median_deg <= high
    assert high - low < 20.0  # not a ~360 deg interval from the seam


@pytest.mark.bayes
def test_same_seed_is_deterministic_and_other_seed_differs() -> None:
    pytest.importorskip("pymc")
    res = _make_result(37.0)
    first = fit_bayes(res, seed=3, **FAST)
    again = fit_bayes(res, seed=3, **FAST)
    other = fit_bayes(res, seed=4, **FAST)
    np.testing.assert_array_equal(first.angles, again.angles)
    assert not np.array_equal(first.angles, other.angles)


@pytest.mark.bayes
def test_different_sizes_reuse_cached_model() -> None:
    pytest.importorskip("pymc")
    small = fit_bayes(_make_result(20.0, n=60), **FAST)
    large = fit_bayes(_make_result(20.0, n=250), **FAST)
    assert small.ci95[0] <= 20.0 <= small.ci95[1]
    assert large.ci95[0] <= 20.0 <= large.ci95[1]


@pytest.mark.bayes
def test_progress_and_silence(capfd: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("pymc")
    events: list[tuple[str, float]] = []
    fit_bayes(_make_result(10.0), progress=lambda s, f: events.append((s, f)), **FAST)
    assert events == [("bayes", 0.0), ("bayes", 1.0)]
    out, err = capfd.readouterr()
    assert out == "" and err == ""


@pytest.mark.bayes
def test_one_chain_is_rejected() -> None:
    pytest.importorskip("pymc")
    with pytest.raises(ValueError, match="2 chains"):
        fit_bayes(_make_result(10.0), chains=1, draws=50, tune=50)


@pytest.mark.bayes
def test_short_run_warns_about_ess(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pymc")
    real = bayes._diagnostics
    # Such a short run also has a huge R-hat; keep the real ESS but neutralise R-hat.
    monkeypatch.setattr(bayes, "_diagnostics", lambda idata: (1.0, *real(idata)[1:]))
    fit = fit_bayes(_make_result(10.0), chains=2, draws=20, tune=20)
    assert any("min ESS" in w for w in bayes_warnings(fit))


@pytest.mark.bayes
def test_rhat_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pymc")
    res = _make_result(10.0)
    monkeypatch.setattr(bayes, "_diagnostics", lambda idata: (1.2, 900.0, 900.0, 0))
    with pytest.raises(BayesDiagnosticsError):
        fit_bayes(res, **FAST)
    monkeypatch.setattr(bayes, "_diagnostics", lambda idata: (1.05, 900.0, 900.0, 0))
    fit = fit_bayes(res, **FAST)
    assert any("R-hat 1.050" in w for w in bayes_warnings(fit))
