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
    _draw_similarity,
    _normalise,
    bayes_warnings,
    fit_bayes,
    point_result,
)
from rotest.geometry import from_matrix, to_matrix
from rotest.register import Result, fit_similarity, inlier_residuals, register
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
        "scale_median": 1.1,
        "scale_ci95": (1.09, 1.11),
        "translation_px_median": (30.0, -20.0),
        "translation_px_ci95": ((29.0, 31.0), (-21.0, -19.0)),
        "matrix_work": to_matrix(0.0, 1.1, 30.0, -20.0),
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


def test_draw_similarity_recovers_known_transform() -> None:
    rng = np.random.default_rng(5)
    src = rng.uniform(0, 800, size=(50, 2))
    m = to_matrix(31.0, 0.9, 40.0, -25.0)
    dst = src @ m[:, :2].T + m[:, 2]
    _, r_s = _normalise(src)
    _, r_d = _normalise(dst)
    # Exact parameters of the normalised model for this similarity.
    k = 0.9 * r_s / r_d
    a, b = k * np.cos(np.radians(31.0)), k * np.sin(np.radians(31.0))
    t = (src.mean(axis=0) @ m[:, :2].T + m[:, 2] - dst.mean(axis=0)) / r_d
    theta, scale_w, trans = _draw_similarity(
        np.array([a]), np.array([b]), np.array([t[0]]), np.array([t[1]]), src, dst
    )
    assert theta[0] == pytest.approx(31.0, abs=1e-9)
    assert scale_w[0] == pytest.approx(0.9, abs=1e-9)
    assert trans[0] == pytest.approx([40.0, -25.0], abs=1e-9)
    np.testing.assert_allclose(to_matrix(theta[0], scale_w[0], *trans[0]), m, atol=1e-9)


def test_point_result_replaces_estimate_only() -> None:
    res = _make_result(20.0, noise=0.5)
    matrix = to_matrix(21.0, 1.2, 33.0, -18.0)
    fit = _fake_fit(
        angle_median_deg=21.0,
        scale_median=1.2,
        translation_px_median=(33.0, -18.0),
        matrix_work=matrix,
    )
    out = point_result(res, fit)
    assert (out.angle_cw_deg, out.scale, out.translation_px) == (21.0, 1.2, (33.0, -18.0))
    np.testing.assert_array_equal(out.matrix_work, matrix)
    rms = float(np.sqrt(np.mean(inlier_residuals(out) ** 2)))
    assert out.residual_rms_px == pytest.approx(rms)
    assert rms != res.residual_rms_px
    assert (out.inliers, out.matches) == (res.inliers, res.matches)
    assert out.src_pts is res.src_pts and out.dst_pts is res.dst_pts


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


@pytest.mark.bayes
def test_point_estimate_matches_least_squares_on_clean_pair() -> None:
    pytest.importorskip("pymc")
    from synthetic import make_pair

    mov, ref, _ = make_pair(23.0, 1.2, size=900)
    res = register(mov, ref)
    fit = fit_bayes(res, **FAST)
    assert fit.angle_median_deg == pytest.approx(res.angle_cw_deg, abs=0.02)
    assert fit.scale_median == pytest.approx(res.scale, rel=0.001)
    assert fit.translation_px_median == pytest.approx(res.translation_px, abs=0.5)
    assert fit.scale_ci95[0] <= fit.scale_median <= fit.scale_ci95[1]
    for med, (lo, hi) in zip(fit.translation_px_median, fit.translation_px_ci95, strict=True):
        assert lo <= med <= hi
    assert fit.matrix_work.shape == (2, 3)


@pytest.mark.bayes
def test_reference_scale_factor_only_scales_translation() -> None:
    pytest.importorskip("pymc")
    res = _make_result(37.0)
    one = fit_bayes(res, seed=3, **FAST)
    half = fit_bayes(res, seed=3, reference_scale_factor=0.5, **FAST)
    np.testing.assert_array_equal(one.angles, half.angles)
    assert half.scale_median == one.scale_median
    assert half.translation_px_median == pytest.approx(
        tuple(2 * v for v in one.translation_px_median), rel=1e-12
    )
    np.testing.assert_array_equal(one.matrix_work, half.matrix_work)


@pytest.mark.bayes
def test_median_normalised_to_half_open_range() -> None:
    pytest.importorskip("pymc")
    res = _make_result(-179.0, noise=0.5)
    shifted = Result(
        res.angle_cw_deg + 360.0, res.scale, res.translation_px, res.inliers, res.matches,
        res.residual_rms_px, res.matrix_work, res.src_pts, res.dst_pts,
    )  # fmt: skip
    fit = fit_bayes(shifted, **FAST)
    assert -180.0 < fit.angle_median_deg <= 180.0
    assert fit.ci95[0] <= fit.angle_median_deg <= fit.ci95[1]
