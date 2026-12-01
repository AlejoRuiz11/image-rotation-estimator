# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""UI tests: pure helpers and the Streamlit app via AppTest (no browser, no network)."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("streamlit")

from rotest.bayes import BayesFit
from rotest.cli import main
from rotest.geometry import to_matrix
from rotest.ui import (
    MAX_DRAWN_MATCHES,
    STAGE_LABELS,
    STAGES,
    VIEW_MAX_SIDE,
    Views,
    blend,
    build_views,
    checkerboard_view,
    comparison_rows,
    diagnostics_text,
    draw_matches,
    histogram_figure,
    methods_available,
    overall_fraction,
    point_estimate_text,
    read_outputs,
    residual_figure,
    run_pipeline,
    select_matches,
    shrink_view,
    sign_test,
    split_view,
    uncertainty_caption,
)
from rotest.uncertainty import ci95_from_angles


def _pair(tmp_path: Path, rotate_deg: float = 10.0) -> tuple[Path, Path]:
    rng = np.random.default_rng(3)
    size = 500
    ref = np.full((size, size), 128, np.uint8)
    for _ in range(300):
        c = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.circle(ref, c, int(rng.integers(3, 15)), int(rng.integers(0, 256)), -1)
    ref = cv2.GaussianBlur(ref, (3, 3), 0)
    rot = cv2.getRotationMatrix2D((size / 2, size / 2), rotate_deg, 1.0)
    mov = cv2.warpAffine(ref, rot, (size, size), borderValue=128)
    ref_path, mov_path = tmp_path / "ref.png", tmp_path / f"mov{rotate_deg}.png"
    cv2.imwrite(str(ref_path), ref)
    cv2.imwrite(str(mov_path), mov)
    return mov_path, ref_path


def test_overall_fraction_by_hand() -> None:
    assert overall_fraction("load", 0.0) == 0.0
    assert overall_fraction("report", 1.0) == 1.0
    assert overall_fraction("match", 0.5) == pytest.approx(3.5 / 10)
    assert set(STAGES) == set(STAGE_LABELS) and len(STAGES) == 10
    assert STAGE_LABELS["spatial"] == "Checking spatial consistency"


def test_run_pipeline_matches_cli_and_orders_events(tmp_path: Path) -> None:
    mov, ref = _pair(tmp_path)
    events: list[tuple[str, float]] = []
    out_ui, out_cli = tmp_path / "ui", tmp_path / "cli"
    run = run_pipeline(mov, ref, out_ui, work_size=512, progress=lambda s, f: events.append((s, f)))
    assert main(["compare", str(mov), str(ref), "--work-size", "512", "--out", str(out_cli)]) == 0
    for name in ("results.json", "overlay.png", "checkerboard.png", "summary.md"):
        assert (out_ui / name).is_file()
    assert json.loads((out_ui / "results.json").read_text()) == json.loads(
        (out_cli / "results.json").read_text()
    )
    order = [STAGES.index(s) for s, _ in events]
    assert order == sorted(order)
    assert events[0] == ("load", 0.0) and events[-1] == ("report", 1.0)
    assert {s for s, _ in events} == set(STAGES) - {"bayes"}  # the posterior only runs on request
    assert run.uncertainty > 0


def _rotate_cw(img: np.ndarray, deg: float) -> np.ndarray:
    """Rotate about the image center with the project convention (clockwise positive)."""
    c = (img.shape[0] - 1) / 2
    rot = to_matrix(deg, 1.0, 0.0, 0.0)
    tx = c - (rot[0, 0] * c + rot[0, 1] * c)
    ty = c - (rot[1, 0] * c + rot[1, 1] * c)
    return cv2.warpAffine(img, to_matrix(deg, 1.0, tx, ty), img.shape[::-1], borderValue=128)


def test_synthetic_sign_test_passes_and_inverted_fails(tmp_path: Path) -> None:
    mov_path, ref_path = _pair(tmp_path, 0.0)
    ref = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
    # mov = ref rotated +10 (clockwise); test image = mov rotated 10 deg counter-clockwise.
    mov = _rotate_cw(ref, 10.0)
    rotated = _rotate_cw(mov, -10.0)
    mov_path, rot_path = tmp_path / "m.png", tmp_path / "r.png"
    cv2.imwrite(str(mov_path), mov)
    cv2.imwrite(str(rot_path), rotated)
    base = run_pipeline(mov_path, ref_path, work_size=512)
    rot = run_pipeline(rot_path, ref_path, work_size=512)
    assert not (tmp_path / "results.json").exists()  # out_dir=None writes nothing
    args = (base.result.angle_cw_deg, rot.result.angle_cw_deg)
    u = (base.uncertainty, rot.uncertainty)
    good = sign_test(*args, 10.0, *u)
    assert good.difference_deg == pytest.approx(10.0, abs=0.5)
    assert good.passed
    assert not sign_test(*args, -10.0, *u).passed


def test_sign_test_numbers_by_hand() -> None:
    s = sign_test(0.1766, 10.0663, 10.0, 0.0423, 0.0436)
    assert s.passed and s.tolerance_deg == 0.2 and s.tolerance_source == "floor"
    assert s.difference_deg == pytest.approx(9.8897)
    s = sign_test(0.0, 10.0, 10.0, 0.15, 0.10)
    assert s.tolerance_deg == pytest.approx(0.25) and s.tolerance_source == "U1 + U2"
    assert not sign_test(0.0, 10.5, 10.0, 0.05, 0.05).passed
    wrapped = sign_test(175.0, -175.0, 10.0, 0.0, 0.0)
    assert wrapped.difference_deg == pytest.approx(10.0) and wrapped.passed


def test_app_loads_with_uploaders_and_button() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).parents[1] / "src" / "rotest" / "ui.py"))
    at.run(timeout=30)
    assert not at.exception
    assert [b.label for b in at.button] == ["Run"]
    assert at.number_input[0].label == "Expected angle change (deg)"
    assert at.number_input[0].value == 10.0


def _views_run(tmp_path: Path, work_size: int = 512):
    mov, ref = _pair(tmp_path)
    run = run_pipeline(mov, ref, None, work_size=work_size)
    return run, build_views(run)


def test_shrink_view_limits_longest_side() -> None:
    big = np.zeros((900, 2000), np.uint8)
    small, factor = shrink_view(big, 1600)
    assert max(small.shape) == 1600 and factor == pytest.approx(0.8)
    same, one = shrink_view(np.zeros((10, 20), np.uint8))
    assert same.shape == (10, 20) and one == 1.0


def test_select_matches_caps_and_is_deterministic() -> None:
    idx = select_matches(1000)
    assert len(idx) == MAX_DRAWN_MATCHES == 300
    assert np.array_equal(idx, select_matches(1000))
    assert np.array_equal(select_matches(50), np.arange(50))


def test_draw_matches_size_within_view_limit(tmp_path: Path) -> None:
    run, views = _views_run(tmp_path)
    canvas = draw_matches(views, run.result)
    assert canvas.ndim == 3 and max(canvas.shape[:2]) <= VIEW_MAX_SIDE
    big = Views(
        np.zeros((1600, 1600), np.uint8), np.zeros((1600, 1600), np.uint8),
        np.zeros((1600, 1600), np.uint8), 1.0, 1.0,
    )  # fmt: skip
    assert max(draw_matches(big, run.result).shape[:2]) <= VIEW_MAX_SIDE


def test_blend_and_split_ends_equal_the_images() -> None:
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    aligned = rng.integers(0, 256, (40, 60), dtype=np.uint8)
    assert np.array_equal(blend(ref, aligned, 0.0), ref)
    assert np.array_equal(blend(ref, aligned, 1.0), aligned)
    assert np.array_equal(split_view(ref, aligned, 1.0), ref)
    assert np.array_equal(split_view(ref, aligned, 0.0), aligned)
    half = split_view(ref, aligned, 0.5)
    assert np.array_equal(half[:, :30], ref[:, :30]) and np.array_equal(half[:, 30:], aligned[:, 30:])


def test_views_and_figures(tmp_path: Path) -> None:
    run, views = _views_run(tmp_path)
    assert views.aligned.shape == views.reference.shape
    assert checkerboard_view(views).shape == views.reference.shape
    assert run.boot_angles.shape == (1000,)
    assert histogram_figure(run.boot_angles, run.ci, run.result.angle_cw_deg).axes
    assert residual_figure(views, run.result).axes


def test_read_outputs_returns_the_four_files(tmp_path: Path) -> None:
    mov, ref = _pair(tmp_path)
    run_pipeline(mov, ref, tmp_path / "out", work_size=512)
    assert set(read_outputs(tmp_path / "out")) == {
        "results.json", "summary.md", "overlay.png", "checkerboard.png"
    }  # fmt: skip


def _fit(angles: np.ndarray) -> BayesFit:
    return BayesFit(
        angles=angles, angle_median_deg=10.02, angle_mean_deg=10.01, ci95=(9.9, 10.14),
        nu=4.0, sigma_px=0.5, r_hat_max=1.002, ess_bulk_min=800.0, ess_tail_min=600.0,
        divergences=0, chains=2, draws=500, tune=500,
        scale_median=1.0, scale_ci95=(0.99, 1.01), translation_px_median=(2.0, -1.0),
        translation_px_ci95=((1.5, 2.5), (-1.5, -0.5)),
        matrix_work=np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]),
    )  # fmt: skip


def test_methods_available_without_pymc_offers_only_bootstrap(monkeypatch) -> None:
    monkeypatch.setattr("rotest.ui.bayes_available", lambda: False)
    assert methods_available() == ("bootstrap",)
    monkeypatch.setattr("rotest.ui.bayes_available", lambda: True)
    assert methods_available() == ("bootstrap", "bayes", "both")


def test_run_pipeline_default_is_bootstrap_only(tmp_path: Path) -> None:
    mov, ref = _pair(tmp_path)
    run = run_pipeline(mov, ref, None, work_size=512)
    assert run.method == "bootstrap" and run.bayes is None and run.boot_angles is not None
    assert run.ci == ci95_from_angles(run.boot_angles)
    assert [r["Method"] for r in comparison_rows(run)] == ["Least squares + bootstrap"]
    with pytest.raises(ValueError, match="unknown method"):
        run_pipeline(mov, ref, None, work_size=512, method="nope")


def test_comparison_rows_and_overlaid_histogram_by_hand(tmp_path: Path) -> None:
    mov, ref = _pair(tmp_path)
    run = run_pipeline(mov, ref, None, work_size=512)
    fit = _fit(np.random.default_rng(0).normal(10.02, 0.05, 200))
    both = replace(run, method="both", bayes=fit)
    rows = comparison_rows(both)
    assert [r["Method"] for r in rows] == ["Least squares + bootstrap", "Bayesian (posterior median)"]
    assert rows[1]["Angle (deg)"] == "10.020"
    assert rows[1]["95% interval (deg)"] == "9.900 to 10.140"
    assert rows[1]["Half-width (deg)"] == "0.1200"
    assert rows[1]["Scale"] == "1.0000 [0.9900, 1.0100]"
    assert rows[1]["Translation (px)"] == "2.0, -1.0 [1.5 to 2.5, -1.5 to -0.5]"
    tx, ty = run.result.translation_px
    assert rows[0]["Scale"] == f"{run.result.scale:.4f}"
    assert rows[0]["Translation (px)"] == f"{tx:.1f}, {ty:.1f}"
    assert point_estimate_text(both) == "Point estimate: least squares"
    assert "bootstrap half-width" in uncertainty_caption(both)
    only = replace(run, method="bayes", bayes=fit, boot_angles=None, ci=fit.ci95)
    assert [r["Method"] for r in comparison_rows(only)] == ["Bayesian (posterior median)"]
    assert point_estimate_text(only) == "Point estimate: Bayesian posterior median"
    assert "credible half-width" in uncertainty_caption(only)
    assert "R-hat 1.002" in diagnostics_text(fit) and "ESS 600" in diagnostics_text(fit)
    fig = histogram_figure(run.boot_angles, run.ci, run.result.angle_cw_deg, fit)
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert "bootstrap" in labels and "posterior" in labels
    assert histogram_figure(None, fit.ci95, 10.02, fit).axes


def test_run_pipeline_uses_posterior_median_only_with_bayes(tmp_path: Path, monkeypatch) -> None:
    mov, ref = _pair(tmp_path)
    seen: dict[str, float] = {}

    def fake_fit(result, progress=None, reference_scale_factor=1.0):
        seen["factor"] = reference_scale_factor
        return _fit(np.random.default_rng(0).normal(10.02, 0.05, 200))

    monkeypatch.setattr("rotest.ui.fit_bayes", fake_fit)
    only = run_pipeline(mov, ref, None, work_size=250, method="bayes")
    assert only.result.angle_cw_deg == 10.02
    assert only.result.scale == 1.0
    assert only.result.translation_px == (2.0, -1.0)
    assert only.boot_angles is None and only.ci == (9.9, 10.14)
    assert seen["factor"] == pytest.approx(0.5)
    both = run_pipeline(mov, ref, None, work_size=250, method="both")
    assert both.result.angle_cw_deg != 10.02
    assert both.bayes is not None and both.boot_angles is not None


@pytest.mark.bayes
def test_run_pipeline_both_matches_cli_and_orders_events(tmp_path: Path) -> None:
    pytest.importorskip("pymc")
    mov, ref = _pair(tmp_path)
    events: list[str] = []
    out_ui, out_cli = tmp_path / "ui", tmp_path / "cli"
    run = run_pipeline(
        mov, ref, out_ui, work_size=512, method="both", progress=lambda s, f: events.append(s)
    )
    assert main(
        ["compare", str(mov), str(ref), "--work-size", "512", "--method", "both", "--out", str(out_cli)]
    ) == 0  # fmt: skip
    assert json.loads((out_ui / "results.json").read_text()) == json.loads(
        (out_cli / "results.json").read_text()
    )
    order = [STAGES.index(s) for s in events]
    assert order == sorted(order) and set(events) == set(STAGES)
    assert run.bayes is not None and run.boot_angles is not None
