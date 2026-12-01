# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""CLI tests with synthetic images written to tmp_path (no network)."""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from rotest.bayes import INSTALL_HINT, BayesFit
from rotest.cli import main
from rotest.geometry import to_matrix
from rotest.register import Result


def _textured(seed: int = 3, size: int = 600) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 128, np.uint8)
    for _ in range(400):
        center = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.circle(img, center, int(rng.integers(3, 15)), int(rng.integers(0, 256)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    ref = _textured()
    size = ref.shape[0]
    rot = cv2.getRotationMatrix2D((size / 2, size / 2), 10, 1.0)
    moving = cv2.warpAffine(ref, rot, (size, size), borderValue=128)
    ref_path, mov_path = tmp_path / "ref.png", tmp_path / "mov.png"
    cv2.imwrite(str(ref_path), ref)
    cv2.imwrite(str(mov_path), moving)
    return mov_path, ref_path


def test_compare_writes_all_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mov, ref = _write_pair(tmp_path)
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.full((600, 600), 255, np.uint8))
    out = tmp_path / "out"
    code = main(["compare", str(mov), str(ref), "--mask-reference", str(mask), "--out", str(out)])
    assert code == 0
    for name in ("results.json", "overlay.png", "checkerboard.png", "summary.md"):
        assert (out / name).is_file()
    assert "angle:" in capsys.readouterr().out


def test_featureless_images_exit_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    flat = tmp_path / "flat.png"
    cv2.imwrite(str(flat), np.full((200, 200), 100, np.uint8))
    code = main(["compare", str(flat), str(flat), "--out", str(tmp_path / "out")])
    assert code != 0
    assert "error:" in capsys.readouterr().err


def test_missing_file_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["compare", str(tmp_path / "nope.png"), str(tmp_path / "nope2.png")])
    assert code != 0
    assert "cannot read image" in capsys.readouterr().err


def test_help_mentions_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--mask-reference" in out and "--out" in out


def test_compare_output_format_and_json_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Safety net: stdout format and results.json keys are a contract."""
    mov, ref = _write_pair(tmp_path)
    out = tmp_path / "out"
    code = main(
        [
            "compare", str(mov), str(ref),
            "--mask-moving", str(_write_mask(tmp_path)),
            "--work-size", "512",
            "--out", str(out),
        ]
    )
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    num = r"-?\d+\.\d+"
    assert re.fullmatch(
        rf"angle: {num} deg clockwise \(95% CI {num} to {num}\), scale: {num}", lines[0]
    )
    assert re.fullmatch(
        rf"angle uncertainty: \+-{num} deg \(bootstrap {num} \+ spatial ({num}|n/a)\)", lines[1]
    )
    assert lines[-1] == f"outputs written to {out}"
    for name in ("results.json", "overlay.png", "checkerboard.png", "summary.md"):
        assert (out / name).is_file()
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(data) == {
        "schema_version", "angle_cw_deg", "angle_ci95", "scale", "translation_px",
        "inliers", "matches", "residual_rms_px", "warnings",
        "angle_uncertainty_deg", "spatial_check", "interval_method", "point_estimate_method",
        "bayes",
    }
    assert data["schema_version"] == 3
    assert data["interval_method"] == "bootstrap"
    assert data["point_estimate_method"] == "least_squares"
    assert data["bayes"] is None


def _write_mask(tmp_path: Path) -> Path:
    path = tmp_path / "mask_mov.png"
    cv2.imwrite(str(path), np.full((600, 600), 255, np.uint8))
    return path


def test_threads_zero_exits_2(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["compare", "a.png", "b.png", "--threads", "0"])
    assert exc.value.code == 2
    assert "--threads" in capsys.readouterr().err


def test_set_threads_validates_and_default_is_half_of_cores() -> None:
    import os

    import cv2

    from rotest.register import default_threads, set_threads

    assert default_threads() == max(1, (os.cpu_count() or 2) // 2)
    before = cv2.getNumThreads()
    try:
        with pytest.raises(ValueError):
            set_threads(0)
        set_threads(2)
        assert cv2.getNumThreads() == 2
    finally:
        cv2.setNumThreads(before)


def test_angle_identical_across_thread_counts() -> None:
    import cv2

    from rotest.register import register, set_threads
    from synthetic import make_pair

    mov, ref, _ = make_pair(12.0, 1.0)
    before = cv2.getNumThreads()
    try:
        angles = []
        for n in (1, 2, 4):
            set_threads(n)
            angles.append(register(mov, ref).angle_cw_deg)
    finally:
        cv2.setNumThreads(before)
    assert angles[1] == pytest.approx(angles[0], abs=1e-9)
    assert angles[2] == pytest.approx(angles[0], abs=1e-9)


def test_ui_without_extra_fails_with_clear_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert main(["ui"]) == 1
    assert capsys.readouterr().err.strip() == (
        "error: the UI needs the optional 'ui' extra; install it with: uv sync --extra ui"
    )


def test_ui_launches_streamlit_with_forced_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setattr("subprocess.run", fake_run)
    assert main(["ui", "--port", "8600"]) == 0
    cmd = calls[0]
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert cmd[4].endswith("ui.py")
    flags = cmd[5:]
    for pair in (
        ["--server.address", "localhost"],
        ["--browser.gatherUsageStats", "false"],
        ["--server.maxUploadSize", "2048"],
        ["--server.showEmailPrompt", "false"],
        ["--server.port", "8600"],
    ):
        i = flags.index(pair[0])
        assert flags[i : i + 2] == pair


@pytest.mark.parametrize("method", ["bayes", "both"])
def test_bayes_method_without_extra_fails_cleanly(
    method: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rotest.cli.bayes_available", lambda: False)
    mov, ref = _write_pair(tmp_path)
    out = tmp_path / "out"
    code = main(["compare", str(mov), str(ref), "--method", method, "--out", str(out)])
    assert code == 1
    err = capsys.readouterr().err
    assert err == f"error: --method {method} needs the optional 'bayes' extra; {INSTALL_HINT}\n"
    assert not out.exists()


def test_unknown_method_exits_2(tmp_path: Path) -> None:
    mov, ref = _write_pair(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(mov), str(ref), "--method", "nope"])
    assert exc.value.code == 2


def test_help_shows_method_default(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["compare", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--method" in out and "default: bootstrap" in out
    assert "posterior median and credible interval" in out
    assert "least squares + bootstrap as the main result" in out


@pytest.mark.bayes
def test_method_both_prints_bayes_line_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mov, ref = _write_pair(tmp_path)
    out = tmp_path / "out"
    assert main(["compare", str(mov), str(ref), "--method", "both", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    num = r"-?\d+\.\d+"
    assert re.fullmatch(
        rf"angle uncertainty: \+-{num} deg \(bootstrap {num} \+ spatial ({num}|n/a)\)", lines[1]
    )
    assert re.fullmatch(
        rf"bayes: median {num} deg, 95% credible interval {num} to {num} "
        r"\(r_hat \d+\.\d+, ess \d+, divergences \d+\)",
        lines[2],
    )
    assert lines[-1] == f"outputs written to {out}"
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["interval_method"] == "bootstrap"
    assert data["point_estimate_method"] == "least_squares"
    lo, hi = data["bayes"]["ci95"]
    assert lo <= 10.0 <= hi  # the synthetic pair is rotated 10 deg clockwise


@pytest.mark.bayes
def test_method_bayes_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mov, ref = _write_pair(tmp_path)
    out = tmp_path / "out"
    assert main(["compare", str(mov), str(ref), "--method", "bayes", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "(bayes " in lines[1]
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["interval_method"] == "bayes"
    assert data["point_estimate_method"] == "bayes"
    lo, hi = data["angle_ci95"]
    assert lo <= data["angle_cw_deg"] <= hi
    assert data["angle_cw_deg"] == data["bayes"]["angle_median_deg"]
    assert data["scale"] == data["bayes"]["scale_median"]
    assert data["translation_px"] == data["bayes"]["translation_px_median"]


def _fake_fit(result: Result, reference_scale_factor: float = 1.0, **_: object) -> BayesFit:
    """Posterior stand-in (no PyMC) whose medians differ visibly from the least-squares values."""
    return BayesFit(
        angles=np.array([9.9, 10.0, 10.1]),
        angle_median_deg=result.angle_cw_deg + 0.5,
        angle_mean_deg=result.angle_cw_deg + 0.5,
        ci95=(result.angle_cw_deg, result.angle_cw_deg + 1.0),
        nu=10.0,
        sigma_px=1.0,
        r_hat_max=1.001,
        ess_bulk_min=2000.0,
        ess_tail_min=2000.0,
        divergences=0,
        chains=4,
        draws=1000,
        tune=1000,
        scale_median=result.scale + 0.01,
        scale_ci95=(result.scale, result.scale + 0.02),
        translation_px_median=(1.5, -2.5),
        translation_px_ci95=((1.0, 2.0), (-3.0, -2.0)),
        matrix_work=to_matrix(result.angle_cw_deg + 0.5, result.scale + 0.01, 1.5, -2.5),
    )


def test_method_bayes_reports_posterior_medians(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mov, ref = _write_pair(tmp_path)
    ls_out, bayes_out = tmp_path / "ls", tmp_path / "bayes"
    assert main(["compare", str(mov), str(ref), "--out", str(ls_out)]) == 0
    capsys.readouterr()
    ls = json.loads((ls_out / "results.json").read_text(encoding="utf-8"))
    monkeypatch.setattr("rotest.cli.bayes_available", lambda: True)
    monkeypatch.setattr("rotest.cli.fit_bayes", _fake_fit)
    assert main(["compare", str(mov), str(ref), "--method", "bayes", "--out", str(bayes_out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    data = json.loads((bayes_out / "results.json").read_text(encoding="utf-8"))
    assert data["point_estimate_method"] == "bayes"
    assert data["angle_cw_deg"] == pytest.approx(ls["angle_cw_deg"] + 0.5)
    assert data["scale"] == pytest.approx(ls["scale"] + 0.01)
    assert data["translation_px"] == [1.5, -2.5]
    assert lines[0].startswith(f"angle: {data['angle_cw_deg']:.3f} deg clockwise")
    assert f"scale: {data['scale']:.4f}" in lines[0]


def test_method_both_keeps_least_squares_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mov, ref = _write_pair(tmp_path)
    ls_out, both_out = tmp_path / "ls", tmp_path / "both"
    assert main(["compare", str(mov), str(ref), "--out", str(ls_out)]) == 0
    monkeypatch.setattr("rotest.cli.bayes_available", lambda: True)
    monkeypatch.setattr("rotest.cli.fit_bayes", _fake_fit)
    assert main(["compare", str(mov), str(ref), "--method", "both", "--out", str(both_out)]) == 0
    ls = json.loads((ls_out / "results.json").read_text(encoding="utf-8"))
    data = json.loads((both_out / "results.json").read_text(encoding="utf-8"))
    assert data["point_estimate_method"] == "least_squares"
    for key in ("angle_cw_deg", "scale", "translation_px", "angle_ci95"):
        assert data[key] == ls[key]
    assert data["bayes"]["angle_median_deg"] == pytest.approx(ls["angle_cw_deg"] + 0.5)


def _fast_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the bootstrap cheap: the CLI does not expose `n_boot`."""
    from functools import partial

    from rotest import benchmark

    monkeypatch.setattr(benchmark, "run_benchmark", partial(benchmark.run_benchmark, n_boot=50))


def test_benchmark_quick_bootstrap_writes_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_benchmark(monkeypatch)
    out = tmp_path / "bench"
    assert main(["benchmark", "--quick", "--replicates", "1", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| Scenario | Inliers |")
    assert lines[-1] == f"outputs written to {out}"
    assert sorted(p.name for p in out.iterdir()) == ["benchmark.csv", "benchmark.md", "coverage.png"]
    assert "n100_c0" in (out / "benchmark.md").read_text(encoding="utf-8")


def test_benchmark_bayes_without_extra_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rotest.cli.bayes_available", lambda: False)
    out = tmp_path / "bench"
    assert main(["benchmark", "--method", "both", "--quick", "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert err == f"error: --method both needs the optional 'bayes' extra; {INSTALL_HINT}\n"
    assert not out.exists()


def test_benchmark_single_chain_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["benchmark", "--chains", "1"])
    assert exc.value.code == 2


@pytest.mark.bayes
def test_benchmark_both_quick(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "bench"
    args = ["benchmark", "--method", "both", "--quick", "--replicates", "2", "--draws", "200"]
    assert main([*args, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "bootstrap" in text and "bayes" in text
    assert (out / "coverage.png").exists()
