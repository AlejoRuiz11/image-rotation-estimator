# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Benchmark tests: quick scenarios with few replicates (bayes ones carry the `bayes` marker)."""

import dataclasses

import numpy as np
import pytest

from rotest.benchmark import (
    OUTLIER_RADIUS_PX,
    QUICK_SCENARIOS,
    SCENARIOS,
    _count_wins,
    _subset_and_contaminate,
    _summarise,
    format_table,
    make_case,
    run_benchmark,
    write_benchmark,
)
from rotest.register import fit_similarity
from rotest.uncertainty import _wrap

CLEAN, CONTAMINATED, HEAVY = QUICK_SCENARIOS


def _key(summaries):
    return [dataclasses.replace(s, median_time_s=0.0) for s in summaries]


def test_make_case_is_deterministic_with_exact_inliers():
    a, truth_a = make_case(CLEAN, 0, seed=1)
    b, truth_b = make_case(CLEAN, 0, seed=1)
    assert truth_a == truth_b
    assert np.array_equal(a.dst_pts, b.dst_pts)
    assert len(a.src_pts) == a.inliers == CLEAN.n_inliers


def test_make_case_clean_estimate_matches_truth():
    result, truth = make_case(CLEAN, 1)
    assert abs(float(_wrap(truth - result.angle_cw_deg))) < 0.1


def test_contamination_shifts_expected_pairs_within_radius():
    base, _ = make_case(CLEAN, 2)
    clean = _subset_and_contaminate(base, CLEAN, np.random.default_rng(7))
    dirty = _subset_and_contaminate(base, CONTAMINATED, np.random.default_rng(7))
    shift = np.linalg.norm(dirty.dst_pts - clean.dst_pts, axis=1)
    assert int((shift > 0).sum()) == round(CONTAMINATED.contamination * CONTAMINATED.n_inliers)
    assert shift.max() <= OUTLIER_RADIUS_PX
    assert np.allclose(dirty.matrix_work, fit_similarity(dirty.src_pts, dirty.dst_pts))


def test_run_benchmark_bootstrap_quick_is_reproducible():
    kwargs = {"replicates": 3, "n_boot": 200}
    first = run_benchmark(("bootstrap",), QUICK_SCENARIOS, **kwargs)
    second = run_benchmark(("bootstrap",), QUICK_SCENARIOS, **kwargs)
    assert len(first) == 3
    assert all(0.0 <= s.coverage <= 1.0 and s.replicates == 3 for s in first)
    assert _key(first) == _key(second)


def test_write_benchmark_creates_files(tmp_path):
    summaries = run_benchmark(("bootstrap",), QUICK_SCENARIOS, replicates=2, n_boot=200)
    write_benchmark(tmp_path, summaries, {"seed": 0, "replicates": 2})
    assert (tmp_path / "coverage.png").stat().st_size > 0
    assert "| Scenario |" in (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    rows = (tmp_path / "benchmark.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1 + len(summaries)


def test_run_benchmark_rejects_unknown_method():
    with pytest.raises(ValueError):
        run_benchmark(("magic",), QUICK_SCENARIOS, replicates=1)


@pytest.mark.bayes
def test_run_benchmark_with_bayes(tmp_path):
    summaries = run_benchmark(
        ("bootstrap", "bayes"), QUICK_SCENARIOS, replicates=2, n_boot=200, chains=2, draws=200
    )
    assert len(summaries) == 6
    assert {s.method for s in summaries} == {"bootstrap", "bayes"}
    write_benchmark(tmp_path, summaries, {"seed": 0})
    rows = (tmp_path / "benchmark.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 7


@pytest.mark.bayes
def test_run_benchmark_bayes_wins_and_errors_on_heavy_scenario():
    summaries = run_benchmark(
        ("bootstrap", "bayes"), [HEAVY], replicates=2, n_boot=200, chains=2, draws=200
    )
    assert all(s.wins is not None for s in summaries)
    assert sum(s.wins for s in summaries) <= 2
    assert all(np.isfinite(s.mean_abs_error_deg) for s in summaries)


def test_scenarios_keep_the_original_six_in_order():
    assert [s.name for s in SCENARIOS[:6]] == [
        "n30_c0", "n30_c20", "n100_c0", "n100_c20", "n300_c0", "n300_c20",
    ]
    assert SCENARIOS[6].name == "n100_c40"
    assert [s.name for s in QUICK_SCENARIOS] == ["n100_c0", "n100_c20", "n100_c40"]


def test_make_case_of_an_old_scenario_is_unchanged():
    result, truth = make_case(CONTAMINATED, 0)
    assert truth == pytest.approx(142.19019, abs=1e-4)
    assert result.inliers == CONTAMINATED.n_inliers == 100


def test_summarise_error_statistics():
    errors = [0.1, 0.2, 0.3, 0.4, 1.0]
    s = _summarise("n100_c0", "bootstrap", [True] * 5, [1.0] * 5, [0.5] * 5, 0, errors, wins=3)
    assert s.mean_abs_error_deg == pytest.approx(0.4)
    assert s.median_abs_error_deg == pytest.approx(0.3)
    assert s.p95_abs_error_deg == pytest.approx(float(np.percentile(errors, 95)))
    assert s.wins == 3
    empty = _summarise("n100_c0", "bayes", [False], [], [0.5], 1, [])
    assert np.isnan(empty.mean_abs_error_deg) and np.isnan(empty.p95_abs_error_deg)


def test_count_wins_handles_ties_and_failures():
    inf = float("inf")
    wins = _count_wins({"bootstrap": [0.1, 0.2, 0.3, inf, inf], "bayes": [0.2, 0.2, inf, 0.1, inf]})
    assert wins == {"bootstrap": 2, "bayes": 1}
    assert _count_wins({"bootstrap": [0.1, 0.2]}) == {"bootstrap": None}


def test_format_table_has_error_columns_and_dash_for_single_method():
    summaries = run_benchmark(("bootstrap",), [CLEAN], replicates=2, n_boot=200)
    table = format_table(summaries)
    for column in ("Mean err (deg)", "Median err (deg)", "P95 err (deg)", "Wins"):
        assert column in table
    assert "| - |" in table


def test_csv_has_new_columns_at_the_end(tmp_path):
    summaries = run_benchmark(("bootstrap",), [CLEAN], replicates=2, n_boot=200)
    write_benchmark(tmp_path, summaries, {"seed": 0})
    header = (tmp_path / "benchmark.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[-4:] == ["mean_abs_error_deg", "median_abs_error_deg", "p95_abs_error_deg", "wins"]
    assert header[:8] == [
        "scenario", "method", "replicates", "coverage", "coverage_se", "mean_width_deg",
        "median_time_s", "failures",
    ]
