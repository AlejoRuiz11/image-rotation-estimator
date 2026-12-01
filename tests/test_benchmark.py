# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Benchmark tests: quick scenarios with few replicates (bayes ones carry the `bayes` marker)."""

import dataclasses

import numpy as np
import pytest

from rotest.benchmark import (
    OUTLIER_RADIUS_PX,
    QUICK_SCENARIOS,
    _subset_and_contaminate,
    make_case,
    run_benchmark,
    write_benchmark,
)
from rotest.register import fit_similarity
from rotest.uncertainty import _wrap

CLEAN, CONTAMINATED = QUICK_SCENARIOS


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
    assert len(first) == 2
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
    assert len(summaries) == 4
    assert {s.method for s in summaries} == {"bootstrap", "bayes"}
    write_benchmark(tmp_path, summaries, {"seed": 0})
    rows = (tmp_path / "benchmark.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 5
