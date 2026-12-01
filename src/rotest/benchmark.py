# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Coverage benchmark: how often do the 95% intervals contain the true angle?

Each replicate builds a synthetic pair with a random known transform, runs the real
registration, keeps `n` inliers (some contaminated by errors small enough to survive RANSAC),
and checks whether each method's interval contains the truth.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.metadata
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from rotest.bayes import BayesDiagnosticsError, BayesUnavailableError, bayes_available, fit_bayes
from rotest.geometry import from_matrix
from rotest.register import Progress, RegistrationError, Result, fit_similarity, register
from rotest.synthetic import make_pair
from rotest.uncertainty import _wrap, angle_ci95

IMAGE_SIZE = 900
NOISE_SIGMA = 4.0
OUTLIER_RADIUS_PX = 3.0  # RANSAC's reprojection threshold: errors up to here stay inliers
SCALE_RANGE = (0.8, 1.25)
MAX_CROP = 40
REPLICATES = 100
QUICK_REPLICATES = 5
BENCH_CHAINS = 2
BENCH_DRAWS = 500
MAX_ATTEMPTS = 5
NOMINAL = 0.95
METHODS = ("bootstrap", "bayes")


@dataclass(frozen=True)
class Scenario:
    name: str
    n_inliers: int
    contamination: float  # fraction of the inliers shifted by up to OUTLIER_RADIUS_PX


# The first six keep their order (the seed depends on the index); new scenarios go at the end.
SCENARIOS = (
    *(Scenario(f"n{n}_c{round(c * 100)}", n, c) for n in (30, 100, 300) for c in (0.0, 0.2)),
    Scenario("n100_c40", 100, 0.4),
)
QUICK_SCENARIOS = tuple(s for s in SCENARIOS if s.n_inliers == 100)


@dataclass(frozen=True)
class Summary:
    scenario: str
    method: str
    replicates: int
    coverage: float
    coverage_se: float  # Monte Carlo standard error of the coverage
    mean_width_deg: float
    median_time_s: float
    failures: int  # replicas whose posterior failed its convergence check (counted as misses)
    mean_abs_error_deg: float  # |point estimate - truth| over the replicas without failure
    median_abs_error_deg: float
    p95_abs_error_deg: float
    wins: int | None  # replicas where this method beats the other one (None with one method)


def make_case(scenario: Scenario, replicate: int, seed: int = 0) -> tuple[Result, float]:
    """Return a registration result with exactly `n` inliers and the true angle (degrees)."""
    index = SCENARIOS.index(scenario) if scenario in SCENARIOS else 0
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, index, replicate, attempt])
        truth = float(rng.uniform(-180.0, 180.0))
        scale = float(rng.uniform(*SCALE_RANGE))
        crop = int(rng.integers(0, MAX_CROP + 1))
        pair_seed = int(rng.integers(0, 2**31 - 1))
        moving, reference, _ = make_pair(
            truth, scale, noise_sigma=NOISE_SIGMA, crop=crop, seed=pair_seed, size=IMAGE_SIZE
        )
        try:
            result = register(moving, reference)
        except RegistrationError:
            continue
        if len(result.src_pts) < scenario.n_inliers:
            continue
        return _subset_and_contaminate(result, scenario, rng), truth
    raise RuntimeError(f"could not build a case with {scenario.n_inliers} inliers")


def _subset_and_contaminate(
    result: Result, scenario: Scenario, rng: np.random.Generator
) -> Result:
    n = scenario.n_inliers
    keep = rng.choice(len(result.src_pts), size=n, replace=False)
    src = result.src_pts[keep]
    dst = result.dst_pts[keep].copy()
    bad = rng.choice(n, size=round(scenario.contamination * n), replace=False)
    radius = OUTLIER_RADIUS_PX * np.sqrt(rng.uniform(size=len(bad)))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=len(bad))
    dst[bad] += np.column_stack([radius * np.cos(phi), radius * np.sin(phi)])
    matrix = fit_similarity(src, dst)
    return dataclasses.replace(
        result,
        angle_cw_deg=from_matrix(matrix)[0],
        matrix_work=matrix,
        src_pts=src,
        dst_pts=dst,
        inliers=n,
    )


def _covers(interval: tuple[float, float], angle: float, truth: float) -> bool:
    """True if the interval contains the truth, comparing on the circle around `angle`."""
    err = float(_wrap(truth - angle))
    return interval[0] - angle <= err <= interval[1] - angle


def _summarise(
    scenario: str,
    method: str,
    hits: list[bool],
    widths: list[float],
    times: list[float],
    failures: int,
    errors: list[float],
    wins: int | None = None,
) -> Summary:
    r = len(hits)
    p = sum(hits) / r
    nan = float("nan")
    return Summary(
        scenario=scenario,
        method=method,
        replicates=r,
        coverage=p,
        coverage_se=float(np.sqrt(p * (1 - p) / r)),
        mean_width_deg=float(np.mean(widths)) if widths else float("nan"),
        median_time_s=statistics.median(times),
        failures=failures,
        mean_abs_error_deg=float(np.mean(errors)) if errors else nan,
        median_abs_error_deg=float(np.median(errors)) if errors else nan,
        p95_abs_error_deg=float(np.percentile(errors, 95)) if errors else nan,
        wins=wins,
    )


def _count_wins(errors: dict[str, list[float]]) -> dict[str, int | None]:
    """Replicas where each method's error is strictly below the other's (failure = inf)."""
    if len(errors) != 2:
        return dict.fromkeys(errors)
    (a, ea), (b, eb) = errors.items()
    return {
        a: sum(x < y for x, y in zip(ea, eb, strict=True)),
        b: sum(y < x for x, y in zip(ea, eb, strict=True)),
    }


def run_benchmark(
    methods: Sequence[str],
    scenarios: Sequence[Scenario],
    replicates: int,
    seed: int = 0,
    n_boot: int = 1000,
    chains: int = BENCH_CHAINS,
    draws: int = BENCH_DRAWS,
    progress: Progress | None = None,
) -> list[Summary]:
    """Coverage, width, time and failures per scenario and method (same cases for all methods)."""
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if "bayes" in methods and not bayes_available():
        raise BayesUnavailableError()
    summaries: list[Summary] = []
    total = len(scenarios) * replicates
    done = 0
    for scenario in scenarios:
        hits: dict[str, list[bool]] = {m: [] for m in methods}
        widths: dict[str, list[float]] = {m: [] for m in methods}
        times: dict[str, list[float]] = {m: [] for m in methods}
        failures = dict.fromkeys(methods, 0)
        errors: dict[str, list[float]] = {m: [] for m in methods}  # inf marks a failure
        for rep in range(replicates):
            result, truth = make_case(scenario, rep, seed)
            for method in methods:
                start = time.perf_counter()
                try:
                    if method == "bootstrap":
                        ci = angle_ci95(result, n_boot=n_boot, seed=seed + rep)
                        point = result.angle_cw_deg
                    else:
                        fit = fit_bayes(result, chains=chains, draws=draws, tune=draws,
                                        seed=seed + rep)
                        ci, point = fit.ci95, fit.angle_median_deg
                except BayesDiagnosticsError:
                    times[method].append(time.perf_counter() - start)
                    hits[method].append(False)
                    errors[method].append(float("inf"))
                    failures[method] += 1
                    continue
                times[method].append(time.perf_counter() - start)
                hits[method].append(_covers(ci, point, truth))
                errors[method].append(abs(float(_wrap(truth - point))))
                widths[method].append(ci[1] - ci[0])
            done += 1
            if progress:
                progress("benchmark", done / total)
        wins = _count_wins(errors)
        for method in methods:
            ok = [e for e in errors[method] if np.isfinite(e)]
            summaries.append(
                _summarise(scenario.name, method, hits[method], widths[method], times[method],
                           failures[method], ok, wins[method])
            )
    return summaries


def format_table(summaries: Sequence[Summary]) -> str:
    """Markdown table with one row per scenario and method."""
    known = {s.name: s for s in SCENARIOS}
    lines = [
        ("| Scenario | Inliers | Outliers | Method | Coverage | +/-SE | Mean width (deg) "
         "| Mean err (deg) | Median err (deg) | P95 err (deg) | Wins | Median time (s) "
         "| Failures |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        sc = known.get(s.scenario)
        inliers = str(sc.n_inliers) if sc else "?"
        outliers = f"{sc.contamination:.0%}" if sc else "?"
        lines.append(
            f"| {s.scenario} | {inliers} | {outliers} | {s.method} | {s.coverage:.3f} "
            f"| {s.coverage_se:.3f} | {s.mean_width_deg:.4f} | {s.mean_abs_error_deg:.4f} "
            f"| {s.median_abs_error_deg:.4f} | {s.p95_abs_error_deg:.4f} "
            f"| {'-' if s.wins is None else s.wins} | {s.median_time_s:.2f} | {s.failures} |"
        )
    return "\n".join(lines)


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _coverage_figure(summaries: Sequence[Summary]) -> Figure:
    scenarios = list(dict.fromkeys(s.scenario for s in summaries))
    methods = list(dict.fromkeys(s.method for s in summaries))
    fig = Figure(figsize=(16, 4.5))
    cov_ax, width_ax, err_ax = fig.subplots(1, 3)
    bar = 0.8 / len(methods)
    for k, method in enumerate(methods):
        rows = {s.scenario: s for s in summaries if s.method == method}
        x = np.arange(len(scenarios)) + (k - (len(methods) - 1) / 2) * bar
        cov_ax.errorbar(
            x,
            [rows[sc].coverage for sc in scenarios],
            yerr=[1.96 * rows[sc].coverage_se for sc in scenarios],
            fmt="o",
            capsize=3,
            label=method,
        )
        width_ax.bar(x, [rows[sc].mean_width_deg for sc in scenarios], width=bar, label=method)
        err_ax.bar(x, [rows[sc].mean_abs_error_deg for sc in scenarios], width=bar, label=method)
        err_ax.plot(x, [rows[sc].p95_abs_error_deg for sc in scenarios], "k_", markersize=8)
    cov_ax.axhline(NOMINAL, color="gray", linestyle="--", label="nominal 0.95")
    cov_ax.set_ylabel("Coverage (bars: ±1.96 SE)")
    cov_ax.set_ylim(0, 1.05)
    width_ax.set_ylabel("Mean interval width (deg)")
    width_ax.set_yscale("log")
    err_ax.set_ylabel("Absolute angle error (deg)")
    err_ax.set_title("bar: mean, marker: p95", fontsize=9)
    err_ax.set_yscale("log")
    for ax in (cov_ax, width_ax, err_ax):
        ax.set_xticks(range(len(scenarios)), scenarios, rotation=45, ha="right")
        ax.legend()
    fig.tight_layout()
    return fig


def write_benchmark(out_dir: str | Path, summaries: Sequence[Summary], settings: dict) -> None:
    """Write `benchmark.csv`, `benchmark.md` and `coverage.png` into `out_dir` (created if needed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = [f.name for f in dataclasses.fields(Summary)]
    with open(out / "benchmark.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for s in summaries:
            writer.writerow([getattr(s, name) for name in fields])

    versions = {
        "rotest": _version("rotest"),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    if any(s.method == "bayes" for s in summaries):
        versions["pymc"] = _version("pymc")
    config = [f"- {key}: {value}" for key, value in {**settings, **versions}.items()]
    text = "# Coverage benchmark\n\n" + format_table(summaries) + "\n\n## Configuration\n\n"
    (out / "benchmark.md").write_text(text + "\n".join(config) + "\n", encoding="utf-8")

    _coverage_figure(summaries).savefig(out / "coverage.png", dpi=150)
