# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Command-line interface: `rotest compare MOVING REFERENCE`, `rotest benchmark` and `rotest ui`."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import rotest
from rotest.bayes import (
    INSTALL_HINT,
    BayesDiagnosticsError,
    BayesUnavailableError,
    bayes_available,
    fit_bayes,
    point_result,
)
from rotest.io import DEFAULT_WORK_SIZE, prepare
from rotest.register import RegistrationError, default_threads, register, set_threads
from rotest.report import write_report
from rotest.uncertainty import angle_ci95, angle_uncertainty, spatial_check


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _chains(text: str) -> int:
    value = _positive_int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("must be >= 2 (convergence needs at least two chains)")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rotest",
        description="Estimate rotation, scale and shift between two top-down images.",
    )
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {rotest.__version__} - {rotest.__copyright__}")
    sub = parser.add_subparsers(dest="command", required=True)
    cmp = sub.add_parser(
        "compare",
        help="register MOVING onto REFERENCE and write results, overlay and summary",
        description=(
            "Estimate the similarity transform that maps MOVING onto REFERENCE. "
            "Angle is clockwise-positive, in degrees. Writes results.json, overlay.png, "
            "checkerboard.png and summary.md into --out."
        ),
    )
    cmp.add_argument("moving", help="path of the moving image")
    cmp.add_argument("reference", help="path of the reference image")
    cmp.add_argument("--mask-moving", help="mask for the moving image (white = use, black = ignore)")
    cmp.add_argument(
        "--mask-reference", help="mask for the reference image (white = use, black = ignore)"
    )
    cmp.add_argument(
        "--work-size",
        type=int,
        default=DEFAULT_WORK_SIZE,
        help="long side in pixels used for matching (default: %(default)s)",
    )
    cmp.add_argument(
        "--threads",
        type=_positive_int,
        default=default_threads(),
        help="OpenCV threads to use (default: %(default)s, half of the logical cores)",
    )
    cmp.add_argument(
        "--method",
        choices=("bootstrap", "bayes", "both"),
        default="bootstrap",
        help=(
            "interval and estimate method: bootstrap (least squares + bootstrap), bayes "
            "(posterior median and credible interval; needs the optional 'bayes' extra) or "
            "both (least squares + bootstrap as the main result, Bayesian alongside) "
            "(default: %(default)s)"
        ),
    )
    cmp.add_argument("--out", default="results", help="output directory (default: %(default)s)")
    bench = sub.add_parser(
        "benchmark",
        help="measure how often the 95% intervals contain the true angle (synthetic pairs)",
        description=(
            "Coverage benchmark on synthetic pairs with a known angle. Writes benchmark.csv, "
            "benchmark.md and coverage.png into --out. Timings: --quick with bootstrap takes "
            "about a minute; a full run with bayes takes tens of minutes."
        ),
    )
    bench.add_argument(
        "--method",
        choices=("bootstrap", "bayes", "both"),
        default="bootstrap",
        help="methods to evaluate; bayes needs the optional 'bayes' extra (default: %(default)s)",
    )
    bench.add_argument(
        "--quick",
        action="store_true",
        help="only the 100-inlier scenarios and few replicates (unless --replicates is given)",
    )
    bench.add_argument(
        "--replicates",
        type=_positive_int,
        default=None,
        help="replicates per scenario (default: 100, or 5 with --quick)",
    )
    bench.add_argument("--seed", type=int, default=0, help="random seed (default: %(default)s)")
    bench.add_argument(
        "--chains", type=_chains, default=2, help="bayes chains, at least 2 (default: %(default)s)"
    )
    bench.add_argument(
        "--draws", type=_positive_int, default=500,
        help="bayes draws per chain, same number of tuning steps (default: %(default)s)",
    )  # fmt: skip
    bench.add_argument("--out", default="bench", help="output directory (default: %(default)s)")
    ui = sub.add_parser(
        "ui",
        help="launch the optional local web interface (needs the 'ui' extra)",
        description="Launch the local Streamlit interface, bound to localhost only.",
    )
    ui.add_argument("--port", type=_positive_int, default=8501, help="port (default: %(default)s)")
    return parser


def _run_ui(port: int) -> int:
    """Launch Streamlit with forced flags: local only, no telemetry, large uploads."""
    if importlib.util.find_spec("streamlit") is None:
        print(
            "error: the UI needs the optional 'ui' extra; install it with: uv sync --extra ui",
            file=sys.stderr,
        )
        return 1
    app = Path(__file__).with_name("ui.py")
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.address", "localhost",
        "--browser.gatherUsageStats", "false",
        "--server.maxUploadSize", "2048",
        "--server.showEmailPrompt", "false",
        "--server.port", str(port),
    ]  # fmt: skip
    return subprocess.run(cmd, check=False).returncode


def _run_benchmark(args: argparse.Namespace) -> int:
    """Run the coverage benchmark and print its table."""
    # Imported here: it pulls in Matplotlib, which `compare` does not need.
    from rotest import benchmark

    if args.method != "bootstrap" and not bayes_available():
        print(
            f"error: --method {args.method} needs the optional 'bayes' extra; {INSTALL_HINT}",
            file=sys.stderr,
        )
        return 1
    methods = benchmark.METHODS if args.method == "both" else (args.method,)
    scenarios = benchmark.QUICK_SCENARIOS if args.quick else benchmark.SCENARIOS
    replicates = args.replicates
    if replicates is None:
        replicates = benchmark.QUICK_REPLICATES if args.quick else benchmark.REPLICATES
    try:
        summaries = benchmark.run_benchmark(
            methods, scenarios, replicates, seed=args.seed, chains=args.chains, draws=args.draws
        )
        settings = {
            "methods": ", ".join(methods),
            "scenarios": ", ".join(s.name for s in scenarios),
            "replicates": replicates,
            "seed": args.seed,
            "chains": args.chains,
            "draws": args.draws,
        }
        benchmark.write_benchmark(args.out, summaries, settings)
    except (BayesUnavailableError, RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(benchmark.format_table(summaries))
    print(f"outputs written to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code (0 ok, 1 failure, 2 bad usage)."""
    args = build_parser().parse_args(argv)
    if args.command == "ui":
        return _run_ui(args.port)
    if args.command == "benchmark":
        return _run_benchmark(args)
    if args.method != "bootstrap" and not bayes_available():
        print(
            f"error: --method {args.method} needs the optional 'bayes' extra; {INSTALL_HINT}",
            file=sys.stderr,
        )
        return 1
    try:
        set_threads(args.threads)
        moving = prepare(args.moving, args.mask_moving, args.work_size)
        reference = prepare(args.reference, args.mask_reference, args.work_size)
        result = register(moving, reference)
        boot_ci = angle_ci95(result) if args.method != "bayes" else None
        bayes = (
            fit_bayes(result, reference_scale_factor=reference.scale_factor)
            if args.method != "bootstrap"
            else None
        )
        if args.method == "bayes":
            assert bayes is not None
            result = point_result(result, bayes)
        spatial = spatial_check(result)
        warnings = write_report(args.out, moving, reference, result, boot_ci, spatial, bayes)
    except RegistrationError as exc:
        print(f"error: registration failed, not enough reliable matches: {exc}", file=sys.stderr)
        return 1
    except (BayesUnavailableError, BayesDiagnosticsError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if boot_ci is not None:
        ci, label = boot_ci, "bootstrap"
    else:
        assert bayes is not None
        ci, label = bayes.ci95, "bayes"
    print(
        f"angle: {result.angle_cw_deg:.3f} deg clockwise "
        f"(95% CI {ci[0]:.3f} to {ci[1]:.3f}), scale: {result.scale:.4f}"
    )
    dev = "n/a" if spatial.angle_dev_deg is None else f"{spatial.angle_dev_deg:.4f}"
    print(
        f"angle uncertainty: +-{angle_uncertainty(ci, spatial):.3f} deg "
        f"({label} {(ci[1] - ci[0]) / 2:.4f} + spatial {dev})"
    )
    if bayes is not None:
        ess = min(bayes.ess_bulk_min, bayes.ess_tail_min)
        print(
            f"bayes: median {bayes.angle_median_deg:.3f} deg, 95% credible interval "
            f"{bayes.ci95[0]:.3f} to {bayes.ci95[1]:.3f} "
            f"(r_hat {bayes.r_hat_max:.3f}, ess {ess:.0f}, divergences {bayes.divergences})"
        )
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"outputs written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
