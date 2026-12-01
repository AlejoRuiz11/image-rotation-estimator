# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Write registration outputs: results.json, overlay.png, checkerboard.png, summary.md."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from rotest.bayes import BayesFit, bayes_warnings
from rotest.io import Prepared
from rotest.register import Result
from rotest.uncertainty import SpatialCheck, angle_uncertainty

SCHEMA_VERSION = 3
SPATIAL_DEV_WARN_DEG = 0.05
MIN_INLIERS_WARN = 30
MAX_RESIDUAL_WARN_PX = 3.0
SCALE_RANGE = (0.5, 2.0)
TILE_PX = 64


def quality_warnings(
    result: Result, spatial: SpatialCheck, bayes: BayesFit | None = None
) -> list[str]:
    """Quality warnings (not errors); the result is still reported."""
    warnings: list[str] = []
    if result.inliers < MIN_INLIERS_WARN:
        warnings.append(f"low inlier count: {result.inliers} < {MIN_INLIERS_WARN}")
    if result.residual_rms_px > MAX_RESIDUAL_WARN_PX:
        warnings.append(
            f"high residual RMS: {result.residual_rms_px:.2f} px > {MAX_RESIDUAL_WARN_PX:g} px"
        )
    if not SCALE_RANGE[0] <= result.scale <= SCALE_RANGE[1]:
        warnings.append(
            f"scale {result.scale:.3f} outside [{SCALE_RANGE[0]}, {SCALE_RANGE[1]}]"
        )
    dev = spatial.angle_dev_deg
    if dev is None:
        warnings.append(
            "spatial check skipped: fewer than 2 regions with >= 30 inliers; "
            "systematic error not estimated"
        )
    elif dev > SPATIAL_DEV_WARN_DEG:
        warnings.append(
            f"spatial inconsistency: region angles deviate up to {dev:.3f} deg beyond their "
            f"noise (> {SPATIAL_DEV_WARN_DEG:g} deg); possible non-rigid distortion"
        )
    if bayes is not None:
        warnings.extend(bayes_warnings(bayes))
    return warnings


def warp_moving(
    moving: Prepared, reference: Prepared, result: Result
) -> NDArray[np.uint8]:
    """Moving working image warped onto the reference working grid."""
    ref_h, ref_w = reference.image.shape[:2]
    return cv2.warpAffine(moving.image, result.matrix_work, (ref_w, ref_h))


def _checkerboard(
    a: NDArray[np.uint8], b: NDArray[np.uint8], tile: int = TILE_PX
) -> NDArray[np.uint8]:
    rows, cols = np.indices(a.shape[:2])
    use_a = ((rows // tile + cols // tile) % 2) == 0
    return np.where(use_a, a, b).astype(np.uint8)


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _spatial_lines(
    ci: tuple[float, float], spatial: SpatialCheck, method: str
) -> list[str]:
    half_width = "bootstrap half-width" if method == "bootstrap" else "credible half-width"
    lines = [
        "## Spatial consistency",
        "",
        "The inliers are split into four quadrants of the moving image and each is fitted",
        "separately; disagreement beyond each quadrant's own noise suggests systematic error.",
        "",
        "| Region | Inliers | Angle (deg) | 95% interval (deg) | Scale |",
        "|---|---:|---:|---|---:|",
    ]
    for r in spatial.regions:
        interval = (
            "n/a" if r.angle_ci95 is None else f"[{r.angle_ci95[0]:.3f}, {r.angle_ci95[1]:.3f}]"
        )
        lines.append(
            f"| {r.name} | {r.inliers} | {_fmt(r.angle_cw_deg, 3)} | {interval} | "
            f"{_fmt(r.scale, 4)} |"
        )
    lines += [
        "",
        f"- Spatial deviation beyond noise (deg): {_fmt(spatial.angle_dev_deg, 3)}",
        (
            f"- Total angle uncertainty (deg): +-{angle_uncertainty(ci, spatial):.3f}"
            f" ({half_width} + spatial deviation)"
        ),
        "",
    ]
    return lines


def _parameter_lines(result: Result, has_ls: bool, bayes: BayesFit) -> list[str]:
    """Least squares vs posterior median for each parameter, with the credible interval."""
    tx, ty = result.translation_px
    (txl, txh), (tyl, tyh) = bayes.translation_px_ci95
    btx, bty = bayes.translation_px_median
    rows = [
        ("Angle (deg)", result.angle_cw_deg, bayes.angle_median_deg, bayes.ci95, 3),
        ("Scale", result.scale, bayes.scale_median, bayes.scale_ci95, 4),
        ("Translation x (px)", tx, btx, (txl, txh), 2),
        ("Translation y (px)", ty, bty, (tyl, tyh), 2),
    ]
    lines = [
        "| Parameter | Least squares | Posterior median | 95% credible interval |",
        "|---|---:|---:|---|",
    ]
    for name, ls, med, (lo, hi), d in rows:
        ls_text = _fmt(ls if has_ls else None, d)
        lines.append(f"| {name} | {ls_text} | {med:.{d}f} | [{lo:.{d}f}, {hi:.{d}f}] |")
    return lines


def _comparison_lines(
    result: Result, boot_ci: tuple[float, float] | None, bayes: BayesFit
) -> list[str]:
    lines = [
        "## Uncertainty: bootstrap vs Bayesian",
        "",
        "| Method | Angle (deg) | 95% interval (deg) | Half-width (deg) |",
        "|---|---:|---|---:|",
    ]
    rows = []
    if boot_ci is not None:
        rows.append(("Least squares + bootstrap", result.angle_cw_deg, boot_ci))
    rows.append(("Bayesian (posterior median)", bayes.angle_median_deg, bayes.ci95))
    for name, center, (lo, hi) in rows:
        lines.append(f"| {name} | {center:.3f} | [{lo:.3f}, {hi:.3f}] | {(hi - lo) / 2:.3f} |")
    lines += ["", *_parameter_lines(result, boot_ci is not None, bayes), ""]
    lines += [
        (
            f"- Diagnostics: R-hat {bayes.r_hat_max:.3f}, "
            f"ESS bulk/tail {bayes.ess_bulk_min:.0f}/{bayes.ess_tail_min:.0f}, "
            f"divergences {bayes.divergences}, nu {bayes.nu:.1f}, sigma (px) {bayes.sigma_px:.2f}"
        ),
        "",
    ]
    return lines


def _point_line(point_method: str) -> str:
    kind = "Bayesian posterior median" if point_method == "bayes" else "least squares"
    return f"- Point estimate: {kind}"


def _summary(
    result: Result,
    ci: tuple[float, float],
    method: str,
    boot_ci: tuple[float, float] | None,
    spatial: SpatialCheck,
    warnings: list[str],
    bayes: BayesFit | None,
    point_method: str,
) -> str:
    tx, ty = result.translation_px
    lines = [
        "# Registration summary",
        "",
        "## Result",
        "",
        f"- Angle (clockwise, deg): {result.angle_cw_deg:.3f}",
        f"- 95% interval (deg): [{ci[0]:.3f}, {ci[1]:.3f}]",
        f"- Interval method: {method}",
        *([] if bayes is None else [_point_line(point_method)]),
        f"- Scale: {result.scale:.4f}",
        f"- Translation (px, original reference): [{tx:.2f}, {ty:.2f}]",
        f"- Inliers / matches: {result.inliers} / {result.matches}",
        f"- Residual RMS (working px): {result.residual_rms_px:.2f}",
        "",
        *([] if bayes is None else _comparison_lines(result, boot_ci, bayes)),
        *_spatial_lines(ci, spatial, method),
        "## Warnings",
        "",
    ]
    lines += [f"- {w}" for w in warnings] if warnings else ["None."]
    lines += [
        "",
        "## Assumptions",
        "",
        "- Both images are top-down views related by a similarity (rotation, uniform scale, shift).",
        "- The angle is the clockwise rotation, as seen on screen, applied to the moving image to",
        "  align it with the reference. With a north-up reference it is the heading of the moving",
        "  image's up direction.",
        (
            "- The interval is a bootstrap over inliers; it covers matching noise, not systematic"
            if boot_ci is not None
            else "- The interval is a posterior credible interval; it covers matching noise, not systematic"
        ),
        "  error. The spatial check estimates systematic error from disagreement between image",
        "  quadrants; the total uncertainty adds both.",
        "- overlay.png and checkerboard.png are grayscale at the reference working resolution.",
    ]
    if bayes is not None:
        lines += [
            "- The Bayesian interval comes from a linear model with Student-t noise and weak priors,",
            "  sampled with NUTS; it covers matching noise, not systematic error. With",
            "  --method bayes the reported values are posterior medians.",
        ]
    lines.append("")
    return "\n".join(lines)


def _bayes_block(bayes: BayesFit) -> dict[str, object]:
    return {
        "angle_median_deg": bayes.angle_median_deg,
        "angle_mean_deg": bayes.angle_mean_deg,
        "ci95": [bayes.ci95[0], bayes.ci95[1]],
        "scale_median": bayes.scale_median,
        "scale_ci95": [bayes.scale_ci95[0], bayes.scale_ci95[1]],
        "translation_px_median": list(bayes.translation_px_median),
        "translation_px_ci95": [list(c) for c in bayes.translation_px_ci95],
        "nu": bayes.nu,
        "sigma_px": bayes.sigma_px,
        "r_hat_max": bayes.r_hat_max,
        "ess_bulk_min": bayes.ess_bulk_min,
        "ess_tail_min": bayes.ess_tail_min,
        "divergences": bayes.divergences,
        "chains": bayes.chains,
        "draws": bayes.draws,
        "tune": bayes.tune,
    }


def write_report(
    out_dir: str | Path,
    moving: Prepared,
    reference: Prepared,
    result: Result,
    angle_ci95: tuple[float, float] | None,
    spatial: SpatialCheck,
    bayes: BayesFit | None = None,
) -> list[str]:
    """Write all outputs into `out_dir` (created if missing); return the warnings.

    The main interval is the bootstrap one if given, else the Bayesian credible interval. In the
    latter case the caller passes `result` already replaced by the posterior medians.
    """
    if angle_ci95 is None and bayes is None:
        raise ValueError("write_report needs a bootstrap interval, a Bayesian fit, or both")
    if angle_ci95 is not None:
        method, main_ci = "bootstrap", angle_ci95
    else:
        assert bayes is not None
        method, main_ci = "bayes", bayes.ci95
    point_method = "least_squares" if angle_ci95 is not None else "bayes"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    warnings = quality_warnings(result, spatial, bayes)

    data = {
        "schema_version": SCHEMA_VERSION,
        "angle_cw_deg": result.angle_cw_deg,
        "angle_ci95": [main_ci[0], main_ci[1]],
        "scale": result.scale,
        "translation_px": list(result.translation_px),
        "inliers": result.inliers,
        "matches": result.matches,
        "residual_rms_px": result.residual_rms_px,
        "warnings": warnings,
        "angle_uncertainty_deg": angle_uncertainty(main_ci, spatial),
        "spatial_check": {
            "angle_dev_deg": spatial.angle_dev_deg,
            "regions": [
                {
                    "name": r.name,
                    "inliers": r.inliers,
                    "angle_cw_deg": r.angle_cw_deg,
                    "angle_ci95": None if r.angle_ci95 is None else list(r.angle_ci95),
                    "scale": r.scale,
                }
                for r in spatial.regions
            ],
        },
        "interval_method": method,
        "point_estimate_method": point_method,
        "bayes": None if bayes is None else _bayes_block(bayes),
    }
    (out / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    warped = warp_moving(moving, reference, result)
    overlay = cv2.addWeighted(reference.image, 0.5, warped, 0.5, 0)
    for name, img in (
        ("overlay.png", overlay),
        ("checkerboard.png", _checkerboard(reference.image, warped)),
    ):
        if not cv2.imwrite(str(out / name), img):
            raise OSError(f"could not write {out / name}")

    (out / "summary.md").write_text(
        _summary(result, main_ci, method, angle_ci95, spatial, warnings, bayes, point_method),
        encoding="utf-8",
    )
    return warnings
