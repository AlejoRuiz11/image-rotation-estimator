# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Optional Bayesian estimate of the rotation angle (robust linear model sampled with NUTS).

PyMC and ArviZ are heavy and optional, so they are imported only inside `fit_bayes`; importing
this module never loads them.

Model, on the inlier pairs after centring and scaling each cloud to unit RMS radius:

    a, b, tx, ty ~ Normal(0, 2)        (a, b) = s * (cos theta, sin theta): flat prior on the angle
    sigma        ~ HalfNormal(1)
    nu           ~ Gamma(alpha=2, beta=0.1)     heavy tails when the data call for them
    v_x ~ StudentT(nu, a*u_x - b*u_y + tx, sigma)
    v_y ~ StudentT(nu, b*u_x + a*u_y + ty, sigma)

The Student-t noise lets a few bad matches that survived RANSAC be absorbed by the tails instead
of pulling the angle. The model is linear in (a, b), so the angle is `atan2(b, a)` per draw.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from rotest.register import Progress, RegistrationError, Result
from rotest.uncertainty import _wrap, ci95_from_angles

CHAINS = 4
DRAWS = 1000
TUNE = 1000
SEED = 0
NU_PRIOR = (2.0, 0.1)
RHAT_WARN = 1.01
RHAT_FAIL = 1.1
ESS_PER_CHAIN = 100
INSTALL_HINT = "install it with: uv sync --all-extras (or: pip install 'rotest[bayes]')"

_NOISY_LOGGERS = ("pymc", "pytensor")
_PARAMS = ["a", "b", "tx", "ty", "sigma", "nu"]


class BayesUnavailableError(ImportError):
    """PyMC / ArviZ are not installed (optional 'bayes' extra)."""

    def __init__(self) -> None:
        super().__init__(f"the Bayesian method needs the optional 'bayes' extra; {INSTALL_HINT}")


class BayesDiagnosticsError(ValueError):
    """The chains clearly did not converge (R-hat above `RHAT_FAIL`); the posterior is unusable."""


@dataclass(frozen=True)
class BayesFit:
    """Posterior summary. Angles are absolute degrees, not wrapped (like `bootstrap_angles`)."""

    angles: np.ndarray  # (chains * draws,)
    angle_median_deg: float
    angle_mean_deg: float
    ci95: tuple[float, float]  # 95% credible interval, percentiles 2.5 / 97.5
    nu: float  # posterior median of the Student-t degrees of freedom
    sigma_px: float  # posterior median of the noise scale, reference working pixels
    r_hat_max: float
    ess_bulk_min: float
    ess_tail_min: float
    divergences: int
    chains: int
    draws: int
    tune: int


def bayes_available() -> bool:
    """True if PyMC can be imported (checked without importing it)."""
    return importlib.util.find_spec("pymc") is not None


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Silence PyMC/PyTensor logging and warnings, restoring the previous state on exit."""
    loggers = [logging.getLogger(name) for name in _NOISY_LOGGERS]
    levels = [lg.level for lg in loggers]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Import first: PyMC resets its own logger level while it is imported.
            import arviz  # noqa: F401 - optional dependency
            import pymc  # noqa: F401 - optional dependency

            for lg in loggers:
                lg.setLevel(logging.ERROR)
            yield
    finally:
        for lg, level in zip(loggers, levels, strict=True):
            lg.setLevel(level)


_model_cache: dict[str, Any] = {}


def _get_model(n: int) -> Any:
    """Build the PyMC model once and reuse it by swapping the data with `pm.set_data`."""
    if "model" in _model_cache:
        return _model_cache["model"]
    import pymc as pm

    with pm.Model() as model:
        u = pm.Data("u", np.zeros((n, 2)))
        v = pm.Data("v", np.zeros((n, 2)))
        a, b, tx, ty = (pm.Normal(name, 0.0, 2.0) for name in ("a", "b", "tx", "ty"))
        sigma = pm.HalfNormal("sigma", 1.0)
        nu = pm.Gamma("nu", alpha=NU_PRIOR[0], beta=NU_PRIOR[1])
        pm.StudentT("vx", nu=nu, mu=a * u[:, 0] - b * u[:, 1] + tx, sigma=sigma, observed=v[:, 0])
        pm.StudentT("vy", nu=nu, mu=b * u[:, 0] + a * u[:, 1] + ty, sigma=sigma, observed=v[:, 1])
    _model_cache["model"] = model
    return model


def _normalise(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre a point cloud and scale it to unit RMS radius; also return that radius."""
    centred = points - points.mean(axis=0)
    radius = float(np.sqrt(np.mean((centred**2).sum(axis=1))))
    if radius == 0.0:
        raise RegistrationError("degenerate point set (all points coincide)")
    return centred / radius, radius


def _diagnostics(idata: Any) -> tuple[float, float, float, int]:
    """Worst-case R-hat, minimum bulk/tail ESS over all parameters, and divergence count."""
    import arviz as az

    post = idata.posterior
    rhat = az.rhat(post)
    ess_bulk = az.ess(post, method="bulk")
    ess_tail = az.ess(post, method="tail")
    divergences = int(np.asarray(idata["sample_stats"]["diverging"]).sum())
    return (
        float(max(float(rhat[p].max()) for p in _PARAMS)),
        float(min(float(ess_bulk[p].min()) for p in _PARAMS)),
        float(min(float(ess_tail[p].min()) for p in _PARAMS)),
        divergences,
    )


def fit_bayes(
    result: Result,
    chains: int = CHAINS,
    draws: int = DRAWS,
    tune: int = TUNE,
    seed: int = SEED,
    progress: Progress | None = None,
) -> BayesFit:
    """Sample the posterior of the rotation angle from the inlier pairs of `result`.

    The point estimate stays the least-squares one; this only adds a credible interval. Chains
    run sequentially (`cores=1`) so results are reproducible and no subprocesses are spawned.
    Raises `BayesUnavailableError` without PyMC, `ValueError` for fewer than 2 chains,
    `RegistrationError` for degenerate points and `BayesDiagnosticsError` if R-hat > `RHAT_FAIL`.
    """
    if not bayes_available():
        raise BayesUnavailableError()
    if chains < 2:
        raise ValueError("at least 2 chains are needed to compute R-hat")
    n = len(result.src_pts)
    if n < 3:
        raise RegistrationError("not enough inliers for a Bayesian fit")
    u, _ = _normalise(result.src_pts)
    v, r_d = _normalise(result.dst_pts)

    if progress:
        progress("bayes", 0.0)
    with _quiet():
        import pymc as pm

        model = _get_model(n)
        with model:
            pm.set_data({"u": u, "v": v})
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                random_seed=seed,
                progressbar=False,
                compute_convergence_checks=False,
            )
        r_hat_max, ess_bulk_min, ess_tail_min, divergences = _diagnostics(idata)
    if r_hat_max > RHAT_FAIL:
        raise BayesDiagnosticsError(
            f"bayes: max R-hat {r_hat_max:.3f} > {RHAT_FAIL}; the chains did not converge"
        )

    post = idata.posterior
    theta = np.degrees(np.arctan2(np.asarray(post["b"]), np.asarray(post["a"]))).ravel()
    angles = result.angle_cw_deg + np.asarray(_wrap(theta - result.angle_cw_deg))
    if progress:
        progress("bayes", 1.0)
    return BayesFit(
        angles=angles,
        angle_median_deg=float(np.median(angles)),
        angle_mean_deg=float(np.mean(angles)),
        ci95=ci95_from_angles(angles),
        nu=float(np.median(np.asarray(post["nu"]))),
        sigma_px=float(np.median(np.asarray(post["sigma"]))) * r_d,
        r_hat_max=r_hat_max,
        ess_bulk_min=ess_bulk_min,
        ess_tail_min=ess_tail_min,
        divergences=divergences,
        chains=chains,
        draws=draws,
        tune=tune,
    )


def bayes_warnings(fit: BayesFit) -> list[str]:
    """Human-readable convergence warnings, in a fixed order; empty if the fit looks healthy."""
    out: list[str] = []
    if fit.r_hat_max > RHAT_WARN:
        out.append(f"bayes: max R-hat {fit.r_hat_max:.3f} > {RHAT_WARN}; chains may not have converged")
    ess_min = ESS_PER_CHAIN * fit.chains
    if min(fit.ess_bulk_min, fit.ess_tail_min) < ess_min:
        ess = min(fit.ess_bulk_min, fit.ess_tail_min)
        out.append(f"bayes: min ESS {ess:.0f} < {ess_min}; interval may be imprecise")
    if fit.divergences > 0:
        out.append(f"bayes: {fit.divergences} divergent transitions; posterior may be biased")
    return out
