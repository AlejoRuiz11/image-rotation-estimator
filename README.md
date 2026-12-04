# image-rotation-estimator

**Author:** Fabian Alejandro Ruiz Osorio ([@AlejoRuiz11](https://github.com/AlejoRuiz11)) · MIT License

Estimate the rotation, scale and translation between two overhead images of the same area — for example,
a top-down render of a 3D model and an orthomosaic — **with a 95 % confidence interval**, and show the evidence.

> **Status:** the CLI and the optional local UI work.

## Why

Aligning two images is a classic, well-solved problem (OpenCV provides the building blocks; libraries such as
`imreg_dft` already estimate rotation with Fourier methods). This project does not claim a new algorithm. Its
focus is **verification**:

- report an uncertainty interval for every estimate;
- produce visual evidence (overlay and checkerboard) that a human can check at a glance.

## MVP scope

| Feature | Method |
|---|---|
| Feature-based registration | SIFT + ratio test + RANSAC (similarity) + least-squares refinement |
| Uncertainty | Bootstrap over inlier matches (95 % interval), or optionally a Bayesian posterior median and credible interval |
| Visual evidence | Overlay and checkerboard of the aligned images |
| Quality warnings | Few inliers, high residual, implausible scale |

Possible later work: a Fourier cross-check and learned matching.

## Usage

```bash
uv sync
uv run rotest compare moving.png reference.png --mask-reference reference_mask.png --out results/
```

Options (see `rotest compare --help`): `--mask-moving`, `--mask-reference` (white = use, black = ignore),
`--work-size` (long side in pixels used for matching, default 4000), `--threads` (OpenCV threads, default half of
the logical cores), `--method` (`bootstrap`, `bayes` or `both`, default `bootstrap`) and `--out` (default
`results`). It writes `results.json`, `overlay.png`, `checkerboard.png`
and `summary.md`. Feature matching uses FLANN with a fixed seed, so repeated runs give the same result.

`--method bayes` replaces the least-squares estimate and the bootstrap interval with the Bayesian posterior median
and credible interval; `both` keeps the least-squares + bootstrap values as the main result and adds the Bayesian
ones next to them. The Bayesian method needs an optional extra: `uv sync --all-extras` (or
`pip install 'rotest[bayes]'`). See
[Estimation and uncertainty](#estimation-and-uncertainty-least-squares--bootstrap-vs-bayesian).

### Output (`results.json`, schema v3)

Besides the angle, its bootstrap interval `angle_ci95`, scale, translation, inliers and warnings, the file has:

- `angle_uncertainty_deg`: total uncertainty, the bootstrap interval combined with a spatial consistency check;
- `spatial_check`: the angle re-estimated in several image regions and its deviation from the global angle
  (`angle_dev_deg`), which exposes systematic errors that the bootstrap alone cannot see;
- `interval_method`: `bootstrap` or `bayes`, the source of `angle_ci95`;
- `point_estimate_method`: `least_squares` or `bayes`, the source of the angle, scale and translation (posterior
  medians with `--method bayes`);
- `bayes`: `null` if the Bayesian method was not requested; otherwise the posterior summaries
  (`angle_median_deg`, `angle_mean_deg`, `ci95`, `scale_median`, `scale_ci95`, `translation_px_median`,
  `translation_px_ci95`), the fitted Student-t parameters (`nu`, `sigma_px`), the sampler diagnostics
  (`r_hat_max`, `ess_bulk_min`, `ess_tail_min`, `divergences`) and the settings (`chains`, `draws`, `tune`).
  With `both`, the main values (`angle_ci95`, angle, scale, translation) are still the least-squares and
  bootstrap ones.

**Limitation:** with real data the total uncertainty still underestimates the variation between runs with
different match sets by about 2x. Treat it as a lower
bound when precision better than about 0.1 degrees matters.

## Estimation and uncertainty: least squares + bootstrap vs Bayesian

Two questions are answered separately: *what is the angle?* (the estimator) and *how sure are we?* (the
uncertainty). By default the angle comes from least squares and the interval from a bootstrap. With
`--method bayes` both come from one Bayesian model instead. You do not need to know Bayesian statistics to use
it: the glossary at the end of this section defines every term in one line.

### The pipeline, step by step

| Step | What it does | What it does NOT do |
|---|---|---|
| 1. SIFT | Finds distinctive points in each image and describes them. | Does not decide which points correspond or which are correct. |
| 2. Matching + RANSAC | Pairs points, then keeps the pairs that agree with one similarity transform within 3 px (the inliers). Discards grossly wrong pairs, even when most pairs are wrong. | Cannot tell apart errors smaller than its 3 px threshold: a "nearly right" pair passes like a perfect one. |
| 3a. Least squares (default) | Fits rotation, scale and translation to all inliers, each one weighing the same. | Does not down-weight inliers that are slightly off. |
| 3b. Bayesian (`--method bayes`) | Fits the same model with a Student-t likelihood, so slightly wrong inliers weigh less, and reports the posterior median. | Does not clean up the matches: it works on the RANSAC inliers, not on the raw pairs. |
| 4a. Bootstrap (default) | Resamples the inliers with replacement, refits each time, and takes the 95 % percentile range of the angles. | Does not model the noise; it only shows how much the fit changes with the sample. |
| 4b. Posterior | Takes the 95 % credible interval from the same posterior that gave the estimate. | Does not check the sampler for you beyond reporting R-hat, ESS and divergences (read them). |
| 5. Spatial check | Re-estimates the angle in image regions; their disagreement exposes systematic error. | Is not part of either interval: it is added on top as `angle_uncertainty_deg`. |

### Why RANSAC is not replaced by the Bayesian model

RANSAC is fast and very robust when most of the raw pairs are completely wrong, which is the normal case after
feature matching. A Bayesian model fitted to all pairs would be much slower, and the sampler could settle on a
wrong solution when the outliers are the majority. So RANSAC does the coarse cleaning and the Bayesian model
refines what is left: the pairs that are almost right and pass the threshold.

### What the Bayesian model adds

- **Robustness to "almost right" pairs.** The Student-t likelihood has heavy tails, so a pair that is a few pixels
  off pulls the fit less than it does in least squares. The degrees of freedom are estimated from the data.
- **A coherent estimator and interval.** The posterior median and the credible interval come from the same
  posterior, so the median always lies inside the interval. With least squares + bootstrap they come from two
  different procedures.
- **The full distribution, with diagnostics.** You get the whole posterior of the angle (and of scale and
  translation), plus R-hat, effective sample size and divergence counts that tell you whether to trust the fit.
  A clearly non-converged fit is an error.

It needs an optional extra (`uv sync --all-extras`) and is slower, so the bootstrap stays the default.

### How the Bayesian fit works

**Why least squares gets pulled.** Least squares minimizes the sum of squared residuals, so each residual counts
with its square. Suppose that after RANSAC 90 inliers are off by about 0.5 px and 10 "almost right" ones by about
2.5 px. Their shares of the sum are 90 x 0.25 = 22.5 and 10 x 6.25 = 62.5: 10 % of the pairs carry about three
quarters of what the fit minimizes, so the angle moves mostly to accommodate them. Least squares is the best choice
only when the noise is Gaussian, and under Gaussian noise of 0.5 px a 2.5 px error is almost impossible.

**The Student-t likelihood as automatic weighting.** A Student-t fit behaves like a weighted least squares in
which each residual r gets the weight w = (nu + 1) / (nu + (r / sigma)^2), where sigma is the noise scale and nu
the degrees of freedom. With sigma = 0.5 px and nu = 3, a residual of 0.5 px gets w = 1.0 and one of 2.5 px gets
w = 0.14, about seven times less. Nobody labels the pairs: the weights follow from the residuals. sigma and nu are
estimated together with the transform. With clean data nu comes out large, the weights tend to 1 and the fit
approaches least squares, so little is lost when there are no bad pairs.

**Why sampling (MCMC) is needed.** The model has six unknowns (a, b, tx, ty, sigma, nu). Their posterior has a
formula, up to a constant, but no closed form for its median or percentiles, and a grid of 100 values per unknown
would need 10^12 evaluations. Markov chain Monte Carlo draws samples from the posterior instead. A chain moves
through the parameter space, each step depending on the previous one, and spends time in each region in proportion
to its probability. The visited angles form the posterior of the angle: their median is the estimate and their
2.5 and 97.5 percentiles are the interval. The same draws give scale and translation. NUTS, a form of Hamiltonian
Monte Carlo, uses the gradient of the log-posterior to take long, well-directed steps and tunes its step size in a
warm-up phase, so it needs far fewer steps than a random walk. The 1.5 to 2 s per fit are these steps.

**Checking the sampler.** Several chains start from different points.
- **R-hat** compares the chains: near 1.00 means they describe the same distribution. rotest warns above 1.01 and
  stops above 1.1.
- **ESS** is how many independent draws the correlated chain is worth; a low ESS means noisy percentiles.
- **Divergences** mean the sampler hit a region it could not follow accurately, and the draws near it may be
  biased.

**What is Bayesian and what is not.** The robustness comes from the Student-t likelihood. A robust non-Bayesian fit
would also down-weight the almost-right pairs, for example an M-estimator (Huber, or a Student-t maximum-likelihood
fit by iteratively reweighted least squares) with a bootstrap for the interval. rotest does not benchmark that
alternative. What the Bayesian treatment adds is this:
- sigma and nu are estimated jointly with the transform, and their uncertainty flows into the interval;
- the estimate and interval of angle, scale and translation all come from one posterior, with diagnostics that say
  whether to trust them.

### Measured advantages

The benchmark builds synthetic pairs with a known angle, runs the real registration pipeline, and compares each
method with the truth. Scenarios vary the number of inliers and the share of outliers that lie within the RANSAC
threshold (the hard case: they pass RANSAC). 100 replicates per scenario, seed 0. The `bootstrap` rows report the
least-squares estimate and its bootstrap interval; the `bayes` rows report the posterior median and credible
interval. Coverage is how often the 95 % interval contains the truth (ideal: 0.95); `+/-SE` is its binomial
standard error; `Wins` counts the replicates (out of 100) where that method's angle error was strictly smaller
than the other's; a failed Bayesian fit counts as not covering.

| Scenario | Inliers | Outliers | Method | Coverage | +/-SE | Mean width (deg) | Mean err (deg) | Median err (deg) | P95 err (deg) | Wins | Median time (s) | Failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n30_c0 | 30 | 0% | bootstrap | 0.940 | 0.024 | 0.0593 | 0.0124 | 0.0088 | 0.0319 | 25 | 0.03 | 0 |
| n30_c0 | 30 | 0% | bayes | 0.960 | 0.020 | 0.0422 | 0.0075 | 0.0065 | 0.0199 | 75 | 2.19 | 0 |
| n30_c20 | 30 | 20% | bootstrap | 0.950 | 0.022 | 0.1076 | 0.0211 | 0.0213 | 0.0516 | 26 | 0.03 | 0 |
| n30_c20 | 30 | 20% | bayes | 0.950 | 0.022 | 0.0651 | 0.0110 | 0.0078 | 0.0365 | 74 | 1.77 | 0 |
| n100_c0 | 100 | 0% | bootstrap | 0.900 | 0.030 | 0.0318 | 0.0076 | 0.0069 | 0.0176 | 20 | 0.03 | 0 |
| n100_c0 | 100 | 0% | bayes | 0.970 | 0.017 | 0.0184 | 0.0035 | 0.0030 | 0.0089 | 80 | 1.62 | 0 |
| n100_c20 | 100 | 20% | bootstrap | 0.950 | 0.022 | 0.0586 | 0.0110 | 0.0084 | 0.0283 | 16 | 0.03 | 0 |
| n100_c20 | 100 | 20% | bayes | 0.960 | 0.020 | 0.0237 | 0.0041 | 0.0033 | 0.0108 | 84 | 1.74 | 0 |
| n300_c0 | 300 | 0% | bootstrap | 0.910 | 0.029 | 0.0188 | 0.0045 | 0.0038 | 0.0106 | 20 | 0.04 | 0 |
| n300_c0 | 300 | 0% | bayes | 0.950 | 0.022 | 0.0098 | 0.0019 | 0.0014 | 0.0045 | 80 | 1.47 | 0 |
| n300_c20 | 300 | 20% | bootstrap | 0.880 | 0.032 | 0.0334 | 0.0081 | 0.0065 | 0.0197 | 18 | 0.04 | 0 |
| n300_c20 | 300 | 20% | bayes | 0.930 | 0.026 | 0.0128 | 0.0026 | 0.0018 | 0.0066 | 82 | 1.47 | 0 |
| n100_c40 | 100 | 40% | bootstrap | 0.960 | 0.020 | 0.0770 | 0.0143 | 0.0132 | 0.0350 | 28 | 0.03 | 0 |
| n100_c40 | 100 | 40% | bayes | 0.960 | 0.020 | 0.0448 | 0.0073 | 0.0067 | 0.0179 | 72 | 1.72 | 0 |

![Coverage of the 95 % interval, width and angle error by scenario and method](docs/img/benchmark_coverage.png)

What the table shows:

- **Angle error.** The Bayesian estimate had the smaller mean error in all 7 scenarios and won 72 to 84 of the 100
  replicates. With 20 % outliers inside the threshold and 300 inliers the mean error was 0.0026 deg against 0.0081
  deg, and the P95 error 0.0066 against 0.0197. In the 40 % scenario (n100_c40) the mean error was 0.0073 against
  0.0143 and the P95 error 0.0179 against 0.0350. The bootstrap column (least squares) still won 16 to 28
  replicates per scenario, so Bayes is better on average, not on every pair.
- **Interval width.** The Bayesian interval was narrower in every scenario, by 29 % (n30_c0, 0.0422 against
  0.0593) up to 62 % (n300_c20, 0.0128 against 0.0334); the percentages are 1 - bayes width / bootstrap width. It
  was 39 % to 62 % narrower with 20 % outliers, 29 % to 48 % without, and 42 % with 40 %.
- **Coverage.** The bootstrap covered 0.88 to 0.96 and the Bayesian interval 0.93 to 0.97, so the narrower
  Bayesian interval did not lose coverage. The largest gaps were in n300_c20 (0.930 against 0.880), n100_c0
  (0.970 against 0.900) and n300_c0 (0.950 against 0.910). But Bayes is not better everywhere: coverage was equal
  in n30_c20 (0.950) and n100_c40 (0.960), and in n100_c20 the bootstrap was closer to 0.95 (0.950 against 0.960).
  With 100 replicates the SE is 0.017 to 0.032, so most of these differences are within about two standard errors.
- **Cost.** The median time per fit was 1.47 to 2.19 s for Bayes against 0.03 to 0.04 s for the bootstrap, in the
  benchmark configuration. `rotest compare` uses more draws (4 chains x 1000 draws), so it is slower still.

### When to use each, and limits

- Use the default (least squares + bootstrap) for quick runs, many pairs, or when you do not want the extra
  dependency. Consider `--method bayes` when slightly wrong matches are likely (the "within the threshold"
  outliers above) or when you want the posterior and its diagnostics, and `--method both` to compare the two on
  the same pair.
- The benchmark is synthetic; real images may behave differently. Check the Bayesian diagnostics before trusting
  the interval.
- Both methods assume independent inlier pairs and a rigid similarity (rotation, uniform scale, translation).
- Neither interval covers systematic error, such as distortion or relief displacement. That is what the spatial
  check is for.
- With real data the total uncertainty still underestimates the variation between runs with different match sets
  by about 2x, so treat it as a lower bound when precision better than about 0.1 degrees matters.

### Reproduce the benchmark

```bash
uv run rotest benchmark --method both --out bench
```

This needs the `bayes` extra. The full run takes roughly 25 minutes on a laptop CPU; `--quick` (only the
100-inlier scenarios, few replicates) takes a few minutes. Results are deterministic for a given seed; times
depend on the machine. Configuration: 100 replicates, seed 0; bootstrap with 1000 resamples; Bayesian with 2
chains, 500 tuning steps and 500 draws.

### Glossary

- **Inlier:** a matched pair of points that agrees with the fitted transform (here, within 3 px in RANSAC).
- **Outlier:** a matched pair that does not correspond to the same real point; the dangerous ones are those close
  enough to pass the threshold.
- **Least squares:** the fit that minimizes the sum of squared residuals; every pair weighs the same.
- **Bootstrap:** refit many times on random resamples (with replacement) of the pairs, and use the spread of the
  results as the uncertainty.
- **Posterior:** the probability distribution of the parameters after seeing the data, given the model and priors.
- **Posterior median:** the middle value of the posterior; used as the estimate with `--method bayes`.
- **Credible interval:** the range holding 95 % of the posterior probability.
- **Coverage:** the share of repeated experiments in which the interval contains the true value (ideal 0.95).
- **Student-t:** a bell-shaped noise model with heavy tails, so a few large errors do not dominate the fit.
- **Degrees of freedom (nu):** the Student-t parameter for tail weight; small means heavy tails, large means
  nearly Gaussian. Estimated from the data.
- **MCMC:** Markov chain Monte Carlo; draws samples from a distribution that cannot be computed in closed form.
- **Divergence:** a NUTS step that failed to follow the posterior accurately; many of them mean biased draws.
- **NUTS:** the sampler (No-U-Turn Sampler, in PyMC) that draws values from the posterior.
- **R-hat:** compares independent chains; values near 1.00 mean they agree and the sampler converged.
- **ESS:** effective sample size, the number of independent draws the chain is worth; low values mean a noisy
  interval.

## Example with public imagery

```bash
uv run python scripts/public_example.py --method both
```

The script downloads one public-domain USGS orthophoto (Lincoln Memorial, March 2005, via Wikimedia Commons;
checksum verified, saved to a git-ignored folder), cuts a moving image from it with a known rotation (23.5 degrees)
and scale (1.25), adds a gamma change and noise, runs `rotest compare`, and prints the estimate next to the truth.
This is a single image transformed synthetically, not two separate captures. The image is not distributed
with this repository; see [NOTICE](NOTICE) for the credit.

## Local UI

An optional Streamlit interface runs the same pipeline from the browser:

```bash
uv sync --extra ui
uv run rotest ui            # --port to change the port (default 8501)
```

Upload the two images (and optional masks), run, and inspect the overlay, checkerboard, matches, residuals,
bootstrap distribution and spatial check. It includes a sign test (the moving image rotated by a known angle) and
downloads for the results. Privacy: the server listens on localhost only, telemetry is disabled and nothing is
uploaded anywhere. Without the `ui` extra, `rotest ui` prints a clear error and the CLI is unaffected.

![Local UI with a synthetic pair rotated by 12 degrees](docs/img/ui.png)

## Angle convention

`angle_cw_deg` is the clockwise rotation, as displayed on screen, that must be applied to the **moving** image to
align it with the **reference** image. If the reference is north-up, `angle_cw_deg` is the compass heading of the
moving image's "up" direction. The convention is pinned by tests with known synthetic rotations.

## Author and license

Designed and written by **Fabian Alejandro Ruiz Osorio** ([@AlejoRuiz11](https://github.com/AlejoRuiz11)): the method, the code, the tests
and the documentation. Copyright (c) 2026 Fabian Alejandro Ruiz Osorio.

Released under the MIT License, see [LICENSE](LICENSE) and [NOTICE](NOTICE). You may use, modify and redistribute
it, including inside other projects, **as long as the copyright notice with the author's name is kept**. If you use it
in published work, please cite it ([CITATION.cff](CITATION.cff)).
