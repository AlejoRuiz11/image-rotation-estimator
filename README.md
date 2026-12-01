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
| Uncertainty | Bootstrap over inlier matches (95 % interval), or optionally a Bayesian credible interval |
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

The Bayesian interval needs an optional extra: `uv sync --all-extras` (or `pip install 'rotest[bayes]'`). See
[Uncertainty: bootstrap vs Bayesian](#uncertainty-bootstrap-vs-bayesian).

### Output (`results.json`, schema v3)

Besides the angle, its bootstrap interval `angle_ci95`, scale, translation, inliers and warnings, the file has:

- `angle_uncertainty_deg`: total uncertainty, the bootstrap interval combined with a spatial consistency check;
- `spatial_check`: the angle re-estimated in several image regions and its deviation from the global angle
  (`angle_dev_deg`), which exposes systematic errors that the bootstrap alone cannot see;
- `interval_method`: `bootstrap`, `bayes` or `both`, as requested;
- `bayes`: the credible interval and sampler diagnostics, or `null` if the Bayesian method was not requested.
  With `both`, the main interval (`angle_ci95`) is still the bootstrap one.

**Limitation:** with real data the total uncertainty still underestimates the variation between runs with
different match sets by about 2x. Treat it as a lower
bound when precision better than about 0.1 degrees matters.

## Uncertainty: bootstrap vs Bayesian

**Bootstrap (default).** Resamples the inlier matches with replacement and refits the similarity each time; the
95 % interval is the percentile range of the refitted angles. It is fast and needs no extra dependencies.

**Bayesian (`--method bayes`).** Fits a linear model on the normalized inlier points with a Student-t likelihood
(heavy tails, so matches that are slightly wrong do not dominate), with the degrees of freedom estimated from the
data and weak priors, and samples it with NUTS (PyMC). The 95 % credible interval comes from the posterior of
the angle. The point estimate remains the least-squares one. Sampler diagnostics (R-hat, effective sample size,
divergences) are reported and produce warnings; a clearly non-converged fit is an error.

`--method both` reports the two side by side.

### Benchmark

The benchmark builds synthetic pairs with a known angle, runs the real registration pipeline, and checks how often
the 95 % interval contains the truth (coverage; the ideal is 0.95). Scenarios vary the number of inliers and the
share of outliers that lie within the RANSAC threshold. 100 replicates per scenario, seed 0; the bootstrap uses 1000 resamples and the Bayesian method 2 chains × 500 tuning + 500 draws (the benchmark defaults, chosen for run time; `rotest compare` uses 4 chains × 1000 draws, so it is slower per pair than the times below); the SE column is
the binomial standard error of the coverage. A failed Bayesian fit counts as not covering.

| Scenario | Inliers | Outliers | Method | Coverage | +/-SE | Mean width (deg) | Median time (s) | Failures |
|---|---|---|---|---|---|---|---|---|
| n30_c0 | 30 | 0% | bootstrap | 0.940 | 0.024 | 0.0593 | 0.03 | 0 |
| n30_c0 | 30 | 0% | bayes | 0.960 | 0.020 | 0.0422 | 1.69 | 0 |
| n30_c20 | 30 | 20% | bootstrap | 0.950 | 0.022 | 0.1076 | 0.03 | 0 |
| n30_c20 | 30 | 20% | bayes | 0.950 | 0.022 | 0.0651 | 1.62 | 0 |
| n100_c0 | 100 | 0% | bootstrap | 0.900 | 0.030 | 0.0318 | 0.03 | 0 |
| n100_c0 | 100 | 0% | bayes | 0.970 | 0.017 | 0.0184 | 1.53 | 0 |
| n100_c20 | 100 | 20% | bootstrap | 0.950 | 0.022 | 0.0586 | 0.03 | 0 |
| n100_c20 | 100 | 20% | bayes | 0.960 | 0.020 | 0.0237 | 1.57 | 0 |
| n300_c0 | 300 | 0% | bootstrap | 0.910 | 0.029 | 0.0188 | 0.04 | 0 |
| n300_c0 | 300 | 0% | bayes | 0.950 | 0.022 | 0.0098 | 1.44 | 0 |
| n300_c20 | 300 | 20% | bootstrap | 0.880 | 0.032 | 0.0334 | 0.04 | 0 |
| n300_c20 | 300 | 20% | bayes | 0.930 | 0.026 | 0.0128 | 1.45 | 0 |

![Coverage of the 95 % interval by scenario and method](docs/img/benchmark_coverage.png)

Reproduce it with `uv run rotest benchmark --method both --out bench` (needs the `bayes` extra; the full run took
about 20 minutes on a laptop CPU, and `--quick` takes a few minutes). Results are deterministic for a given seed;
times depend on the machine.

### What the numbers show and when to use each

- In these simulations the bootstrap interval is somewhat too narrow: coverage 0.88 to 0.95. It covered 0.88 to 0.91
  in n100_c0, n300_c0 and n300_c20, but 0.95 in n100_c20 (and 0.94 to 0.95 with n = 30); with 100 replicates the SE
  is about 0.03. The Bayesian interval covered 0.93 to 0.97 and was about 29 to 62 % narrower than the bootstrap
  one in every scenario.
- The Bayesian method costs about 1.5 s per pair in the benchmark configuration against about 0.03 s for the bootstrap.
- The width advantage of the Bayesian interval was larger with outliers inside the RANSAC threshold (40 to 62 %
  narrower with 20 % outliers, 29 to 48 % without). In coverage the largest gap was in n100_c0 (0.970 against
  0.900), not in the outlier scenarios. Use the bootstrap
  for quick runs and many pairs; consider `--method bayes` or `both` when outliers within the threshold are
  likely or when the interval matters enough to cross-check it. With 30 inliers the two methods covered about
  equally (0.94 to 0.96). The default stays the bootstrap.
- Both methods assume independent inlier matches and a rigid similarity (rotation, uniform scale, translation).
  Neither covers systematic error, such as distortion or relief displacement: that is what the spatial check is
  for. The benchmark is synthetic, so real images may behave differently; check the diagnostics before
  trusting the Bayesian interval.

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
