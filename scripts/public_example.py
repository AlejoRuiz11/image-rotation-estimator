# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Reproducible example on a public-domain aerial image with a known transform.

Image: "Lincolnmemorial-usgsphoto.jpg", USGS orthoimagery (March 2005), via Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:Lincolnmemorial-usgsphoto.jpg). License: public domain
(work of the U.S. federal government). The image is downloaded to a git-ignored folder and is
never distributed with this repository.

The moving image is cut from the reference with a known similarity (angle, scale), darkened with
a gamma curve and corrupted with noise, so the estimate can be compared with the truth.

Usage: uv run python scripts/public_example.py [--out example] [--method both]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from rotest import cli
from rotest.geometry import to_matrix

URL = "https://upload.wikimedia.org/wikipedia/commons/d/da/Lincolnmemorial-usgsphoto.jpg"
SHA256 = "2479e12ddcbd72da9fa634b304e4b6b65be6dad4fe1bceac6f2503fc1af4340d"
TRUTH = (23.5, 1.25)  # (clockwise angle in degrees, scale moving -> reference)
MOVING_SIZE = (1400, 1100)  # (width, height)
GAMMA = 0.8
NOISE_SIGMA = 3.0
USER_AGENT = "rotest-example"
FILENAME = "reference.jpg"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, sha256: str) -> Path:
    """Fetch `url` to `path` unless a file with the expected hash is already there.

    Raises ValueError if the downloaded bytes do not match `sha256` (the bad file is removed).
    """
    path = Path(path)
    if path.exists() and _sha256(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())
    actual = _sha256(path)
    if actual != sha256:
        path.unlink()
        raise ValueError(f"SHA-256 mismatch for {url}: expected {sha256}, got {actual}")
    return path


def make_moving(
    reference_gray: NDArray[np.uint8],
    angle_cw_deg: float,
    scale: float,
    size: tuple[int, int],
    seed: int = 0,
) -> tuple[NDArray[np.uint8], tuple[float, float, float, float]]:
    """Cut a moving image from the reference; return it with the true (angle, scale, tx, ty).

    The center of the moving image lands on the center of the reference. The matrix maps
    moving -> reference, so it is applied with WARP_INVERSE_MAP (output pixel -> source pixel).
    """
    width, height = size
    ref_h, ref_w = reference_gray.shape
    rotation = to_matrix(angle_cw_deg, scale, 0.0, 0.0)
    center_moving = np.array([width / 2.0, height / 2.0])
    center_ref = np.array([ref_w / 2.0, ref_h / 2.0])
    tx, ty = center_ref - rotation[:, :2] @ center_moving
    matrix = to_matrix(angle_cw_deg, scale, float(tx), float(ty))
    moving = cv2.warpAffine(
        reference_gray, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    toned = 255.0 * (moving.astype(np.float64) / 255.0) ** GAMMA
    noisy = toned + np.random.default_rng(seed).normal(0.0, NOISE_SIGMA, toned.shape)
    out = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return out, (angle_cw_deg, scale, float(tx), float(ty))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run rotest on a public aerial image.")
    parser.add_argument("--out", default="example", help="output directory (default: %(default)s)")
    parser.add_argument(
        "--method", choices=("bootstrap", "bayes", "both"), default="both",
        help="interval method passed to `rotest compare` (default: %(default)s)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    out = Path(args.out)

    try:
        reference_path = download(URL, out / FILENAME, SHA256)
    except (ValueError, OSError, urllib.error.URLError) as exc:
        print(f"error: could not get the reference image: {exc}", file=sys.stderr)
        return 1
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        print(f"error: cannot read image: {reference_path}", file=sys.stderr)
        return 1

    moving, truth = make_moving(reference, TRUTH[0], TRUTH[1], MOVING_SIZE)
    moving_path = out / "moving.png"
    cv2.imwrite(str(moving_path), moving)

    code = cli.main(
        ["compare", str(moving_path), str(reference_path), "--method", args.method,
         "--out", str(out / "results")]
    )  # fmt: skip
    if code != 0:
        return code

    data = json.loads((out / "results" / "results.json").read_text(encoding="utf-8"))
    print()
    print(f"truth:    angle {truth[0]:.3f} deg, scale {truth[1]:.4f}")
    print(
        f"estimate: angle {data['angle_cw_deg']:.3f} deg, scale {data['scale']:.4f}, "
        f"angle error {data['angle_cw_deg'] - truth[0]:+.4f} deg"
    )
    boot = data["angle_ci95"] if data["interval_method"] == "bootstrap" else None
    if boot is not None:
        print(f"bootstrap 95% CI: {boot[0]:.3f} to {boot[1]:.3f}")
    if data["bayes"] is not None:
        low, high = data["bayes"]["ci95"]
        print(f"bayes 95% credible interval: {low:.3f} to {high:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
