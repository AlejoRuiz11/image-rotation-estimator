# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""The packaged generator keeps its default output and scales to larger images."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from rotest.register import register
from rotest.synthetic import make_pair, texture


def _texture_220(size: int = 500, seed: int = 0) -> np.ndarray:
    """Reference copy of the generator with a fixed 220 circles."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 90, np.uint8)
    for _ in range(220):
        c = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        cv2.circle(img, c, int(rng.integers(3, 18)), int(rng.integers(30, 255)), -1)
    return cv2.GaussianBlur(img, (0, 0), 1.5)


def test_default_texture_is_unchanged():
    assert np.array_equal(texture(), _texture_220())


def test_default_pair_is_unchanged(monkeypatch):
    mov, ref, truth = make_pair(7.3, 1.1, 2.0, 10, 3)
    monkeypatch.setattr("rotest.synthetic.texture", lambda size=500, seed=0: _texture_220(size, seed))
    mov0, ref0, truth0 = make_pair(7.3, 1.1, 2.0, 10, 3)
    assert truth == truth0
    assert np.array_equal(mov.image, mov0.image)
    assert np.array_equal(ref.image, ref0.image)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("angle", [-150.0, 10.0, 95.0])
@pytest.mark.parametrize("scale", [0.8, 1.25])
def test_large_image_has_enough_inliers(seed, angle, scale):
    mov, ref, _ = make_pair(angle, scale, size=900, seed=seed)
    assert register(mov, ref).inliers >= 300
