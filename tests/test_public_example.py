# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Tests for scripts/public_example.py without network: synthetic texture and local files."""

import hashlib
import importlib.util
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from rotest.register import register
from synthetic import prepare, texture

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "public_example.py"
_spec = importlib.util.spec_from_file_location("public_example", SCRIPT)
assert _spec is not None and _spec.loader is not None
public_example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(public_example)


def test_make_moving_recovers_known_transform():
    reference = np.ascontiguousarray(texture(size=2000, seed=1)[:1800])
    angle, scale = public_example.TRUTH
    moving, truth = public_example.make_moving(reference, angle, scale, (1400, 1100), seed=0)
    assert moving.shape == (1100, 1400)
    assert truth[:2] == (angle, scale)
    result = register(prepare(moving), prepare(reference))
    assert result.angle_cw_deg == pytest.approx(angle, abs=0.05)
    assert result.scale == pytest.approx(scale, abs=0.002)


def test_download_skips_network_when_file_matches(tmp_path, monkeypatch):
    path = tmp_path / "ref.bin"
    path.write_bytes(b"local data")
    digest = hashlib.sha256(b"local data").hexdigest()

    def fail(*args, **kwargs):
        raise AssertionError("network must not be used")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    assert public_example.download("https://example.invalid/x", path, digest) == path


def test_download_rejects_wrong_hash(tmp_path, monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"unexpected bytes"

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    path = tmp_path / "ref.bin"
    with pytest.raises(ValueError, match="SHA-256"):
        public_example.download("https://example.invalid/x", path, "0" * 64)
    assert not path.exists()
