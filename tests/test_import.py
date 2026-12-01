# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
import subprocess
import sys

import pytest

import rotest


def test_package_importable() -> None:
    assert rotest.__version__


@pytest.mark.bayes
def test_bayes_extra_importable() -> None:
    pymc = pytest.importorskip("pymc")
    arviz = pytest.importorskip("arviz")
    assert pymc.__version__
    assert arviz.__version__


def test_cli_import_does_not_load_pymc() -> None:
    code = "import rotest.cli, sys; print('pymc' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
