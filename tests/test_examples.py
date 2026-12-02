"""Run the example scripts (slow): pytest -m examples."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"

RUNS = [
    ["sphere_convergence.py", "1", "2"],
    ["laplace_studies.py", "order", "--levels", "1"],
    ["laplace_studies.py", "curved", "--levels", "1"],
    ["laplace_studies.py", "torus", "--levels", "1"],
    ["capacitor_3d.py"],
    ["efie_scattering_sphere.py", "--h", "1"],
]


@pytest.mark.examples
@pytest.mark.parametrize("args", RUNS, ids=[" ".join(a) for a in RUNS])
def test_example(args, tmp_path):
    out = ["--out", str(tmp_path)] if args[0] != "sphere_convergence.py" else []
    env = dict(os.environ, MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, str(EXAMPLES / args[0]), *args[1:], *out],
                       cwd=EXAMPLES, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr
    if out:
        assert list(tmp_path.glob("*.png"))
