"""End-to-end test: synthetic ROOT file -> event loop -> fits -> figures -> results."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dimuon.pdg import RESONANCES

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_file(tmp_path_factory):
    from synthetic import generate

    path = tmp_path_factory.mktemp("data") / "synthetic.root"
    generate(str(path), n_events=1_000_000, seed=11)
    return path


def test_full_pipeline(synthetic_file, tmp_path):
    outdir = tmp_path / "results"
    readme = tmp_path / "README.md"
    cmd = [sys.executable, str(ROOT_DIR / "run_analysis.py"), "--input", str(synthetic_file),
           "--outdir", str(outdir), "--readme", str(readme)]
    subprocess.run(cmd, check=True)

    summary = json.loads((outdir / "results.json").read_text())
    c = summary["counters"]
    assert c["events"] == 1_000_000
    assert c["two_muons"] == c["opposite_sign"] + c["same_sign"]
    for key in ["jpsi", "ups1s", "z"]:
        rel = abs(summary["peaks"][key]["mass"] / RESONANCES[key].mass - 1)
        assert rel < 0.005, key  # within 0.5 % of the true (generated) mass

    for fig in ["dimuon_spectrum", "fit_jpsi_psi2s", "fit_upsilon", "fit_z", "kinematics", "mass_summary"]:
        assert (outdir / "figures" / f"{fig}.png").stat().st_size > 10_000
    assert "| J/ψ |" in readme.read_text()

    # Re-running from the saved histograms gives identical results
    subprocess.run([sys.executable, str(ROOT_DIR / "run_analysis.py"), "--from-histograms",
                    "--outdir", str(outdir)], check=True)
    again = json.loads((outdir / "results.json").read_text())
    assert again["peaks"]["jpsi"]["mass"] == pytest.approx(summary["peaks"]["jpsi"]["mass"])
