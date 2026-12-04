"""Write results.json, results.md and the repository README from the analysis output."""

import json
import math
from datetime import date
from pathlib import Path

from .pdg import RESONANCES

ORDER = ["jpsi", "psi2s", "ups1s", "ups2s", "ups3s", "z"]


def _fmt_mass(key, p):
    if key == "z":
        return f"{p['mass']:.3f} ± {p['mass_err']:.3f} GeV", f"{RESONANCES[key].mass:.4f} GeV"
    return (f"{p['mass'] * 1e3:.1f} ± {p['mass_err'] * 1e3:.1f} MeV",
            f"{RESONANCES[key].mass * 1e3:.1f} MeV")


def collect(fits, counters):
    peaks, windows = {}, {}
    for name, f in fits.items():
        windows[name] = {"fit_range_GeV": list(f.fit_range), "chi2": round(f.chi2, 1), "ndf": f.ndf,
                         "converged": bool(f.success)}
        for key, p in f.peaks.items():
            r = RESONANCES[key]
            peaks[key] = dict(p)
            peaks[key].update({
                "pdg_mass": r.mass,
                "rel_diff_permille": (p["mass"] / r.mass - 1) * 1e3,
                "window": name,
            })
    return {"counters": counters, "windows": windows, "peaks": peaks}


def write_json(summary, path):
    Path(path).write_text(json.dumps(summary, indent=2))


def results_table(summary):
    peaks = summary["peaks"]
    rows = ["| Particle | Measured mass (this analysis) | PDG mass | Difference | "
            "Mass resolution σ | Signal events |",
            "|---|---|---|---|---|---|"]
    for key in ORDER:
        if key not in peaks:
            continue
        p = peaks[key]
        measured, pdg = _fmt_mass(key, p)
        if key == "z":
            res = f"{p['sigma_core']:.2f} GeV"
        else:
            res = f"{p['sigma_eff'] * 1e3:.0f} MeV"
        name = {"jpsi": "J/ψ", "psi2s": "ψ(2S)", "ups1s": "Υ(1S)", "ups2s": "Υ(2S)",
                "ups3s": "Υ(3S)", "z": "Z boson"}[key]
        rows.append(f"| {name} | {measured} | {pdg} | {p['rel_diff_permille']:+.2f} ‰ | {res} | "
                    f"{p['yield']:,.0f} |")
    return "\n".join(rows)


def write_results_md(summary, path):
    c = summary["counters"]
    w = summary["windows"]
    text = [
        "# Results",
        "",
        f"Events processed: {c['events']:,}  ",
        f"Events with exactly two muons: {c['two_muons']:,}  ",
        f"Opposite-charge pairs: {c['opposite_sign']:,}  ",
        f"Same-charge pairs: {c['same_sign']:,}",
        "",
        results_table(summary),
        "",
        "Fit quality:",
        "",
    ]
    for name, d in w.items():
        text.append(f"- `{name}`: χ²/ndf = {d['chi2']:.0f}/{d['ndf']} "
                    f"(range {d['fit_range_GeV'][0]}–{d['fit_range_GeV'][1]} GeV)")
    text.append("")
    text.append("Uncertainties are statistical only.")
    Path(path).write_text("\n".join(text) + "\n")


README_TEMPLATE = """\
# Rediscovering particles in CMS Open Data: the dimuon mass spectrum

[![tests](https://github.com/{user}/{repo}/actions/workflows/tests.yml/badge.svg)](https://github.com/{user}/{repo}/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![data](https://img.shields.io/badge/data-CMS%20Open%20Data%20(CC0)-orange)

Using **{n_events}** real proton–proton collision events recorded by the
[CMS experiment](https://cms.cern) at CERN's Large Hadron Collider in 2012,
this project reconstructs the invariant mass of muon pairs and **rediscovers
the known particles that decay into two muons, from the η meson (0.55 GeV) to
the Z boson (91 GeV)**. The masses of six of them are then measured with fits
and compared with the world-average values of the Particle Data Group (PDG).

The whole analysis is plain Python (`uproot`, `awkward`, `numpy`, `scipy`,
`matplotlib`) and is reproducible with one command.

![Dimuon invariant mass spectrum](results/figures/dimuon_spectrum.png)

## Results

{table}

![Measured masses compared with PDG](results/figures/mass_summary.png)

All six masses agree with the PDG values to within **{max_dev} per mille**
(i.e. {max_dev_pct} %), without any detector calibration. Uncertainties are
statistical only. Because the samples are so large, these statistical
uncertainties are tiny, and the remaining differences come mostly from detector
effects (see [Discussion](#discussion)).

## Physics idea

Many particles live far too briefly to be seen directly. Some of them decay
into a muon and an anti-muon (μ⁺μ⁻), which CMS measures very precisely. For
each event with two muons we compute their **invariant mass**

$$
m_{{\\mu\\mu}}^2 = (E_1 + E_2)^2 - |\\vec p_1 + \\vec p_2|^2 ,
$$

with $E = \\sqrt{{|\\vec p|^2 + m_\\mu^2}}$ and the muon momentum obtained from the
detector variables transverse momentum $p_T$, pseudorapidity $\\eta$ and azimuth $\\phi$:

$$
p_x = p_T \\cos\\phi, \\quad p_y = p_T \\sin\\phi, \\quad p_z = p_T \\sinh\\eta .
$$

The invariant mass is the same in every reference frame. If the two muons came
from the decay of a particle X, then $m_{{\\mu\\mu}}$ equals the mass of X, however
fast X was moving. Muon pairs from many decays of the same particle therefore
pile up at the same value and form a **peak** above a smooth background of
unrelated muon pairs.

## Analysis steps

1. **Data:** {n_file} events of the 2012 *DoubleMuParked* dataset (Runs B and C,
   √s = 8 TeV, 11.6 fb⁻¹) in reduced NanoAOD format, read in chunks with `uproot`.
2. **Selection:** exactly two muons per event ({n_two} events), split into
   opposite-charge pairs ({n_os}, the signal sample) and same-charge pairs
   ({n_ss}). A neutral particle cannot decay into two muons of the same
   charge, so the same-charge spectrum shows what pure background looks like:
   it is smooth and has no peaks.
3. **Spectrum:** histogram of $m_{{\\mu\\mu}}$ in 2,500 logarithmic bins from 0.25 to 150 GeV.
4. **Fits** in three mass windows with a binned χ² fit
   (`scipy.optimize.curve_fit`, Poisson uncertainties):
   - J/ψ and ψ(2S), 2.8–4.0 GeV,
   - Υ(1S), Υ(2S), Υ(3S), 8.6–11.4 GeV,
   - Z boson, 84–98 GeV.

   The background is modelled as $\\exp(b_0 + b_1 t + b_2 t^2)$. The quarkonium
   peaks (J/ψ, ψ, Υ) are much narrower than the detector resolution, so their
   shape is the detector response: a Crystal Ball function (Gaussian core plus a
   low-mass tail from photon radiation) plus a wider Gaussian for muons measured
   in the end-caps. Peaks in one window share their shape, with the width
   scaling with the mass. The Z boson has a natural width of 2.5 GeV, so it is
   fitted with a Voigt profile, i.e. a Breit–Wigner (width fixed to the PDG value)
   convolved with a Gaussian detector resolution.

| J/ψ and ψ(2S) | Υ(1S, 2S, 3S) |
|---|---|
| ![J/psi fit](results/figures/fit_jpsi_psi2s.png) | ![Upsilon fit](results/figures/fit_upsilon.png) |

| Z boson | Muon kinematics |
|---|---|
| ![Z fit](results/figures/fit_z.png) | ![Kinematics](results/figures/kinematics.png) |

Fit quality: {fit_quality}.

## Discussion

- **Three Υ states are resolved** although Υ(2S) and Υ(3S) are only 332 MeV
  apart, about {ups_ratio:.0f} times the mass resolution in this region.
- **The mass resolution grows with the mass:** about {res_jpsi:.0f} MeV at the J/ψ
  and {res_ups:.0f} MeV at the Υ(1S), i.e. roughly 1 % of the mass. This is
  expected, because the momentum of a charged particle is measured from the
  curvature of its track in the magnetic field, and straighter (more energetic)
  tracks are measured less precisely in absolute terms.
- **Small mass shifts (at most {max_dev} ‰).** The NanoAOD muon momenta
  have no final momentum-scale calibration. In addition, a muon can radiate a
  photon (final-state radiation), which pulls part of each peak to lower
  masses. Real CMS measurements correct for both effects. Here the statistical
  uncertainties are tiny, so these systematic effects dominate the differences
  from the PDG values. χ²/ndf values above 1 show the same thing: with millions
  of events, even small imperfections of the simple peak models are visible.
- **The same-charge spectrum** (red in the first figure) is smooth and has no
  peaks. This confirms that the peaks come from particles decaying into μ⁺μ⁻.

## Reproduce

```bash
git clone https://github.com/{user}/{repo}.git
cd {repo}
./reproduce.sh          # creates a virtualenv, downloads the data (2.1 GB), runs everything
```

Or step by step:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_data.sh                 # -> data/Run2012BC_DoubleMuParked_Muons.root
python run_analysis.py                     # full analysis (a few minutes)
python run_analysis.py --from-histograms   # re-make fits and plots from results/histograms.npz (seconds)
pytest                                     # unit + end-to-end tests on synthetic data
```

## Repository structure

```
run_analysis.py          command-line entry point
src/dimuon/
  kinematics.py          four-vectors, invariant mass
  processing.py          chunked event loop, selection, histogramming
  fitting.py             peak shapes and binned fits
  plotting.py            figures
  report.py              results tables and this README
  pdg.py                 PDG reference values
tests/                   unit tests and a synthetic-data generator for an end-to-end test
results/                 histograms (.npz), fit results (.json/.md) and figures
```

## Data and credits

- CMS collaboration / S. Wunsch, *DoubleMuParked dataset from 2012 in NanoAOD format
  reduced on muons*, CERN Open Data Portal (2019),
  [doi:10.7483/OPENDATA.CMS.LVG5.QT81](https://doi.org/10.7483/OPENDATA.CMS.LVG5.QT81),
  released under CC0. The event selection follows the CMS open-data outreach example
  [record 12342](https://opendata.cern.ch/record/12342).
- Reference masses: Particle Data Group, *Review of Particle Physics* (2024).

This is an independent educational analysis. It is not an official CMS result.

Author: Gökhan Karahanoğulları, M.Sc. Mathematics student at LMU Munich, {today}.
License: MIT.
"""


def write_readme(summary, path, user, repo):
    c = summary["counters"]
    peaks = summary["peaks"]
    w = summary["windows"]
    names = {"jpsi": "J/ψ + ψ(2S)", "upsilon": "Υ(1S–3S)", "z": "Z"}
    fit_quality = ", ".join(f"χ²/ndf = {d['chi2']:.0f}/{d['ndf']} ({names.get(k, k)})" for k, d in w.items())
    max_dev = max(abs(p["rel_diff_permille"]) for p in peaks.values())
    max_dev = math.ceil(max_dev * 10 + 1e-9) / 10  # round up to 0.1 per mille
    text = README_TEMPLATE.format(
        user=user, repo=repo,
        n_events=f"{c['events']:,}", n_file=f"{c['events']:,}",
        n_two=f"{c['two_muons']:,}", n_os=f"{c['opposite_sign']:,}", n_ss=f"{c['same_sign']:,}",
        table=results_table(summary),
        max_dev=f"{max_dev:.1f}", max_dev_pct=f"{max_dev / 10:.2f}",
        fit_quality=fit_quality,
        ups_ratio=(RESONANCES["ups3s"].mass - RESONANCES["ups2s"].mass) / peaks["ups2s"]["sigma_eff"],
        res_jpsi=peaks["jpsi"]["sigma_eff"] * 1e3, res_ups=peaks["ups1s"]["sigma_eff"] * 1e3,
        today=date.today().strftime("%B %Y"),
    )
    Path(path).write_text(text)
