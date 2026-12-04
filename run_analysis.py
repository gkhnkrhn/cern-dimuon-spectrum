#!/usr/bin/env python3
"""Dimuon mass spectrum analysis of CMS Open Data (2012, sqrt(s) = 8 TeV).

Usage:
    python run_analysis.py                       # full analysis on data/Run2012BC_DoubleMuParked_Muons.root
    python run_analysis.py --max-events 2000000  # quick look at the first 2 M events
    python run_analysis.py --from-histograms     # skip the event loop, re-do fits and plots
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from dimuon import plotting, report  # noqa: E402
from dimuon.fitting import run_all_fits  # noqa: E402
from dimuon.histograms import load_histograms, save_histograms  # noqa: E402

DEFAULT_INPUT = ROOT_DIR / "data" / "Run2012BC_DoubleMuParked_Muons.root"
EXPECTED_EVENTS = 61_540_413


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="NanoAOD ROOT file")
    ap.add_argument("--outdir", type=Path, default=ROOT_DIR / "results", help="output directory")
    ap.add_argument("--max-events", type=int, default=None, help="process only the first N events")
    ap.add_argument("--from-histograms", action="store_true",
                    help="load results/histograms.npz instead of reading the ROOT file")
    ap.add_argument("--readme", type=Path, default=None,
                    help="also (re)write the repository README at this path")
    ap.add_argument("--github-user", default="gkhnkrhn")
    ap.add_argument("--github-repo", default="cern-dimuon-spectrum")
    args = ap.parse_args()

    outdir = args.outdir
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    hist_file = outdir / "histograms.npz"

    if args.from_histograms:
        print(f"[1/4] Loading histograms from {hist_file}")
        hists, counters = load_histograms(hist_file)
    else:
        from dimuon.processing import process_file

        if not args.input.exists():
            sys.exit(f"Input file not found: {args.input}\nRun ./scripts/download_data.sh first.")
        print(f"[1/4] Event loop over {args.input.name}")
        hists, counters = process_file(args.input, max_events=args.max_events)
        if args.max_events is None and counters["events_in_file"] != EXPECTED_EVENTS:
            print(f"  note: file has {counters['events_in_file']:,} events "
                  f"(the full CMS file has {EXPECTED_EVENTS:,})")
        save_histograms(hist_file, hists, counters)

    print(f"  events: {counters['events']:,} | two muons: {counters['two_muons']:,} | "
          f"opposite charge: {counters['opposite_sign']:,} | same charge: {counters['same_sign']:,}")

    print("[2/4] Fitting resonances")
    fits = run_all_fits(hists)
    summary = report.collect(fits, counters)
    for key, p in summary["peaks"].items():
        print(f"  {key:6s} m = {p['mass']:.5f} ± {p['mass_err']:.5f} GeV   "
              f"(PDG {p['pdg_mass']:.5f}, {p['rel_diff_permille']:+.2f} per mille)")
    for name, w in summary["windows"].items():
        flag = "" if w["converged"] else "   (full model did not converge, simple model used)"
        print(f"  {name:8s} chi2/ndf = {w['chi2']:.0f}/{w['ndf']}{flag}")

    print("[3/4] Making figures")
    plotting.plot_spectrum(hists["os_full"], hists["ss_full"], figdir / "dimuon_spectrum.png")
    plotting.plot_fit(hists["os_jpsi"], fits["jpsi"], figdir / "fit_jpsi_psi2s.png",
                      r"$J/\psi$ and $\psi(2S)$", ["jpsi", "psi2s"], logy=True, unit_scale=1e3, unit="MeV")
    plotting.plot_fit(hists["os_upsilon"], fits["upsilon"], figdir / "fit_upsilon.png",
                      r"$\Upsilon(1S)$, $\Upsilon(2S)$, $\Upsilon(3S)$", ["ups1s", "ups2s", "ups3s"],
                      unit_scale=1e3, unit="MeV")
    plotting.plot_fit(hists["os_z"], fits["z"], figdir / "fit_z.png", r"$Z$ boson", ["z"])
    plotting.plot_kinematics(hists, figdir / "kinematics.png")
    plotting.plot_mass_summary(summary["peaks"], figdir / "mass_summary.png")

    print("[4/4] Writing results")
    report.write_json(summary, outdir / "results.json")
    report.write_results_md(summary, outdir / "results.md")
    if args.readme:
        report.write_readme(summary, args.readme, args.github_user, args.github_repo)
        print(f"  README written to {args.readme}")
    print(f"Done. Figures in {figdir}")


if __name__ == "__main__":
    main()
