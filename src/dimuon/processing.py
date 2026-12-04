"""Event loop: read the NanoAOD file in chunks, select muon pairs, fill histograms."""

import time

import awkward as ak
import numpy as np
import uproot

from .histograms import Hist1D
from .kinematics import invariant_mass, pair_pt

BRANCHES = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]

# Mass windows used for the resonance fits (GeV). Fine binning, well below
# the detector resolution at each peak.
FIT_WINDOWS = {
    "os_jpsi": (2.6, 4.2, 320),       # 5 MeV bins
    "os_upsilon": (8.0, 12.0, 200),   # 20 MeV bins
    "os_z": (60.0, 120.0, 240),       # 250 MeV bins
}


def book_histograms():
    hists = {
        # Full spectrum, logarithmic bins from 0.25 GeV to 150 GeV
        "os_full": Hist1D.logarithmic(0.25, 150.0, 2500),
        "ss_full": Hist1D.logarithmic(0.25, 150.0, 2500),
        # Muon and dimuon kinematics (opposite-sign pairs)
        "mu_pt": Hist1D.linear(0.0, 100.0, 200),
        "mu_eta": Hist1D.linear(-2.5, 2.5, 100),
        "mu_phi": Hist1D.linear(-np.pi, np.pi, 72),
        "dimu_pt": Hist1D.linear(0.0, 100.0, 200),
    }
    for name, (low, high, nbins) in FIT_WINDOWS.items():
        hists[name] = Hist1D.linear(low, high, nbins)
    return hists


def _pairs(chunk, mask):
    """Return a dict of (n, 2) numpy arrays for the selected two-muon events."""
    out = {}
    for b in ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]:
        arr = ak.to_regular(chunk[b][mask], axis=1)
        out[b] = ak.to_numpy(arr)
    return out


def process_file(path, max_events=None, step_size="200 MB", verbose=True):
    """Run the event selection over ``path`` and return (histograms, counters).

    Selection (identical to the CMS open-data outreach analysis):
      1. exactly two muons in the event
      2. the two muons have opposite electric charge (mu+ mu-)
    Same-sign pairs (mu+ mu+ or mu- mu-) are kept separately: they cannot come
    from the decay of a neutral particle and show the combinatorial background.
    """
    hists = book_histograms()
    counters = {"events": 0, "two_muons": 0, "opposite_sign": 0, "same_sign": 0}

    tree = uproot.open(path)["Events"]
    n_total = tree.num_entries if max_events is None else min(max_events, tree.num_entries)
    counters["events_in_file"] = int(tree.num_entries)

    t0 = time.time()
    for chunk in tree.iterate(BRANCHES, entry_stop=n_total, step_size=step_size, library="ak"):
        n_chunk = len(chunk)
        counters["events"] += n_chunk

        two = chunk["nMuon"] == 2
        p = _pairs(chunk, two)
        counters["two_muons"] += len(p["Muon_pt"])

        mass = invariant_mass(
            p["Muon_pt"][:, 0], p["Muon_eta"][:, 0], p["Muon_phi"][:, 0], p["Muon_mass"][:, 0],
            p["Muon_pt"][:, 1], p["Muon_eta"][:, 1], p["Muon_phi"][:, 1], p["Muon_mass"][:, 1],
        )
        opposite = p["Muon_charge"][:, 0] != p["Muon_charge"][:, 1]
        counters["opposite_sign"] += int(opposite.sum())
        counters["same_sign"] += int((~opposite).sum())

        m_os = mass[opposite]
        hists["os_full"].fill(m_os)
        hists["ss_full"].fill(mass[~opposite])
        for name in FIT_WINDOWS:
            hists[name].fill(m_os)

        hists["mu_pt"].fill(p["Muon_pt"][opposite].ravel())
        hists["mu_eta"].fill(p["Muon_eta"][opposite].ravel())
        hists["mu_phi"].fill(p["Muon_phi"][opposite].ravel())
        hists["dimu_pt"].fill(pair_pt(p["Muon_pt"][opposite, 0], p["Muon_phi"][opposite, 0],
                                      p["Muon_pt"][opposite, 1], p["Muon_phi"][opposite, 1]))

        if verbose:
            done = counters["events"]
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-9)
            eta_s = (n_total - done) / max(rate, 1e-9)
            print(f"\r  processed {done:>11,} / {n_total:,} events "
                  f"({100 * done / n_total:5.1f} %)  ~{eta_s / 60:4.1f} min left", end="", flush=True)
    if verbose:
        print(f"\n  done in {(time.time() - t0) / 60:.1f} min")
    counters["processing_seconds"] = round(time.time() - t0, 1)
    return hists, counters
