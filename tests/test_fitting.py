import numpy as np
from scipy.integrate import quad

from dimuon.fitting import fit_quarkonia, fit_z, peak_shape, z_shape
from dimuon.histograms import Hist1D
from dimuon.pdg import RESONANCES


def test_shapes_are_normalised():
    area, _ = quad(lambda x: peak_shape(x, 3.1, 0.03, 1.5, 3.0, 0.7, 2.0), 2.0, 4.0, limit=200)
    assert abs(area - 1) < 1e-3
    area, _ = quad(lambda x: z_shape(x, 91.19, 1.5, 1.25), 0, 200, limit=500)
    assert abs(area - 1) < 1e-2  # Breit-Wigner tails extend far


def _toy_hist(low, high, nbins, peaks, sigma, n_bkg, slope, seed):
    """Sample a toy spectrum: Gaussian peaks plus an exponential background."""
    rng = np.random.default_rng(seed)
    h = Hist1D.linear(low, high, nbins)
    bkg = low - np.log(1 - rng.random(n_bkg) * (1 - np.exp(-slope * (high - low)))) / slope
    h.fill(bkg)
    for mass, n in peaks:
        h.fill(rng.normal(mass, sigma * mass / peaks[0][0], n))
    return h


def test_upsilon_fit_recovers_masses():
    true = [(9.4604, 60000), (10.0233, 20000), (10.3552, 10000)]
    h = _toy_hist(8.0, 12.0, 200, true, 0.08, 400000, 0.6, seed=1)
    res = fit_quarkonia(h, "toy", (8.6, 11.4), ["ups1s", "ups2s", "ups3s"], 0.09)
    for key, (mass, n) in zip(["ups1s", "ups2s", "ups3s"], true):
        p = res.peaks[key]
        assert abs(p["mass"] - mass) < 5 * p["mass_err"]
        assert abs(p["yield"] - n) < 5 * p["yield_err"]
    assert res.chi2_ndf < 1.5


def test_jpsi_fit_recovers_mass():
    true = [(3.0969, 200000), (3.6861, 8000)]
    h = _toy_hist(2.6, 4.2, 320, true, 0.03, 500000, 1.0, seed=2)
    res = fit_quarkonia(h, "toy", (2.8, 4.0), ["jpsi", "psi2s"], 0.035)
    for key, (mass, _) in zip(["jpsi", "psi2s"], true):
        assert abs(res.peaks[key]["mass"] - mass) < 5 * res.peaks[key]["mass_err"]


def test_z_fit_recovers_mass():
    rng = np.random.default_rng(3)
    z = RESONANCES["z"]
    m = z.mass + 0.5 * z.width * np.tan(np.pi * (rng.random(300000) - 0.5))
    m = m + rng.normal(0, 1.5, m.size)
    h = Hist1D.linear(60, 120, 240)
    h.fill(m)
    h.fill(rng.uniform(60, 120, 20000))
    res = fit_z(h)
    p = res.peaks["z"]
    assert abs(p["mass"] - z.mass) < 5 * p["mass_err"]
    assert abs(p["sigma_core"] - 1.5) < 0.1
