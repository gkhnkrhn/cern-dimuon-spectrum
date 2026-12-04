import numpy as np
import pytest

from dimuon.kinematics import invariant_mass, pair_pt, to_cartesian
from dimuon.pdg import MUON_MASS


def test_back_to_back_muons():
    # Two muons with momentum p flying in opposite directions: M = 2 * sqrt(p^2 + m^2)
    p = 45.0
    m = invariant_mass(p, 0.0, 0.0, MUON_MASS, p, 0.0, np.pi, MUON_MASS)
    assert m == pytest.approx(2 * np.sqrt(p**2 + MUON_MASS**2), rel=1e-12)


def test_massless_formula():
    # For massless particles: M^2 = 2 pt1 pt2 (cosh(d_eta) - cos(d_phi))
    rng = np.random.default_rng(0)
    pt1, pt2 = rng.uniform(1, 50, 1000), rng.uniform(1, 50, 1000)
    eta1, eta2 = rng.uniform(-2.4, 2.4, 1000), rng.uniform(-2.4, 2.4, 1000)
    phi1, phi2 = rng.uniform(-np.pi, np.pi, 1000), rng.uniform(-np.pi, np.pi, 1000)
    m = invariant_mass(pt1, eta1, phi1, 0.0, pt2, eta2, phi2, 0.0)
    expected = np.sqrt(2 * pt1 * pt2 * (np.cosh(eta1 - eta2) - np.cos(phi1 - phi2)))
    np.testing.assert_allclose(m, expected, rtol=1e-9)


def test_invariant_under_boost_and_rotation():
    # Shifting both pseudorapidities by the same amount is a Lorentz boost along
    # the beam axis (exact for massless particles); rotating both phi is a rotation.
    args = (20.0, 0.3, 1.0, 0.0, 15.0, -0.8, -2.0)
    m0 = invariant_mass(*args, 0.0)
    m_boost = invariant_mass(20.0, 1.3, 1.0, 0.0, 15.0, 0.2, -2.0, 0.0)
    m_rot = invariant_mass(20.0, 0.3, 1.7, 0.0, 15.0, -0.8, -1.3, 0.0)
    assert m_boost == pytest.approx(m0, rel=1e-12)
    assert m_rot == pytest.approx(m0, rel=1e-12)


def test_low_mass_precision_with_float32_input():
    # A light parent (eta meson) with fast muons: float32 inputs must still give
    # a precise mass because the calculation is done in float64.
    pt = np.float32(30.0)
    m = invariant_mass(pt, np.float32(0.5), np.float32(0.0), np.float32(MUON_MASS),
                       pt, np.float32(0.5), np.float32(0.0153), np.float32(MUON_MASS))
    m64 = invariant_mass(30.0, 0.5, 0.0, MUON_MASS, 30.0, 0.5, float(np.float32(0.0153)), MUON_MASS)
    assert m == pytest.approx(m64, rel=1e-5)


def test_cartesian_and_pair_pt():
    e, px, py, pz = to_cartesian(10.0, 0.0, np.pi / 2, 0.0)
    assert (e, px, py, pz) == pytest.approx((10.0, 0.0, 10.0, 0.0), abs=1e-12)
    assert pair_pt(10.0, 0.0, 10.0, np.pi) == pytest.approx(0.0, abs=1e-12)
    assert pair_pt(10.0, 0.0, 10.0, 0.0) == pytest.approx(20.0)
