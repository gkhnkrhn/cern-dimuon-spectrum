"""Generate a small synthetic NanoAOD-like file with the same branches as the CMS file.

Used by the test-suite (and the GitHub Actions CI) to run the full pipeline
without downloading 2 GB of real data. The physics is simplified but realistic
enough to test the fits: resonances at their PDG masses, a falling continuum,
eta-dependent momentum resolution and a low-side radiative tail.
"""

import awkward as ak
import numpy as np
import uproot

from dimuon.pdg import MUON_MASS, RESONANCES

# Fraction of opposite-sign two-muon events that come from each resonance
SIGNAL_FRACTIONS = {
    "eta": 0.002, "rho_omega": 0.004, "phi": 0.005,
    "jpsi": 0.060, "psi2s": 0.004,
    "ups1s": 0.012, "ups2s": 0.004, "ups3s": 0.002,
    "z": 0.010,
}


def _continuum_masses(rng, n, low=0.25, high=150.0, power=1.8):
    """Sample m from p(m) ~ m^-power between low and high."""
    a = 1.0 - power
    u = rng.random(n)
    return (low**a + u * (high**a - low**a)) ** (1.0 / a)


def _decay(rng, masses):
    """Two-body decay X -> mu mu with the parent produced at random pT and rapidity."""
    n = len(masses)
    pt_parent = rng.gamma(2.0, 4.0 + 0.1 * masses)
    y = rng.uniform(-2.2, 2.2, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    mt = np.sqrt(masses**2 + pt_parent**2)
    P = np.stack([mt * np.cosh(y), pt_parent * np.cos(phi), pt_parent * np.sin(phi), mt * np.sinh(y)], 1)

    # isotropic decay in the rest frame
    pstar = np.sqrt(np.clip(masses**2 / 4 - MUON_MASS**2, 1e-12, None))
    cost = rng.uniform(-1, 1, n)
    sint = np.sqrt(1 - cost**2)
    ph = rng.uniform(-np.pi, np.pi, n)
    p_rest = np.stack([pstar * sint * np.cos(ph), pstar * sint * np.sin(ph), pstar * cost], 1)
    e_rest = np.sqrt(pstar**2 + MUON_MASS**2)

    beta = P[:, 1:] / P[:, :1]
    b2 = np.sum(beta**2, 1, keepdims=True)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    muons = []
    for sign in (+1, -1):
        p = sign * p_rest
        bp = np.sum(beta * p, 1, keepdims=True)
        e = gamma * (e_rest[:, None] + bp)
        p_lab = p + ((gamma - 1.0) * bp / np.where(b2 > 0, b2, 1.0) + gamma * e_rest[:, None]) * beta
        muons.append(np.concatenate([e, p_lab], 1))
    return muons


def _to_pt_eta_phi(v):
    px, py, pz = v[:, 1], v[:, 2], v[:, 3]
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / pt), np.arctan2(py, px)


def _smear(rng, pt, eta):
    res = np.where(np.abs(eta) < 0.9, 0.010, 0.025)
    res = np.where(rng.random(len(pt)) < 0.05, 3 * res, res)
    pt = pt * (1 + res * rng.standard_normal(len(pt)))
    fsr = rng.random(len(pt)) < 0.08
    pt = np.where(fsr, pt * (1 - np.clip(rng.exponential(0.03, len(pt)), 0, 0.5)), pt)
    return np.abs(pt)


def generate(path, n_events=200_000, seed=1):
    rng = np.random.default_rng(seed)
    n_two = int(0.5 * n_events)
    n_os = int(0.78 * n_two)
    n_ss = n_two - n_os
    n_other = n_events - n_two

    keys = list(SIGNAL_FRACTIONS)
    frac = np.array([SIGNAL_FRACTIONS[k] for k in keys])
    choice = rng.choice(len(keys) + 1, size=n_os, p=np.append(frac, 1 - frac.sum()))
    m_os = _continuum_masses(rng, n_os)
    for i, k in enumerate(keys):
        sel = choice == i
        r = RESONANCES[k]
        if k == "z":
            m_os[sel] = r.mass + 0.5 * r.width * np.tan(np.pi * (rng.random(sel.sum()) - 0.5))
        else:
            m_os[sel] = r.mass
    m_os = np.clip(m_os, 0.22, 500)
    m_ss = _continuum_masses(rng, n_ss)

    pts, etas, phis, charges = [], [], [], []
    for m, os_pair in ((m_os, True), (m_ss, False)):
        mu1, mu2 = _decay(rng, m)
        pt1, eta1, phi1 = _to_pt_eta_phi(mu1)
        pt2, eta2, phi2 = _to_pt_eta_phi(mu2)
        pt1, pt2 = _smear(rng, pt1, eta1), _smear(rng, pt2, eta2)
        q1 = rng.choice([-1, 1], len(m))
        q2 = -q1 if os_pair else q1
        pts.append(np.stack([pt1, pt2], 1))
        etas.append(np.stack([eta1, eta2], 1))
        phis.append(np.stack([phi1, phi2], 1))
        charges.append(np.stack([q1, q2], 1))

    # events with 1, 3 or 4 muons (ignored by the selection, but must be skipped correctly)
    n_mu = rng.choice([1, 3, 4], n_other, p=[0.8, 0.15, 0.05])
    tot = int(n_mu.sum())
    other = {
        "pt": rng.exponential(8.0, tot) + 2, "eta": rng.uniform(-2.4, 2.4, tot),
        "phi": rng.uniform(-np.pi, np.pi, tot), "charge": rng.choice([-1, 1], tot),
    }

    two = {
        "pt": np.concatenate(pts), "eta": np.concatenate(etas),
        "phi": np.concatenate(phis), "charge": np.concatenate(charges),
    }
    counts = np.concatenate([np.full(len(two["pt"]), 2), n_mu])
    flat = {k: np.concatenate([two[k].ravel(), other[k]]) for k in two}
    muon = ak.zip({
        "pt": ak.unflatten(flat["pt"].astype(np.float32), counts),
        "eta": ak.unflatten(flat["eta"].astype(np.float32), counts),
        "phi": ak.unflatten(flat["phi"].astype(np.float32), counts),
        "mass": ak.unflatten(np.full(len(flat["pt"]), MUON_MASS, np.float32), counts),
        "charge": ak.unflatten(flat["charge"].astype(np.int32), counts),
    })
    muon = muon[rng.permutation(len(counts))]  # shuffle the event order
    with uproot.recreate(path) as f:
        tree = f.mktree("Events", {"Muon": muon.type.content},
                        counter_name=lambda counted: "n" + counted,
                        field_name=lambda outer, inner: f"{outer}_{inner}")
        tree.extend({"Muon": muon})
    return path


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic.root"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    generate(out, n)
    print("wrote", out)
