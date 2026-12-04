"""Relativistic kinematics of two-muon systems.

Collider experiments describe a particle's momentum with three numbers:

* ``pt``  - transverse momentum: momentum perpendicular to the beam axis [GeV]
* ``eta`` - pseudorapidity: an angle variable, eta = -ln(tan(theta / 2)),
            where theta is the polar angle measured from the beam axis
* ``phi`` - azimuthal angle around the beam axis [rad]

Together with the particle mass ``m`` this fixes the four-momentum (E, px, py, pz).
"""

import numpy as np


def to_cartesian(pt, eta, phi, mass):
    """Convert (pt, eta, phi, m) into the four-momentum components (E, px, py, pz)."""
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return energy, px, py, pz


def invariant_mass(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2):
    """Invariant mass of a two-particle system.

    If both particles come from the decay of one parent particle X -> mu+ mu-,
    this equals the mass of X, whatever the speed and direction of X:

        M^2 = (E1 + E2)^2 - |p1 + p2|^2

    The calculation is done in double precision: for light parents with fast
    muons, E^2 and |p|^2 are large and almost equal, and single precision
    would lose most of the significant digits of their difference.
    """
    e1, px1, py1, pz1 = to_cartesian(pt1, eta1, phi1, m1)
    e2, px2, py2, pz2 = to_cartesian(pt2, eta2, phi2, m2)
    m2_sq = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.clip(m2_sq, 0.0, None))


def pair_pt(pt1, phi1, pt2, phi2):
    """Transverse momentum of the two-particle system (vector sum in the transverse plane)."""
    pt1 = np.asarray(pt1, dtype=np.float64)
    pt2 = np.asarray(pt2, dtype=np.float64)
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    return np.hypot(px, py)
