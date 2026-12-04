"""Reference values from the Particle Data Group (PDG), Review of Particle Physics 2024.

All masses and widths are in GeV.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Resonance:
    key: str          # short identifier used in code and output files
    label: str        # matplotlib (mathtext) label
    mass: float       # PDG mass [GeV]
    mass_err: float   # PDG mass uncertainty [GeV]
    width: float = 0.0  # PDG natural width [GeV] (only needed for the Z)


RESONANCES = {
    "eta":     Resonance("eta", r"$\eta$", 0.547862, 0.000017),
    "rho_omega": Resonance("rho_omega", r"$\rho,\omega$", 0.78266, 0.00013),
    "phi":     Resonance("phi", r"$\phi$", 1.019461, 0.000016),
    "jpsi":    Resonance("jpsi", r"$J/\psi$", 3.096900, 0.000006),
    "psi2s":   Resonance("psi2s", r"$\psi(2S)$", 3.686097, 0.000011),
    "ups1s":   Resonance("ups1s", r"$\Upsilon(1S)$", 9.46040, 0.00010),
    "ups2s":   Resonance("ups2s", r"$\Upsilon(2S)$", 10.02326, 0.00031),
    "ups3s":   Resonance("ups3s", r"$\Upsilon(3S)$", 10.3552, 0.0005),
    "z":       Resonance("z", r"$Z$", 91.1880, 0.0020, width=2.4955),
}

MUON_MASS = 0.1056583755  # GeV
