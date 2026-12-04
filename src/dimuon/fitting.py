"""Binned least-squares fits of resonance peaks on top of a smooth background.

Model for each mass window:

    expected counts in bin i = background(m_i) + sum_k  Y_k * shape_k(m_i) * (bin width)

* ``Y_k``      number of signal events in peak k (the "yield")
* ``shape_k``  normalised peak shape (integral = 1)
* background   exp(b0 + b1 t + b2 t^2), with t the mass rescaled to [-1, 1]

Peak shapes
-----------
* Quarkonia (J/psi, psi(2S), Upsilon(nS)): their natural widths (< 0.1 MeV) are
  far below the detector resolution, so the peak shape *is* the detector
  response. We use a Crystal Ball function (Gaussian core + power-law tail on
  the low-mass side, caused by photon radiation from the muons) plus a wider
  Gaussian (muons in the detector end-caps are measured less precisely than in
  the central barrel). All peaks in a window share the shape parameters; the
  width scales with the mass, because the momentum resolution is relative.
* Z boson: natural width 2.5 GeV, comparable to the resolution, so the shape
  is a Voigt profile = Breit-Wigner (natural line shape) convolved with a
  Gaussian (detector). The Breit-Wigner width is fixed to the PDG value.

The fit minimises chi^2 = sum_i (N_i - expected_i)^2 / N_i (Poisson errors).
Quoted uncertainties are statistical only.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
from scipy.stats import crystalball, norm

from .pdg import RESONANCES


# --------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------

def peak_shape(x, mu, sigma, alpha, n, frac, k):
    """Crystal Ball core (fraction ``frac``) + wider Gaussian (width k*sigma). Integral = 1."""
    core = crystalball.pdf(x, alpha, n, loc=mu, scale=sigma)
    wide = norm.pdf(x, loc=mu, scale=k * sigma)
    return frac * core + (1.0 - frac) * wide


def z_shape(x, mu, sigma, gamma):
    """Voigt profile (Breit-Wigner of half-width gamma convolved with Gaussian sigma). Integral = 1."""
    return voigt_profile(x - mu, sigma, gamma)


def fwhm(fn, center, scale):
    """Numerical full width at half maximum of a single-peaked function."""
    x = np.linspace(center - 15 * scale, center + 15 * scale, 30001)
    y = fn(x)
    above = x[y >= 0.5 * y.max()]
    return float(above[-1] - above[0])


# --------------------------------------------------------------------------
# Generic machinery
# --------------------------------------------------------------------------

@dataclass
class Param:
    name: str
    value: float
    lower: float = -np.inf
    upper: float = np.inf
    fixed: bool = False


@dataclass
class FitResult:
    window: str
    fit_range: tuple
    values: dict
    errors: dict
    chi2: float
    ndf: int
    success: bool
    model: object = None           # callable(x, values) -> counts per bin (needs bin width)
    components: dict = field(default_factory=dict)  # name -> callable(x, values, width)
    peaks: dict = field(default_factory=dict)        # per-resonance summary

    @property
    def chi2_ndf(self):
        return self.chi2 / max(self.ndf, 1)


def _clip_into(p):
    lo = p.lower if np.isfinite(p.lower) else p.value - 1e9
    hi = p.upper if np.isfinite(p.upper) else p.value + 1e9
    eps = 1e-9 * max(1.0, abs(hi - lo))
    return float(np.clip(p.value, lo + eps, hi - eps))


def least_squares_fit(x, width, counts, model, params):
    """Fit ``model(x, width, values_dict)`` to ``counts``. Returns (values, errors, chi2, ndf)."""
    free = [p for p in params if not p.fixed]
    fixed = {p.name: p.value for p in params if p.fixed}
    sigma = np.sqrt(np.maximum(counts, 1.0))

    def f(_x, *v):
        values = dict(fixed)
        values.update({p.name: val for p, val in zip(free, v)})
        return model(_x, width, values)

    p0 = [_clip_into(p) for p in free]
    lower = [p.lower for p in free]
    upper = [p.upper for p in free]
    popt, pcov = curve_fit(f, x, counts, p0=p0, sigma=sigma, absolute_sigma=True,
                           bounds=(lower, upper), method="trf", x_scale="jac", maxfev=200000)
    values = dict(fixed)
    values.update({p.name: float(v) for p, v in zip(free, popt)})
    errs = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    errors = {p.name: 0.0 for p in params}
    errors.update({p.name: float(e) for p, e in zip(free, errs)})
    resid = (counts - f(x, *popt)) / sigma
    return values, errors, float(np.sum(resid**2)), int(len(counts) - len(free))


# --------------------------------------------------------------------------
# Background helpers
# --------------------------------------------------------------------------

def _t(x, lo, hi):
    return (2.0 * x - (lo + hi)) / (hi - lo)


def _background(x, values, lo, hi):
    t = _t(x, lo, hi)
    expo = values["b0"] + values["b1"] * t + values.get("b2", 0.0) * t**2
    return np.exp(np.clip(expo, -700, 700))


def _sideband_guess(x, counts, lo, hi, exclude, degree):
    keep = np.ones_like(x, dtype=bool)
    for a, b in exclude:
        keep &= (x < a) | (x > b)
    keep &= counts > 0
    if keep.sum() < degree + 2:  # not enough sideband: use everything
        keep = counts > 0
    t = _t(x[keep], lo, hi)
    coeffs = np.polyfit(t, np.log(counts[keep]), degree, w=np.sqrt(counts[keep]))
    coeffs = coeffs[::-1]  # lowest order first
    out = {"b0": coeffs[0], "b1": coeffs[1]}
    out["b2"] = coeffs[2] if degree >= 2 else 0.0
    return out


# --------------------------------------------------------------------------
# Quarkonium windows (J/psi + psi(2S), Upsilon(1S,2S,3S))
# --------------------------------------------------------------------------

def fit_quarkonia(hist, window_name, fit_range, peak_keys, sigma_guess):
    lo, hi = fit_range
    x, width, counts = hist.slice(lo, hi)
    res = [RESONANCES[k] for k in peak_keys]
    m_ref = res[0].mass

    # Bounds on each peak position: never wander into a neighbouring peak.
    sep = [min([abs(r.mass - o.mass) for o in res if o is not r] + [np.inf]) for r in res]
    half_range = [min(8 * sigma_guess * r.mass / m_ref, 0.4 * s) for r, s in zip(res, sep)]

    exclude = [(r.mass - 6 * sigma_guess * r.mass / m_ref, r.mass + 4 * sigma_guess * r.mass / m_ref)
               for r in res]
    bkg0 = _sideband_guess(x, counts, lo, hi, exclude, degree=2)
    bkg_vals = _background(x, bkg0, lo, hi)

    def model(xx, w, v):
        total = _background(xx, v, lo, hi)
        mu0 = v["mu_0"]
        for i in range(len(res)):
            s = v["sigma"] * v[f"mu_{i}"] / mu0
            total = total + v[f"N_{i}"] * w * peak_shape(xx, v[f"mu_{i}"], s, v["alpha"], v["n"],
                                                         v["frac"], v["k"])
        return total

    def make_params(stage, start=None):
        start = start or {}
        g = lambda name, default: start.get(name, default)  # noqa: E731
        ps = [Param("b0", g("b0", bkg0["b0"]), fixed=(stage == 1)),
              Param("b1", g("b1", bkg0["b1"]), fixed=(stage == 1)),
              Param("b2", g("b2", bkg0["b2"]), fixed=(stage == 1)),
              Param("sigma", g("sigma", sigma_guess), 0.2 * sigma_guess, 5 * sigma_guess)]
        if stage == 1:  # pure Gaussian peaks, background frozen to the sideband estimate
            ps += [Param("alpha", 10.0, fixed=True), Param("n", 10.0, fixed=True),
                   Param("frac", 1.0, fixed=True), Param("k", 2.0, fixed=True)]
        else:
            ps += [Param("alpha", g("alpha", 1.5), 0.3, 10.0), Param("n", g("n", 3.0), 1.05, 100.0),
                   Param("frac", g("frac", 0.7), 0.05, 1.0), Param("k", g("k", 2.0), 1.0, 6.0)]
        for i, r in enumerate(res):
            win = np.abs(x - r.mass) < 3 * sigma_guess * r.mass / m_ref
            if stage == 1:
                excess = counts - bkg_vals
                near = np.abs(x - r.mass) < half_range[i]
                mu_start = x[near][np.argmax(excess[near])] if near.any() else r.mass
                n_start = max(float(excess[win].sum()) / 0.95, 1.0)
            else:
                mu_start, n_start = start[f"mu_{i}"], start[f"N_{i}"]
            ps.append(Param(f"mu_{i}", mu_start, r.mass - half_range[i], r.mass + half_range[i]))
            ps.append(Param(f"N_{i}", n_start, 0.0, np.inf))
        return ps

    v1, e1, chi1, ndf1 = least_squares_fit(x, width, counts, model, make_params(1))
    try:
        values, errors, chi2, ndf = least_squares_fit(x, width, counts, model, make_params(2, v1))
        success = True
    except (RuntimeError, ValueError):
        values, errors, chi2, ndf, success = v1, e1, chi1, ndf1, False

    result = FitResult(window_name, fit_range, values, errors, chi2, ndf, success, model=model)
    result.components["background"] = lambda xx, w, v=values: _background(xx, v, lo, hi)
    for i, r in enumerate(res):
        s_i = values["sigma"] * values[f"mu_{i}"] / values["mu_0"]
        s_i_err = errors["sigma"] * values[f"mu_{i}"] / values["mu_0"]

        def comp(xx, w, v=values, i=i, s=s_i):
            return v[f"N_{i}"] * w * peak_shape(xx, v[f"mu_{i}"], s, v["alpha"], v["n"], v["frac"], v["k"])

        shape_fn = lambda xx, v=values, i=i, s=s_i: peak_shape(  # noqa: E731
            xx, v[f"mu_{i}"], s, v["alpha"], v["n"], v["frac"], v["k"])
        result.components[r.key] = comp
        result.peaks[r.key] = {
            "mass": values[f"mu_{i}"], "mass_err": errors[f"mu_{i}"],
            "sigma_core": s_i, "sigma_core_err": s_i_err,
            "sigma_eff": fwhm(shape_fn, values[f"mu_{i}"], s_i) / 2.3548,
            "yield": values[f"N_{i}"], "yield_err": errors[f"N_{i}"],
        }
    return result


# --------------------------------------------------------------------------
# Z boson window
# --------------------------------------------------------------------------

def fit_z(hist, fit_range=(84.0, 98.0), sigma_guess=1.5):
    lo, hi = fit_range
    x, width, counts = hist.slice(lo, hi)
    z = RESONANCES["z"]
    gamma = z.width / 2.0  # Breit-Wigner half width at half maximum

    # The window is dominated by the Z itself, so the "sidebands" still contain
    # the peak tails: take a fraction of that estimate as the starting value.
    bkg0 = _sideband_guess(x, counts, lo, hi, [(87.0, 95.0)], degree=1)
    bkg0["b0"] += np.log(0.3)
    excess = counts - _background(x, bkg0, lo, hi)
    n_start = max(float(excess.sum()), 1.0)
    mu_start = float(x[np.argmax(excess)])

    def model(xx, w, v):
        return _background(xx, v, lo, hi) + v["N"] * w * z_shape(xx, v["mu"], v["sigma"], gamma)

    params = [Param("b0", bkg0["b0"]), Param("b1", bkg0["b1"]), Param("b2", 0.0, fixed=True),
              Param("mu", mu_start, z.mass - 3.0, z.mass + 3.0),
              Param("sigma", sigma_guess, 0.05, 6.0),
              Param("N", n_start, 0.0, np.inf)]
    values, errors, chi2, ndf = least_squares_fit(x, width, counts, model, params)

    result = FitResult("os_z", fit_range, values, errors, chi2, ndf, True, model=model)
    result.components["background"] = lambda xx, w, v=values: _background(xx, v, lo, hi)
    result.components["z"] = lambda xx, w, v=values: v["N"] * w * z_shape(xx, v["mu"], v["sigma"], gamma)
    result.peaks["z"] = {
        "mass": values["mu"], "mass_err": errors["mu"],
        "sigma_core": values["sigma"], "sigma_core_err": errors["sigma"],
        "sigma_eff": values["sigma"],
        "yield": values["N"], "yield_err": errors["N"],
    }
    return result


def run_all_fits(hists):
    return {
        "jpsi": fit_quarkonia(hists["os_jpsi"], "os_jpsi", (2.80, 4.00), ["jpsi", "psi2s"], 0.035),
        "upsilon": fit_quarkonia(hists["os_upsilon"], "os_upsilon", (8.60, 11.40),
                                 ["ups1s", "ups2s", "ups3s"], 0.090),
        "z": fit_z(hists["os_z"]),
    }
