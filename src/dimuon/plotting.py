"""Figures for the dimuon analysis."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pdg import RESONANCES  # noqa: E402

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13, "legend.fontsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "savefig.dpi": 150, "figure.dpi": 100,
})

DATA_LABEL = "CMS Open Data 2012 (Run B+C)"
ENERGY_LABEL = r"$\sqrt{s}$ = 8 TeV, $L_\mathrm{int}$ = 11.6 fb$^{-1}$"
OS_COLOR = "#1f4e9c"
SS_COLOR = "#d1495b"
PEAK_COLORS = ["#2a9d8f", "#e9a23b", "#8e5ea2"]


def _header(ax, extra=None, y=0.97):
    ax.text(0.02, y, DATA_LABEL, transform=ax.transAxes, fontweight="bold", va="top")
    ax.text(0.02, y - 0.055, ENERGY_LABEL, transform=ax.transAxes, va="top")
    if extra:
        ax.text(0.02, y - 0.11, extra, transform=ax.transAxes, va="top", fontsize=11)


def plot_spectrum(os_hist, ss_hist, path):
    """The full dimuon invariant-mass spectrum with labelled resonances."""
    fig, ax = plt.subplots(figsize=(11, 7))
    edges = os_hist.edges
    ax.stairs(os_hist.counts, edges, color=OS_COLOR, lw=1.0, fill=False,
              label=r"opposite charge $\mu^+\mu^-$")
    ax.fill_between(edges[:-1], os_hist.counts, step="post", color=OS_COLOR, alpha=0.15, lw=0)
    ax.stairs(ss_hist.counts, edges, color=SS_COLOR, lw=1.0,
              label=r"same charge $\mu^\pm\mu^\pm$ (background)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(edges[0], edges[-1])
    positive = os_hist.counts[os_hist.counts > 0]
    ymin = max(0.5, positive.min() if positive.size else 1.0)
    ymax = os_hist.counts.max() * 30 if os_hist.counts.max() > 0 else 10
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"Dimuon invariant mass $m_{\mu\mu}$ [GeV]")
    ax.set_ylabel("Events / bin")

    centers = os_hist.centers
    for key in ["eta", "rho_omega", "phi", "jpsi", "psi2s", "ups1s", "z"]:
        r = RESONANCES[key]
        near = np.abs(centers / r.mass - 1) < 0.03
        if not near.any() or os_hist.counts[near].max() <= 0:
            continue
        top = os_hist.counts[near].max()
        label = r"$\Upsilon(nS)$" if key == "ups1s" else r.label
        ax.annotate(label, xy=(r.mass, top * 1.3), xytext=(r.mass, top * 4.0), ha="center",
                    fontsize=13, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8))
    _header(ax)
    ax.legend(loc="upper right", frameon=False)
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["0.3", "0.5", "1", "2", "3", "5", "10", "20", "50", "100"])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fit(hist, result, path, title, peak_keys, logy=False, unit_scale=1.0, unit="GeV"):
    """Data with the fitted model (top) and pulls = (data - fit) / error (bottom)."""
    lo, hi = result.fit_range
    x, w, n = hist.slice(lo, hi)
    err = np.sqrt(np.maximum(n, 1.0))
    xf = np.linspace(lo, hi, 2000)
    wf = np.full_like(xf, w.mean())
    total = result.model(xf, wf, result.values)
    bkg = result.components["background"](xf, wf)

    fig, (ax, axp) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.05})
    ax.errorbar(x, n, yerr=err, fmt="o", ms=2.5, color="k", elinewidth=0.8, label="data", zorder=3)
    ax.plot(xf, total, color=OS_COLOR, lw=2, label="fit: signal + background", zorder=4)
    ax.plot(xf, bkg, color="0.45", lw=1.5, ls="--", label="background")
    for i, key in enumerate(peak_keys):
        comp = result.components[key](xf, wf)
        ax.fill_between(xf, bkg, bkg + comp, color=PEAK_COLORS[i % 3], alpha=0.35,
                        label=RESONANCES[key].label)
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(max(0.5, n[n > 0].min() * 0.5), n.max() * 8)
    else:
        ax.set_ylim(0, n.max() * 1.45)
    ax.set_ylabel(f"Events / {w.mean() * 1000:.0f} MeV" if w.mean() < 1 else f"Events / {w.mean():.2f} GeV")
    ax.set_title(title, loc="right")

    lines = []
    for key in peak_keys:
        p = result.peaks[key]
        lines.append(f"{RESONANCES[key].label}: $m$ = {p['mass'] * unit_scale:.2f} $\\pm$ "
                     f"{p['mass_err'] * unit_scale:.2f} {unit}")
    lines.append(rf"$\chi^2$/ndf = {result.chi2:.0f}/{result.ndf}")
    _header(ax, y=0.97)
    ax.text(0.02, 0.84, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=11)
    ax.legend(loc="upper right", frameon=False)

    pulls = (n - result.model(x, w, result.values)) / err
    axp.axhline(0, color="k", lw=0.8)
    for level in (-2, 2):
        axp.axhline(level, color="0.6", lw=0.8, ls=":")
    axp.bar(x, pulls, width=w, color=OS_COLOR, alpha=0.7)
    lim = max(4.0, min(np.nanmax(np.abs(pulls)) * 1.1, 15))
    axp.set_ylim(-lim, lim)
    axp.set_ylabel("pull")
    axp.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    axp.set_xlim(lo, hi)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.94, bottom=0.09)
    fig.savefig(path)
    plt.close(fig)


def plot_kinematics(hists, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("mu_pt", r"Muon $p_T$ [GeV]", True),
        ("mu_eta", r"Muon pseudorapidity $\eta$", False),
        ("mu_phi", r"Muon azimuthal angle $\phi$ [rad]", False),
        ("dimu_pt", r"Dimuon $p_T$ [GeV]", True),
    ]
    for ax, (name, xlabel, logy) in zip(axes.ravel(), specs):
        h = hists[name]
        ax.stairs(h.counts, h.edges, color=OS_COLOR, fill=True, alpha=0.3)
        ax.stairs(h.counts, h.edges, color=OS_COLOR, lw=1.2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Muons / bin" if name.startswith("mu_") else "Pairs / bin")
        ax.set_xlim(h.edges[0], h.edges[-1])
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, h.counts.max() * 1.25)
    fig.suptitle(rf"Kinematics of opposite-charge muon pairs  —  {DATA_LABEL}, $\sqrt{{s}}$ = 8 TeV",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mass_summary(peaks, path):
    """Relative difference between measured and PDG masses for every fitted resonance."""
    keys = [k for k in ["jpsi", "psi2s", "ups1s", "ups2s", "ups3s", "z"] if k in peaks]
    rel = np.array([(peaks[k]["mass"] / RESONANCES[k].mass - 1) * 1e3 for k in keys])  # per mille
    rel_err = np.array([peaks[k]["mass_err"] / RESONANCES[k].mass * 1e3 for k in keys])
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(keys))[::-1]
    ax.axvline(0, color="k", lw=1)
    ax.axvspan(-1, 1, color="#2a9d8f", alpha=0.12, label=r"$\pm$1 ‰ band")
    ax.errorbar(rel, y, xerr=rel_err, fmt="o", color=OS_COLOR, ms=7, capsize=4, label="this analysis")
    ax.set_yticks(y)
    ax.set_yticklabels([RESONANCES[k].label for k in keys])
    span = max(2.0, np.max(np.abs(rel) + rel_err) * 1.4)
    ax.set_xlim(-span, span)
    ax.set_xlabel(r"($m_\mathrm{measured}$ / $m_\mathrm{PDG}$ $-$ 1)  [‰]")
    ax.set_title("Measured masses compared with the Particle Data Group values", loc="left")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
