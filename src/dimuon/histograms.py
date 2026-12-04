"""Minimal fillable 1D histograms that can be saved to / loaded from a .npz file."""

import numpy as np


class Hist1D:
    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.counts = np.zeros(len(self.edges) - 1, dtype=np.float64)

    @classmethod
    def linear(cls, low, high, nbins):
        return cls(np.linspace(low, high, nbins + 1))

    @classmethod
    def logarithmic(cls, low, high, nbins):
        return cls(np.geomspace(low, high, nbins + 1))

    def fill(self, values):
        counts, _ = np.histogram(values, bins=self.edges)
        self.counts += counts

    @property
    def centers(self):
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def widths(self):
        return np.diff(self.edges)

    @property
    def total(self):
        return float(self.counts.sum())

    def slice(self, low, high):
        """Return (centers, widths, counts) for the bins whose centers lie in [low, high]."""
        sel = (self.centers >= low) & (self.centers <= high)
        return self.centers[sel], self.widths[sel], self.counts[sel]


def save_histograms(path, hists, counters):
    payload = {}
    for name, h in hists.items():
        payload[f"{name}__edges"] = h.edges
        payload[f"{name}__counts"] = h.counts
    for name, value in counters.items():
        payload[f"counter__{name}"] = np.array(value)
    np.savez_compressed(path, **payload)


def load_histograms(path):
    data = np.load(path)
    hists, counters = {}, {}
    for key in data.files:
        if key.startswith("counter__"):
            counters[key[len("counter__"):]] = data[key].item()
        elif key.endswith("__edges"):
            name = key[: -len("__edges")]
            h = Hist1D(data[key])
            h.counts = data[f"{name}__counts"].astype(np.float64)
            hists[name] = h
    return hists, counters
