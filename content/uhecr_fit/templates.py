"""Propagated spectra of the injected species ("templates").

A template is the result of propagating one injected species with unit
normalisation. The fit only scales templates and adds them, so everything it
needs is tabulated once here. Same as prince_analysis.templates, with numpy
interpolation instead of scipy (outside the grid the value is 0).
"""
import numpy as np


class _Rows:
    """Linear interpolation of several rows on one grid, zero outside."""

    def __init__(self, x, rows):
        self.x = np.asarray(x, float)
        self.rows = np.asarray(rows, float)

    def __call__(self, energy):
        energy = np.atleast_1d(np.asarray(energy, float))
        return np.array([np.interp(energy, self.x, r, left=0.0, right=0.0) for r in self.rows])


class TemplateSet:
    """Interpolators for a list of propagation results (``tde_result.PropagationResult``)."""

    def __init__(self, results, labels=None, with_neutrinos=False):
        results = list(results)
        self.n = len(results)
        self.labels = list(labels) if labels is not None else list(range(self.n))
        egrid, _ = results[0].get_solution_group("CR")
        egrid_lnA, _, _ = results[0].get_lnA("CR")
        spec = np.zeros((self.n, egrid.size))
        mean = np.zeros((self.n, egrid_lnA.size))
        var = np.zeros((self.n, egrid_lnA.size))
        for i, res in enumerate(results):
            spec[i] = res.get_solution_group("CR")[1]
            _, m, v = res.get_lnA("CR")
            mean[i] = np.nan_to_num(m)
            var[i] = np.nan_to_num(v)
        self.spectrum = _Rows(egrid, spec)      # E^3 J
        self.mean_lnA = _Rows(egrid_lnA, mean)
        self.var_lnA = _Rows(egrid_lnA, var)
        self.neutrino = None
        if with_neutrinos:
            egrid_nu, _ = results[0].get_solution_group("nu", epow=2.0)
            nu = np.array([res.get_solution_group("nu", epow=2.0)[1] for res in results])
            self.neutrino = _Rows(egrid_nu, nu)  # E^2 Phi
