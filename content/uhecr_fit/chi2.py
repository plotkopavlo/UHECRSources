"""The chi-square of the combined fit.

One class, :class:`Chi2`, replaces the five legacy optimizer classes.  It is
built from

* template sets (propagated spectra with unit normalisation),
* a list of experiments (spectrum, <Xmax>, sigma(Xmax)),
* optional neutrino data,
* a :class:`Conventions` object that fixes the choices the legacy classes
  made differently.

The model is linear in the template normalisations.  The nuisance
parameters are, per experiment, the energy-scale shift and the shifts of
the two Xmax moments.

Definitions (identical to the legacy code)
------------------------------------------
Energy shift ``dE`` (fraction of the energy): the model spectrum E^3 J is
evaluated at ``E (1 + dE)`` and the data and their errors are multiplied
by ``(1 + dE)^2``.

Spectrum term: ``sum((model - data)^2 / err^2)`` with the upper error where
the model lies above the data and the lower error otherwise.

Limit term (points between ``emin_limits`` and ``emin``): the same, but
only points where the model exceeds the data contribute.

Xmax terms: the data are moved by ``shift * sys_up`` for a positive shift
and by ``shift * sys_low`` for a negative one; the residual is divided by
the statistical error.

Neutrino term: ``sum(((model - data) / sigma)^2)``, one-sided by default.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import xmax as xmax_module


@dataclass(frozen=True)
class Conventions:
    """Choices that differ between the legacy optimizers.

    emin
        Lower edge of the fitted range in GeV (spectrum and Xmax).
    emin_limits
        Spectrum points above this energy and below ``emin`` enter as upper
        limits.  ``None`` switches the limit term off.  Legacy values: 1e9
        (generic and joint fit), 2e9 (TDE and AGN fits).
    xmax_at_shifted_energy
        Evaluate the Xmax parametrisation at ``E (1 + dE)`` instead of ``E``.
        Legacy: False in the generic/joint fit and the TDE fit, True in the
        AGN fit and the local-source fit.
    xmax_offset
        Constant added to the predicted <Xmax> in g/cm^2.
    neutrino_one_sided
        Count only model excesses over the neutrino data.
    """

    emin: float = 6e9
    emin_limits: Optional[float] = 1e9
    xmax_at_shifted_energy: bool = False
    xmax_offset: float = 0.0
    neutrino_one_sided: bool = True


#: Conventions of the legacy classes, by the analysis they were used for.
LEGACY = {
    "generic": Conventions(emin_limits=1e9, xmax_at_shifted_energy=False),
    "joint": Conventions(emin_limits=1e9, xmax_at_shifted_energy=False),
    "local_source": Conventions(emin_limits=1e9, xmax_at_shifted_energy=True),
    "tde": Conventions(emin_limits=2e9, xmax_at_shifted_energy=False),
    "agn": Conventions(emin_limits=2e9, xmax_at_shifted_energy=True),
}


@dataclass
class _ExperimentData:
    """Arrays of one experiment cut to the fitted range."""

    name: str
    systematic: float
    e_spec: np.ndarray
    spec: np.ndarray
    spec_up: np.ndarray
    spec_low: np.ndarray
    e_lim: np.ndarray
    lim: np.ndarray
    lim_up: np.ndarray
    lim_low: np.ndarray
    e_xmax: np.ndarray
    xmax: object = None
    sigma: object = None
    cache: dict = field(default_factory=dict)


def _first_above(energy, threshold):
    return int(np.argwhere(energy > threshold)[0][0])


def spectrum_chi2(model, data, upper_err, lower_err, delta_e, one_sided=False):
    """Spectrum chi2 with asymmetric errors; ``one_sided`` gives the limit term."""
    scale = (1.0 + delta_e)**2
    delta = model - data * scale
    if one_sided:
        delta = np.where(delta > 0, delta, 0.0)
    error = np.where(model > data * scale, upper_err * scale, lower_err * scale)
    return float(np.sum((delta / error)**2))


def moment_chi2(model, mom, shift):
    """chi2 of one Xmax moment for a systematic shift in units of sigma_sys."""
    if shift > 0.0:
        target = mom["val"] + shift * mom["sys_up"]
    elif shift < 0.0:
        target = mom["val"] + shift * mom["sys_low"]
    else:
        target = mom["val"]
    return float(np.sum(((model - target) / mom["stat"])**2))


class Chi2:
    """Chi-square of a linear combination of templates against data.

    Parameters
    ----------
    templates : TemplateSet or list of TemplateSet
        The normalisation vector passed to the methods is the concatenation
        over the sets, in this order.
    experiments : list of datasets.Experiment
    xmax_model : str
        Air-shower model name, see ``xmax.MODELS`` and ``xmax.ALIASES``.
    conventions : Conventions
    neutrino_data : list of datasets.NeutrinoData, optional
    """

    def __init__(self, templates, experiments, xmax_model="epos-lhc",
                 conventions=Conventions(), neutrino_data=()):
        self.template_sets = list(templates) if isinstance(
            templates, (list, tuple)) else [templates]
        self.n_templates = sum(t.n for t in self.template_sets)
        self.labels = [l for t in self.template_sets for l in t.labels]
        self.conv = conventions
        self.xmax_model = xmax_module.get_model(xmax_model)
        self.experiments = [self._cut(e) for e in experiments]
        self.n_experiments = len(self.experiments)
        self.systematics = np.array([e.systematic for e in self.experiments])
        self.neutrino_data = list(neutrino_data)
        if self.neutrino_data and any(t.neutrino is None
                                      for t in self.template_sets):
            raise ValueError("Neutrino data given, but the templates were "
                             "built without neutrinos.")
        self._nu_templates = [self._stack("neutrino", d.energy)
                              for d in self.neutrino_data]
        for e in self.experiments:   # energy-independent pieces
            e.cache["w"] = self._stack("spectrum", e.e_xmax)
            e.cache["mean"] = self._stack("mean_lnA", e.e_xmax)
            e.cache["var"] = self._stack("var_lnA", e.e_xmax)

    # -- set-up ------------------------------------------------------------
    def _cut(self, exp):
        c, s = self.conv, exp.spectrum
        i0 = _first_above(s.energy, c.emin)
        il = i0 if c.emin_limits is None else _first_above(s.energy,
                                                          c.emin_limits)
        ix = _first_above(exp.xmax.energy, c.emin)
        mom = lambda m: {"val": m.val[ix:], "stat": m.stat[ix:],
                         "sys_up": m.sys_up[ix:], "sys_low": m.sys_low[ix:]}
        return _ExperimentData(
            exp.name, s.systematic, s.energy[i0:], s.spectrum[i0:],
            s.upper_err[i0:], s.lower_err[i0:], s.energy[il:i0],
            s.spectrum[il:i0], s.upper_err[il:i0], s.lower_err[il:i0],
            exp.xmax.energy[ix:], mom(exp.xmax), mom(exp.sigma_xmax))

    def _stack(self, what, energy):
        return np.concatenate([getattr(t, what)(energy)
                               for t in self.template_sets], axis=0)

    # -- model -------------------------------------------------------------
    def model_spectrum(self, norms, iexp, delta_e=0.0, limits=False):
        e = self.experiments[iexp]
        energy = (e.e_lim if limits else e.e_spec) * (1.0 + delta_e)
        return (norms[:, None] * self._stack("spectrum", energy)).sum(axis=0)

    def model_lnA(self, norms, iexp):
        c = self.experiments[iexp].cache
        w = norms[:, None] * c["w"]
        total = w.sum(axis=0)
        mean = (w * c["mean"]).sum(axis=0) / total
        var = (w * (c["var"] + c["mean"]**2)).sum(axis=0) / total - mean**2
        return mean, var

    def model_xmax(self, norms, iexp, delta_e=0.0):
        """Predicted <Xmax> and sigma(Xmax) at the data energies."""
        e = self.experiments[iexp]
        mean, var = self.model_lnA(norms, iexp)
        energy = e.e_xmax * (1.0 + delta_e) if self.conv.xmax_at_shifted_energy \
            else e.e_xmax
        m = self.xmax_model
        return (xmax_module.mean_xmax(m, mean, energy) + self.conv.xmax_offset,
                np.sqrt(xmax_module.var_xmax(m, mean, var, energy)))

    def model_neutrinos(self, norms, idata):
        return (norms[:, None] * self._nu_templates[idata]).sum(axis=0)

    # -- chi2 --------------------------------------------------------------
    def parts(self, norms, delta_e=None, xmax_shift=None, sigma_shift=None):
        """All contributions to the chi2 (without penalty terms).

        ``delta_e`` are fractional energy shifts, one per experiment; the
        Xmax shifts are in units of the systematic uncertainty.
        """
        norms = np.asarray(norms, dtype=float)
        n = self.n_experiments
        delta_e = np.zeros(n) if delta_e is None else np.atleast_1d(delta_e)
        xmax_shift = np.zeros(n) if xmax_shift is None else np.atleast_1d(xmax_shift)
        sigma_shift = np.zeros(n) if sigma_shift is None else np.atleast_1d(sigma_shift)
        out = {"spectrum": [], "limits": [], "xmax": [], "sigma_xmax": [],
               "neutrino": []}
        for i, e in enumerate(self.experiments):
            de = float(delta_e[i])
            out["spectrum"].append(spectrum_chi2(
                self.model_spectrum(norms, i, de), e.spec, e.spec_up,
                e.spec_low, de))
            out["limits"].append(spectrum_chi2(
                self.model_spectrum(norms, i, de, limits=True), e.lim,
                e.lim_up, e.lim_low, de, one_sided=True) if e.e_lim.size else 0.0)
            mx, sx = self.model_xmax(norms, i, de)
            out["xmax"].append(moment_chi2(mx, e.xmax, float(xmax_shift[i])))
            out["sigma_xmax"].append(moment_chi2(sx, e.sigma,
                                                 float(sigma_shift[i])))
        for j, d in enumerate(self.neutrino_data):
            res = self.model_neutrinos(norms, j) - d.flux
            if self.conv.neutrino_one_sided:
                res = np.where(res > 0, res, 0.0)
            out["neutrino"].append(float(np.sum((res / d.sigma)**2)))
        return out

    def total(self, norms, delta_e=None, xmax_shift=None, sigma_shift=None,
              spectrum_only=False):
        p = self.parts(norms, delta_e, xmax_shift, sigma_shift)
        if spectrum_only:
            return sum(p["spectrum"]) + sum(p["limits"])
        return sum(sum(v) for v in p.values())

    def limit_excess(self, norms, delta_e=None):
        """Model minus data for all limit points (positive = violated)."""
        n = self.n_experiments
        delta_e = np.zeros(n) if delta_e is None else np.atleast_1d(delta_e)
        norms = np.asarray(norms, dtype=float)
        out = [self.model_spectrum(norms, i, float(delta_e[i]), limits=True)
               - e.lim * (1.0 + float(delta_e[i]))**2
               for i, e in enumerate(self.experiments)]
        return np.concatenate(out) if out else np.zeros(0)

    @property
    def n_data(self):
        """Number of fitted data points (limit and neutrino points excluded)."""
        return sum(e.e_spec.size + 2 * e.e_xmax.size for e in self.experiments)
