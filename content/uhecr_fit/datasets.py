"""Registry of the data sets used in the fits.

Every data set is built by one small function and registered under a name.
Units used throughout the package:

* energies in GeV,
* cosmic-ray spectra as E^3 J in GeV^2 cm^-2 s^-1 sr^-1,
* Xmax moments in g cm^-2,
* neutrino fluxes as E^2 Phi (all flavours) in GeV cm^-2 s^-1 sr^-1.

The numbers reproduce the arrays of the legacy ``spectra.py`` (checked in
``tests/test_datasets.py``).  Only the data sets that enter the thesis fits
are ported; add new ones with the ``@register`` decorators below.
"""
from dataclasses import dataclass, replace
from os import path

import numpy as np

DATADIR = path.join(path.dirname(path.abspath(__file__)), "data")

EV_TO_GEV = 1e-9


@dataclass(frozen=True)
class Spectrum:
    """All-particle spectrum, E^3 J, with asymmetric statistical errors."""

    name: str
    energy: np.ndarray
    spectrum: np.ndarray
    upper_err: np.ndarray
    lower_err: np.ndarray
    systematic: float  # 1 sigma uncertainty of the energy scale (fraction)
    reference: str = ""

    def truncated(self, n_drop_high, name=None):
        """Copy without the ``n_drop_high`` highest-energy points."""
        s = slice(None, -n_drop_high)
        return replace(self, name=name or self.name, energy=self.energy[s],
                       spectrum=self.spectrum[s], upper_err=self.upper_err[s],
                       lower_err=self.lower_err[s])

    def energy_shifted(self, shift, name=None):
        """Copy with energies moved by the factor ``1 + shift`` (array).

        E^3 J scales with the square of the factor, as do its errors.
        """
        f = 1.0 + np.asarray(shift)
        return replace(self, name=name or self.name, energy=self.energy * f,
                       spectrum=self.spectrum * f**2,
                       upper_err=self.upper_err * f**2,
                       lower_err=self.lower_err * f**2)


@dataclass(frozen=True)
class Moment:
    """One Xmax moment (mean or sigma) with statistical and systematic errors.

    ``sys_low`` keeps the sign convention of the source table, because the
    legacy fit multiplies a negative shift with it as it is.
    """

    name: str
    energy: np.ndarray
    val: np.ndarray
    stat: np.ndarray
    sys_up: np.ndarray
    sys_low: np.ndarray
    reference: str = ""

    def truncated(self, n_drop_high, name=None):
        s = slice(None, -n_drop_high)
        return replace(self, name=name or self.name, energy=self.energy[s],
                       val=self.val[s], stat=self.stat[s],
                       sys_up=self.sys_up[s], sys_low=self.sys_low[s])


@dataclass(frozen=True)
class NeutrinoData:
    """Neutrino flux points or limits, E^2 Phi, all flavours."""

    name: str
    energy: np.ndarray
    flux: np.ndarray
    sigma: np.ndarray  # scale used in the chi2 term
    reference: str = ""


@dataclass(frozen=True)
class Experiment:
    """Spectrum plus the two Xmax moments of one observatory."""

    name: str
    spectrum: Spectrum
    xmax: Moment
    sigma_xmax: Moment


_SPECTRA, _MOMENTS, _NEUTRINO, _EXPERIMENTS = {}, {}, {}, {}


def _register(table, name):
    def deco(func):
        table[name] = func
        return func
    return deco


def _get(table, kind, name):
    if name not in table:
        raise KeyError("Unknown {} data set '{}'. Available: {}".format(
            kind, name, ", ".join(sorted(table))))
    return table[name]()


def spectrum(name):
    return _get(_SPECTRA, "spectrum", name)


def moment(name):
    return _get(_MOMENTS, "Xmax", name)


def neutrino(name):
    return _get(_NEUTRINO, "neutrino", name)


def experiment(name):
    return _get(_EXPERIMENTS, "experiment", name)


def available():
    return {"spectra": sorted(_SPECTRA), "moments": sorted(_MOMENTS),
            "neutrino": sorted(_NEUTRINO), "experiments": sorted(_EXPERIMENTS),
            "combined": sorted(COMBINED)}


def _load(fname):
    return np.loadtxt(path.join(DATADIR, fname)).T


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------
def tsunesada_shift(energy, sign):
    """Energy-dependent part of the energy-scale shift of Tsunesada et al. 2021.

    4.5 % constant plus 10 % per decade above 1e10 GeV, positive for Auger
    and negative for TA.  This is the form used in the legacy data sets
    ``auger2019EnergyShift`` and ``TA2021EnergyShift``.
    """
    slope = np.where(energy > 1e10, np.log10(energy / 1e10), 0.0)
    return sign * (4.5 / 100.0 + 10.0 / 100.0 * slope)


@_register(_SPECTRA, "auger2019")
def _auger2019():
    lg_e, ej, up, low = _load("auger_spectrum_icrc2019.txt")[:4]
    # file: E*J in m^-2 s^-1 sr^-1; E^3 J = E^2 * (E J), eV^2 m^-2 -> GeV^2 cm^-2
    conv = 10**(2 * lg_e) * EV_TO_GEV**2 * 1e-4
    return Spectrum("auger2019", 10**lg_e * EV_TO_GEV, conv * ej, conv * up,
                    conv * low, 0.14, "Auger combined spectrum, ICRC 2019")


@_register(_SPECTRA, "auger2019_energy_shift")
def _auger2019_shift():
    s = spectrum("auger2019")
    return s.energy_shifted(tsunesada_shift(s.energy, +1),
                            "auger2019_energy_shift")


@_register(_SPECTRA, "ta2021")
def _ta2021():
    t = _load("ta_spectrum_icrc2021.txt")
    energy = 10**t[0] * EV_TO_GEV
    # file: J in eV^-1 m^-2 sr^-1 s^-1 with lower and upper 68 % limits
    conv = 1e9 * 1e-4 * energy**3
    return Spectrum("ta2021", energy, conv * t[2], conv * (t[4] - t[2]),
                    conv * (t[2] - t[3]), 0.21,
                    "TA combined spectrum, ICRC 2021")


@_register(_SPECTRA, "ta2021_for_fit")
def _ta2021_for_fit():
    """TA spectrum without its ten highest-energy points ('ForFit')."""
    return spectrum("ta2021").truncated(10, "ta2021_for_fit")


@_register(_SPECTRA, "ta2021_energy_shift")
def _ta2021_shift():
    s = spectrum("ta2021")
    return s.energy_shifted(tsunesada_shift(s.energy, -1),
                            "ta2021_energy_shift")


@_register(_SPECTRA, "ta2021_energy_shift_for_fit")
def _ta2021_shift_for_fit():
    return spectrum("ta2021_energy_shift").truncated(
        10, "ta2021_energy_shift_for_fit")


# ---------------------------------------------------------------------------
# Xmax moments
# ---------------------------------------------------------------------------
def _auger_xmax(cols, name):
    t = _load("auger_xmax_moments_icrc2019.txt")
    v, stat, up, low = (t[c] for c in cols)
    return Moment(name, 10**t[0] * EV_TO_GEV, v, stat, up, low,
                  "Auger Xmax moments, ICRC 2019")


@_register(_MOMENTS, "auger_xmax_2019")
def _auger_mean():
    return _auger_xmax((2, 3, 4, 5), "auger_xmax_2019")


@_register(_MOMENTS, "auger_sigma_xmax_2019")
def _auger_sigma():
    return _auger_xmax((6, 7, 8, 9), "auger_sigma_xmax_2019")


def _ta_xmax(cols, name):
    t = _load("ta_xmax_moments_2018.txt")
    v, stat, up, low = (t[c] for c in cols)
    # the table lists the lower systematic as a negative number
    return Moment(name, 10**t[3] * EV_TO_GEV, v, stat, up, -1 * low,
                  "TA Xmax moments, arXiv:1801.09784")


@_register(_MOMENTS, "ta_xmax_2018")
def _ta_mean():
    return _ta_xmax((5, 6, 7, 8), "ta_xmax_2018")


@_register(_MOMENTS, "ta_sigma_xmax_2018")
def _ta_sigma():
    return _ta_xmax((9, 10, 11, 12), "ta_sigma_xmax_2018")


@_register(_MOMENTS, "ta_xmax_2018_for_fit")
def _ta_mean_for_fit():
    return moment("ta_xmax_2018").truncated(1, "ta_xmax_2018_for_fit")


@_register(_MOMENTS, "ta_sigma_xmax_2018_for_fit")
def _ta_sigma_for_fit():
    return moment("ta_sigma_xmax_2018").truncated(
        1, "ta_sigma_xmax_2018_for_fit")


# ---------------------------------------------------------------------------
# Neutrinos
# ---------------------------------------------------------------------------
@_register(_NEUTRINO, "icecube_hese")
def _hese():
    """IceCube HESE points (file of ICRC 2017), per flavour times three.

    As in the legacy optimizers the chi2 scale is the upper error where it
    is positive and the flux itself otherwise.
    """
    e, flux, _low, up = _load("icecube_hese_icrc2017.txt")[:4]
    flux, up = 3 * flux, 3 * up
    return NeutrinoData("icecube_hese", e, flux, np.where(up > 0, up, flux),
                        "IceCube HESE, ICRC 2017 data file")


@_register(_NEUTRINO, "icecube_ehe_9yr")
def _ehe():
    """IceCube nine-year EHE differential limit; chi2 scale = the limit."""
    e, lim = _load("icecube_ehe_limit_9yr.txt")
    return NeutrinoData("icecube_ehe_9yr", e, lim, lim,
                        "IceCube EHE 9 yr limit (digitised)")


@_register(_NEUTRINO, "icecube_blazar_stacking")
def _stacking():
    """IceCube blazar-stacking limit (upper curve).  Not used by the legacy fits."""
    e, _low, up = _load("icecube_blazar_stacking_limit.txt")
    return NeutrinoData("icecube_blazar_stacking", e, up, up,
                        "IceCube blazar stacking limit")


# ---------------------------------------------------------------------------
# Experiments and the combinations the legacy code knows by one name
# ---------------------------------------------------------------------------
def _exp(name, spec, mean, sigma):
    _EXPERIMENTS[name] = lambda: Experiment(name, spectrum(spec), moment(mean),
                                            moment(sigma))


_exp("auger2019", "auger2019", "auger_xmax_2019", "auger_sigma_xmax_2019")
_exp("auger2019_energy_shift", "auger2019_energy_shift", "auger_xmax_2019",
     "auger_sigma_xmax_2019")
_exp("ta2021", "ta2021", "ta_xmax_2018", "ta_sigma_xmax_2018")
_exp("ta2021_for_fit", "ta2021_for_fit", "ta_xmax_2018_for_fit",
     "ta_sigma_xmax_2018_for_fit")
_exp("ta2021_energy_shift", "ta2021_energy_shift", "ta_xmax_2018",
     "ta_sigma_xmax_2018")
# The legacy 'ATA2021EnergyShiftForFit' combines the truncated spectrum with
# the full Xmax table, unlike 'ATA2021ForFit'.  Kept as it was.
_exp("ta2021_energy_shift_for_fit", "ta2021_energy_shift_for_fit",
     "ta_xmax_2018", "ta_sigma_xmax_2018")

#: legacy ``dataset=`` string -> list of experiments
COMBINED = {
    "PAO2019": ["auger2019"],
    "TA2021": ["ta2021"],
    "TA2021EnergyShift": ["ta2021_energy_shift"],
    "ATA2021": ["auger2019", "ta2021"],
    "ATA2021ForFit": ["auger2019", "ta2021_for_fit"],
    "ATA2021EnergyShift": ["auger2019_energy_shift", "ta2021_energy_shift"],
    "ATA2021EnergyShiftForFit": ["auger2019_energy_shift",
                                 "ta2021_energy_shift_for_fit"],
}


def experiments(names):
    """Return a list of :class:`Experiment`.

    ``names`` is a legacy combination name ('ATA2021'), one experiment name
    or a list of experiment names.
    """
    if isinstance(names, str):
        names = COMBINED.get(names, [names])
    return [experiment(n) for n in names]
