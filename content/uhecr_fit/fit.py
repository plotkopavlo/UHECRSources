"""Parameters, minimisation and results of one sub-fit.

Parameter vector (order as in the legacy code)::

    deltaE0..  xmax_shift0..  sigma_shift0..  <normalisation parameters>

The nuisance parameters are in units of their systematic uncertainty and
each adds ``value^2`` to the penalised chi2.  The normalisation parameters
are log10 values; the template normalisations follow from the linear map

    norms = matrix @ 10**p + offset

which covers free normalisations (identity matrix), one scale for a fixed
composition (one column), groups that share parameters (repeated rows) and
fixed components (``offset``).
"""
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class FitSetup:
    """Everything the minimiser needs besides the chi2 itself."""

    names: List[str]
    start: List[float]
    limits: List[Tuple[float, float]]
    errors: List[float]
    fixed: List[bool]
    matrix: np.ndarray                 # (n_templates, n_norm_parameters)
    offset: np.ndarray                 # (n_templates,)
    n_experiments: int
    steps: List[dict] = field(default_factory=lambda: [{"scan": 1000},
                                                       {"migrad": 10000}])
    penalty: bool = True
    spectrum_only: bool = False

    @property
    def n_nuisance(self):
        return 3 * self.n_experiments

    @property
    def n_free(self):
        return int(np.sum(~np.asarray(self.fixed)))

    def split(self, params):
        """Return (deltaE, xmax_shift, sigma_shift, log10 norm parameters)."""
        p, n = np.asarray(params, dtype=float), self.n_experiments
        return p[:n], p[n:2 * n], p[2 * n:3 * n], p[3 * n:]

    def norms(self, params):
        return self.matrix @ np.power(10.0, self.split(params)[3]) + self.offset


@dataclass
class FitResult:
    names: List[str]
    values: np.ndarray
    errors: np.ndarray
    fval: float
    valid: bool
    norms: np.ndarray
    delta_e: np.ndarray        # fractional energy shifts
    parts: dict
    penalty: float
    n_free: int
    edm: float = np.nan
    minuit: object = None

    def as_dict(self):
        d = {k: getattr(self, k) for k in (
            "names", "fval", "valid", "penalty", "n_free", "edm")}
        for k in ("values", "errors", "norms", "delta_e"):
            d[k] = np.asarray(getattr(self, k)).tolist()
        d["parts"] = self.parts
        return d


def make_objective(chi2, setup):
    """Penalised chi2 as a function of the parameter vector."""
    syst = chi2.systematics

    def objective(*params):
        de, xs, ss, _ = setup.split(params)
        norms = setup.norms(params)
        if np.any(np.isnan(params)) or np.any(np.isnan(norms)):
            return 1e10
        value = chi2.total(norms, de * syst, xs, ss,
                           spectrum_only=setup.spectrum_only)
        if setup.penalty:
            value += np.sum(de**2) + np.sum(xs**2) + np.sum(ss**2)
        return value

    return objective


def run_fit(chi2, setup):
    """Minimise and return a :class:`FitResult`.

    ``setup.steps`` is a list of one-key dicts, executed in order:

    ``{"scan": n}``            Minuit grid scan with n calls
    ``{"migrad": n}``          MIGRAD with at most n calls
    ``{"migrad_if_invalid": n}``  MIGRAD only if the minimum is not valid
    ``{"stop_if_above": x}``   stop if the current value is not below x
    ``{"slsqp_limits": True}`` scipy SLSQP with the hard constraint that the
                               model stays below the limit points
    """
    from iminuit import Minuit
    objective = make_objective(chi2, setup)
    m = Minuit(objective, name=setup.names,
               **dict(zip(setup.names, setup.start)))
    m.errordef = Minuit.LEAST_SQUARES
    m.limits = setup.limits
    m.errors = setup.errors
    m.fixed = setup.fixed
    m.strategy = 1

    for step in setup.steps:
        (kind, arg), = step.items()
        if kind == "scan":
            m.scan(ncall=arg)
        elif kind == "migrad":
            m.migrad(ncall=arg)
        elif kind == "migrad_if_invalid":
            if not m.valid:
                m.migrad(ncall=arg)
        elif kind == "stop_if_above":
            if not m.fval < arg:
                break
        elif kind == "slsqp_limits":
            from scipy.optimize import NonlinearConstraint
            syst = chi2.systematics

            def excess(*params):
                # as in the legacy code the constraint uses the plain
                # 10**p normalisations
                de, _, _, p = setup.split(params)
                return chi2.limit_excess(np.power(10.0, p), de * syst)

            n_lim = sum(e.e_lim.size for e in chi2.experiments)
            m.scipy(method="SLSQP", constraints=NonlinearConstraint(
                excess, np.full(n_lim, -np.inf), np.zeros(n_lim)))
        else:
            raise ValueError("Unknown minimisation step '{}'".format(kind))

    values = np.array(m.values)
    de, xs, ss, _ = setup.split(values)
    norms = setup.norms(values)
    delta_e = de * chi2.systematics
    parts = chi2.parts(norms, delta_e, xs, ss)
    penalty = float(np.sum(de**2) + np.sum(xs**2) + np.sum(ss**2))
    return FitResult(list(setup.names), values, np.array(m.errors),
                     float(m.fval), bool(m.valid), norms, delta_e, parts,
                     penalty, setup.n_free,
                     float(m.fmin.edm) if m.fmin is not None else np.nan, m)


# ---------------------------------------------------------------------------
# Building blocks for set-ups
# ---------------------------------------------------------------------------
def nuisance_block(n_exp, free_energy=True, free_xmax=True, free_sigma=False,
                   start=None, limit=3.0, energy_limits=None,
                   energy_error=0.1):
    """Names, start, limits, errors, fixed for the 3 * n_exp shifts.

    ``energy_limits`` replaces the +-``limit`` range of the energy shifts,
    one (low, high) pair per experiment.
    """
    names = (["deltaE{}".format(i) for i in range(n_exp)]
             + ["xmax_shift{}".format(i) for i in range(n_exp)]
             + ["sigma_shift{}".format(i) for i in range(n_exp)])
    start = [0.0] * (3 * n_exp) if start is None else list(start)
    limits = ([(-limit, limit)] * n_exp if energy_limits is None
              else [tuple(l) for l in energy_limits])
    limits = limits + [(-limit, limit)] * (2 * n_exp)
    errors = [energy_error] * n_exp + [0.1] * (2 * n_exp)
    fixed = ([not free_energy] * n_exp + [not free_xmax] * n_exp
             + [not free_sigma] * n_exp)
    return names, start, limits, errors, fixed


def default_scale(chi2):
    """Normalisation that brings the unit-norm model to the data.

    Ratio of the third fitted spectrum point of the first experiment to the
    model with all normalisations one, divided by the number of templates
    (the legacy start value).
    """
    model = chi2.model_spectrum(np.ones(chi2.n_templates), 0)
    scale = chi2.experiments[0].spec[2] / model[2] / chi2.n_templates
    return scale if np.isfinite(scale) else 1.0


def free_norms_setup(chi2, fixed_templates=None, free_energy=True,
                     free_xmax=True, free_sigma=False, energy_limits=None,
                     start=None, steps=None, labels=None):
    """One free normalisation per template (generic and joint fits).

    Reproduces ``UHECROptimizerTwoTelescopeIncludeLowPart.fit_data_minuit_lg``:
    start at ``default_scale``, limits six decades either side, templates
    listed in ``fixed_templates`` are held six decades below the start value.
    ``start`` overrides the complete start vector (shifts and log10 norms).
    """
    n = chi2.n_templates
    fixed_templates = [False] * n if fixed_templates is None else list(fixed_templates)
    if len(fixed_templates) != n:
        raise ValueError("fixed_templates has {} entries for {} templates"
                         .format(len(fixed_templates), n))
    names, st, limits, errors, fixed = nuisance_block(
        chi2.n_experiments, free_energy, free_xmax, free_sigma,
        energy_limits=energy_limits)
    lg = np.log10(default_scale(chi2))
    labels = chi2.labels if labels is None else labels
    names += ["norm{}".format(l) for l in labels]
    st += [lg - 6 if f else lg for f in fixed_templates]
    limits += [(lg - 6, lg + 6)] * n
    errors += [0.01] * n
    fixed += fixed_templates
    if start is not None:
        st = list(start)
    return FitSetup(names, st, limits, errors, fixed, np.eye(n), np.zeros(n),
                    chi2.n_experiments,
                    steps or [{"slsqp_limits": True},
                              {"migrad_if_invalid": 10000}])


def single_scale_setup(chi2, composition, offset=None, shifts=None,
                       free=(False, False, False), start=None, limits=None,
                       error=0.01, steps=None, name="norm", scale=None,
                       energy_error=0.1):
    """One free scale for a fixed relative composition.

    ``composition`` has one entry per template (zero or tiny for templates
    that do not take part); ``offset`` adds a fixed component, for example
    the cosmological population under a local source.  ``free`` switches
    the energy, <Xmax> and sigma(Xmax) shifts on; ``shifts`` are their start
    (or fixed) values.
    """
    n = chi2.n_templates
    composition = np.asarray(composition, dtype=float)
    names, st, lim, errors, fixed = nuisance_block(
        chi2.n_experiments, free[0], free[1], free[2], start=shifts,
        energy_error=energy_error)
    scale = default_scale(chi2) if scale is None else scale
    names += [name]
    st += [np.log10(scale) if start is None else start]
    lim += [tuple(limits) if limits is not None
            else (np.log10(scale) - 6, np.log10(scale) + 6)]
    errors += [error]
    fixed += [False]
    return FitSetup(names, st, lim, errors, fixed, composition.reshape(n, 1),
                    np.zeros(n) if offset is None else np.asarray(offset, float),
                    chi2.n_experiments,
                    steps or [{"scan": 100}, {"migrad": 10000}])


def grouped_norms_setup(chi2, groups, free_energy=True, free_xmax=True,
                        free_sigma=False, limits=(-5.0, 3.0), fixed_value=-5.0,
                        free_start=0.0, error=1e-3, steps=None, shift_limit=3.0):
    """Free normalisations for several source classes (TDE and AGN fits).

    ``groups`` is a list of ``(name, fixed)`` with one boolean per species;
    the templates must be ordered class by class.  Fixed normalisations sit
    at ``10**fixed_value``.
    """
    names, st, lim, errors, fixed = nuisance_block(
        chi2.n_experiments, free_energy, free_xmax, free_sigma,
        limit=shift_limit)
    labels = iter(chi2.labels)
    for gname, gfixed in groups:
        for f in gfixed:
            names.append("norm{}{}".format(gname, next(labels)))
            st.append(fixed_value if f else free_start)
            lim.append(tuple(limits))
            errors.append(error)
            fixed.append(bool(f))
    n = chi2.n_templates
    if len(names) - 3 * chi2.n_experiments != n:
        raise ValueError("groups describe {} templates, chi2 has {}".format(
            len(names) - 3 * chi2.n_experiments, n))
    return FitSetup(names, st, lim, errors, fixed, np.eye(n), np.zeros(n),
                    chi2.n_experiments,
                    steps or [{"scan": 100}, {"stop_if_above": 5000},
                              {"scan": 50000}, {"migrad": 10000}])
