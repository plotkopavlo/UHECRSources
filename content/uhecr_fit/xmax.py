"""Mean and variance of Xmax from the first two moments of ln A
(parametrisation of arXiv:1301.6637, Auger, JCAP 2013).

The parameter sets are passed in as objects with the attributes
X0, D, xi, delta, p0, p1, p2, a0, a1, b, E0 (for example the sets of
``XmaxSimple`` in TDE.py), so this module holds no parameter values itself.
"""
import numpy as np


def get_model(model):
    if model is None or isinstance(model, str):
        raise ValueError("pass an Xmax parameter set (object with X0, D, xi, ...)")
    return model


def _f_e(m, lg):
    return m.xi - m.D / np.log(10) + m.delta * lg


def mean_xmax(m, mean_lnA, energy):
    """<Xmax> for a composition with mean ln A (eqs. 2.1, 2.5, 2.6)."""
    lg = np.log10(energy / m.E0)
    return m.X0 + m.D * lg + _f_e(m, lg) * mean_lnA


def var_xmax(m, mean_lnA, var_lnA, energy):
    """sigma^2(Xmax) for given mean and variance of ln A (eqs. 2.7 to 2.11)."""
    lg = np.log10(energy / m.E0)
    var_proton = m.p0 + m.p1 * lg + m.p2 * lg**2
    a = m.a0 + m.a1 * lg
    mean_lnA2 = var_lnA + mean_lnA**2
    var_shower = var_proton * (1 + a * mean_lnA + m.b * mean_lnA2)
    return var_shower + _f_e(m, lg)**2 * var_lnA
