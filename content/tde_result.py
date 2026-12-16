"""Propagated UHECR / neutrino spectra without PriNCe.

A pure-numpy replacement for ``prince_cr.solvers.UHECRPropagationResult`` and
``prince_cr.util.get_AZN``, so the TDE explorer runs in the browser (Pyodide,
numpy 2) without installing PriNCe or downloading its 108 MB particle database.

The state vector layout is the PriNCe one: the species in ``known_spec`` are
sorted by their Neucosma id and each occupies ``len(egrid)`` consecutive
entries, holding the spectrum in energy per nucleon. ``get_solution_group`` and
``get_lnA`` reproduce PriNCe 0.6.0 (same common energy grid, same log-log
interpolation), checked against it to 1e-12 relative.
"""

import numpy as np

# PriNCe default cosmic-ray grid: log10 Emin, log10 Emax, bins per decade.
COSMIC_RAY_GRID = (3.0, 14.0, 8)
NU_IDS = (11, 12, 13, 14, 15, 16)


def get_AZN(nco_id):
    """Mass number, charge and neutron number of a Neucosma id (PriNCe convention)."""
    if nco_id >= 100:
        Z = nco_id % 100
        A = (nco_id - Z) // 100
        return A, Z, A - Z
    return 0, 0, 0


def _mass(nco_id):
    """A used to scale energy per nucleon to total energy (1 for non-nuclei, as in PriNCe)."""
    return get_AZN(nco_id)[0] if nco_id >= 100 else 1


class PropagationResult:
    """Holds one propagated state; supports + and * by a scalar like PriNCe's result."""

    def __init__(self, state, egrid, known_spec):
        self.state = np.asarray(state, dtype=float)
        self.egrid = np.asarray(egrid, dtype=float)
        self.known_species = [int(s) for s in sorted(np.asarray(known_spec).tolist())]
        self._index = {s: i for i, s in enumerate(self.known_species)}
        self._A = np.array([_mass(s) for s in self.known_species], dtype=float)
        if self.state.size != len(self.known_species) * self.egrid.size:
            raise ValueError("state size does not match known_spec x egrid")

    @classmethod
    def from_dict(cls, dic):
        return cls(dic["state"], dic["egrid"], dic["known_spec"])

    # ---- arithmetic ------------------------------------------------------ #
    def __add__(self, other):
        if other == 0:  # allows sum([...])
            return self
        return PropagationResult(self.state + other.state, self.egrid, self.known_species)

    __radd__ = __add__

    def __mul__(self, number):
        if not np.isscalar(number):
            raise TypeError("can only multiply a result by a scalar")
        return PropagationResult(self.state * number, self.egrid, self.known_species)

    __rmul__ = __mul__

    # ---- access ---------------------------------------------------------- #
    def get_solution(self, nco_id):
        """Spectrum in energy per nucleon."""
        i = self._index[nco_id]
        d = self.egrid.size
        return self.egrid, self.state[i * d:(i + 1) * d]

    def get_solution_scale(self, nco_id, epow=0):
        """Spectrum in total energy, multiplied by E**epow."""
        A = self._A[self._index[nco_id]]
        egrid, spec = self.get_solution(nco_id)
        e_tot = A * egrid
        return e_tot, e_tot ** epow * spec / A

    def _select(self, nco_ids):
        if isinstance(nco_ids, (list, np.ndarray)):
            return [int(s) for s in nco_ids]
        if nco_ids == "CR":
            return [s for s in self.known_species if s >= 100]
        if nco_ids == "nu":
            return [s for s in self.known_species if s in NU_IDS]
        if nco_ids == "all":
            return list(self.known_species)
        if isinstance(nco_ids, tuple):  # (function, vmin, vmax), e.g. (A, 5, 14)
            select, vmin, vmax = nco_ids
            return [s for s in self.known_species if vmin <= select(s) <= vmax]
        raise ValueError(f"unknown species selection {nco_ids!r}")

    @staticmethod
    def common_egrid(max_mass=56):
        lo, hi, bins_dec = COSMIC_RAY_GRID
        hi = np.log10(max_mass * 10.0 ** hi)
        bins_dec *= 4
        bins = np.logspace(lo, hi, int((hi - lo) * bins_dec + 1))
        return 0.5 * (bins[1:] + bins[:-1])

    def _collect(self, nco_ids, epow, egrid=None):
        ids = self._select(nco_ids)
        com = self.common_egrid(int(self._A.max())) if egrid is None else np.asarray(egrid)
        spectra = np.zeros((len(ids), com.size))
        log_com = np.log(com)
        for j, pid in enumerate(ids):
            e, s = self.get_solution_scale(pid, epow)
            mask = s > 0.0
            if np.count_nonzero(mask):
                with np.errstate(invalid="ignore"):
                    res = np.exp(np.interp(log_com, np.log(e[mask]), np.log(s[mask]),
                                           left=np.nan, right=np.nan))
                spectra[j] = np.nan_to_num(res)
        return ids, com, spectra

    def get_solution_group(self, nco_ids, epow=3, egrid=None):
        """Summed spectrum (total energy) of the selected species, times E**epow."""
        _, com, spectra = self._collect(nco_ids, epow, egrid)
        return com, spectra.sum(axis=0)

    def get_lnA(self, nco_ids, egrid=None):
        """Mean and variance of lnA vs total energy for the selected species."""
        ids, com, spectra = self._collect(nco_ids, 0, egrid)
        lnA = np.log([self._A[self._index[s]] for s in ids])[:, None]
        tot = spectra.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (lnA * spectra).sum(axis=0) / tot
            var = (lnA ** 2 * spectra).sum(axis=0) / tot - mean ** 2
        return com, mean, var
