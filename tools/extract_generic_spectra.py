#!/usr/bin/env python
"""Export the generic source population of Chapter 4 from a collected HDF5 file
into small files for the UHECRSources browser tool (Generic.ipynb).

Run on the cluster, next to ``collected_2T_sigma_xmax.hdf5`` (the population
scan). Needs numpy and h5py; PriNCe only for the optional --kernel step.

What the HDF5 file holds (as read by ``plotterThesis.ScanPlotter2TSigma``):

    egrid, known_spec
    states      (n_gamma, n_rmax, n_m, 8, n_spec * n_E)   propagated states,
                one per injected species H, He, C, N, O, Na, Si, Fe
    <fit>/chi2, norm, fractions, delta E, xmax_shift, sigma_shift   per fit

A full grid point is 8 states of 8008 numbers; the whole grid is far too large
for a web page. This script therefore

1. keeps a sub-grid (default: gamma -1.0 ... 2.5 in 0.1, every second R_max,
   m in steps of 1, plus the best-fit points of the exported fits), and
2. reduces each state to what the plots need, on a fixed total-energy grid:
   E^3 J of the five mass groups, the first two lnA moments
   (sum lnA E^3 J_A and sum lnA^2 E^3 J_A, from which <lnA> and Var(lnA)
   follow after any weighting), and the all-flavour neutrino flux E^2 J_nu.
   Every row is linear in the injected normalisations, so any composition
   can be combined in the browser. Reproduces PriNCe's combined result to
   ~0.2 % in flux and ~0.002 in <lnA>.

Output folder (default data_generic/):

    axes.json                      sub-grid values, energy grids, row layout, provenance
    spec_g<i>_r<j>.npy             float32 (n_m, 8, n_rows, n_E) for gamma index i, R_max index j
    nu_g<i>_r<j>.npy               float32 (n_m, 8, n_Enu)
    fit_<name>.npz                 per fit: chi2, norm, fractions, shifts on the sub-grid,
                                   Delta chi2 profiles on the full grid, best-fit point
    lum.npy                        optional (--kernel): injected luminosity above 1e9 GeV per
                                   unit normalisation, (n_gamma, n_rmax, 8), for I9 fractions

Examples:

    python extract_generic_spectra.py collected_2T_sigma_xmax.hdf5 --info
    python extract_generic_spectra.py collected_2T_sigma_xmax.hdf5 data_generic
    python extract_generic_spectra.py collected_2T_sigma_xmax.hdf5 data_generic \
        --kernel ~/homepavlo/prince/prince_kernels_plotko/prince_run_talys_test.ppo
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np

SPECIES = ("H", "He", "C", "N", "O", "Na", "Si", "Fe")
INPUT_SPEC = (101, 402, 1206, 1407, 1608, 2311, 2814, 5626)

# Full scan grid of the thesis population fits (fit_PAO_2019_*.py, fit_TA_2021_*.py).
FULL_AXES = {
    "gamma": ("linspace", -4.0, 2.5, 131),
    "rmax": ("logspace", 8.5, 11.5, 61),
    "m": ("linspace", -12.0, 6.0, 109),
}

# Fits exported by default: the cosmological-population fits of Chapter 4 and App. B.
DEFAULT_FITS = {
    "Auger EPOS-LHC": ("PAO_2019_epos_free_energy_shift_free_xmax", "Auger", "EPOS-LHC"),
    "Auger SIBYLL 2.3d": ("PAO_2019_sibyll_23d_free_energy_shift_free_xmax", "Auger", "SIBYLL2.3d"),
    "Auger QGSJet-II-04": ("PAO_2019_qgsjet_free_energy_shift_free_xmax", "Auger", "QGSJET-II04"),
    "TA EPOS-LHC": ("TA_2021_epos", "TA", "EPOS-LHC"),
    "TA SIBYLL 2.3d": ("TA_2021_sibyll23d", "TA", "SIBYLL2.3d"),
    "TA QGSJet-II-04": ("TA_2021_qgsjet", "TA", "QGSJET-II04"),
}

# Mass groups shown in the spectrum panel (inclusive A ranges).
GROUPS = ((1, 1), (2, 4), (5, 14), (15, 28), (29, 56))
ROWS = [f"A{lo}-{hi}" for lo, hi in GROUPS] + ["lnA_1", "lnA_2"]

# Output energy grids (total energy, GeV).
E_CR = np.logspace(9.0, 11.5, 26)      # 10 per decade, 1e9 ... 3.2e11
E_NU = np.logspace(4.0, 11.0, 29)      # 4 per decade
COSMIC_RAY_GRID = (3.0, 14.0, 8)       # PriNCe default, for the species layout check
NU_IDS = (11, 12, 13, 14, 15, 16)


def axis(spec):
    kind, a, b, n = spec
    return np.linspace(a, b, n) if kind == "linspace" else np.logspace(a, b, n)


def parse_axis(text):
    """'linspace,-4,2.5,131' or 'logspace,8.5,11.5,61'."""
    kind, a, b, n = text.split(",")
    return (kind, float(a), float(b), int(n))


def pick(values, lo, hi, step_every, keep):
    """Indices of values in [lo, hi], every `step_every`-th, plus the indices in keep."""
    idx = [i for i in range(len(values)) if lo - 1e-9 <= values[i] <= hi + 1e-9]
    if not idx:
        sys.exit(f"empty selection in [{lo}, {hi}]")
    sel = set(idx[::step_every]) | {idx[-1]} | set(keep)
    return sorted(sel)


# --------------------------------------------------------------------------- #
# State reduction (numpy port of PriNCe 0.6.0 UHECRPropagationResult)          #
# --------------------------------------------------------------------------- #

class Reducer:
    def __init__(self, egrid, known_spec):
        self.egrid = np.asarray(egrid, float)
        self.ids = [int(s) for s in sorted(np.asarray(known_spec).tolist())]
        self.n = self.egrid.size
        self.nuclei = [(j, s) for j, s in enumerate(self.ids) if s >= 100]
        self.nus = [(j, s) for j, s in enumerate(self.ids) if s in NU_IDS]
        self.A = {s: (s - s % 100) // 100 for _, s in self.nuclei}

    def _interp(self, e, y, grid):
        m = y > 0
        if not np.count_nonzero(m):
            return np.zeros_like(grid)
        with np.errstate(invalid="ignore"):
            r = np.exp(np.interp(np.log(grid), np.log(e[m]), np.log(y[m]), left=np.nan, right=np.nan))
        return np.nan_to_num(r)

    def reduce(self, state):
        """Rows (7, len(E_CR)) and neutrinos (len(E_NU),) of one state."""
        rows = np.zeros((len(ROWS), E_CR.size))
        for j, s in self.nuclei:
            A = self.A[s]
            spec = state[j * self.n:(j + 1) * self.n]
            if not np.any(spec):
                continue
            e_tot = A * self.egrid
            y = self._interp(e_tot, e_tot ** 3 * spec / A, E_CR)  # E^3 J in total energy
            for k, (lo, hi) in enumerate(GROUPS):
                if lo <= A <= hi:
                    rows[k] += y
            lnA = np.log(A)
            rows[5] += lnA * y
            rows[6] += lnA ** 2 * y
        nu = np.zeros(E_NU.size)
        for j, s in self.nus:
            spec = state[j * self.n:(j + 1) * self.n]
            nu += self._interp(self.egrid, self.egrid ** 3 * spec, E_NU)
        return rows, nu / E_NU  # neutrinos as E^2 dN/dE, as plotted


# --------------------------------------------------------------------------- #
# Fit arrays                                                                   #
# --------------------------------------------------------------------------- #

def grid_array(ds, grid_shape, name):
    """Return the array on the grid; for arrays with a trailing list axis
    (chi2 components, shift per telescope) keep it."""
    a = ds[...]
    if a.shape[:3] != grid_shape:
        raise ValueError(f"{name}: shape {a.shape} does not start with the grid {grid_shape}")
    return a


def first_component(a, ndim=3):
    return a[..., 0] if a.ndim > ndim else a


def export_fit(f, label, fitname, detector, model, sel, axes, outdir):
    g = f[fitname]
    shape = tuple(len(a) for a in axes)
    chi2_full = first_component(grid_array(g["chi2"], shape, "chi2")).astype(float)
    best = np.unravel_index(np.nanargmin(chi2_full), chi2_full.shape)
    dchi = chi2_full - chi2_full[best]
    prof = {"gamma_rmax": np.nanmin(dchi, axis=2), "gamma_m": np.nanmin(dchi, axis=1),
            "rmax_m": np.nanmin(dchi, axis=0)}
    ig, ir, im = sel
    sub = np.ix_(ig, ir, im)
    out = {
        "chi2": chi2_full[sub].astype(np.float32),
        "best_index_full": np.array(best),
        "best_params": np.array([axes[0][best[0]], axes[1][best[1]], axes[2][best[2]]]),
        "chi2_min": np.array(chi2_full[best]),
        "profile_gamma_rmax": prof["gamma_rmax"].astype(np.float32),
        "profile_gamma_m": prof["gamma_m"].astype(np.float32),
        "profile_rmax_m": prof["rmax_m"].astype(np.float32),
    }
    for key, dsname in (("norm", "norm"), ("fractions", "fractions"), ("delta_E", "delta E"),
                        ("xmax_shift", "xmax_shift"), ("sigma_shift", "sigma_shift")):
        if dsname in g:
            a = grid_array(g[dsname], shape, dsname)
            out[key] = a[sub].astype(np.float32)  # keeps a trailing axis (species, telescopes)
            out[key + "_best"] = np.asarray(a[best], dtype=float)
    meta = {"label": label, "fit": fitname, "detector": detector, "xmax_model": model}
    out["meta"] = np.array(json.dumps(meta))
    safe = "".join(c if c.isalnum() else "_" for c in label)
    np.savez_compressed(os.path.join(outdir, f"fit_{safe}.npz"), **out)
    print(f"  fit {label:22s} {fitname}: chi2_min {chi2_full[best]:.2f} at "
          f"gamma {axes[0][best[0]]:.2f}, R {axes[1][best[1]]:.3g}, m {axes[2][best[2]]:.2f}")
    return {"label": label, "file": f"fit_{safe}.npz", **meta,
            "chi2_min": float(chi2_full[best]),
            "best": [float(axes[0][best[0]]), float(axes[1][best[1]]), float(axes[2][best[2]])]}


def info(f):
    print(f"File: {f.filename}")
    for key in f.keys():
        obj = f[key]
        if hasattr(obj, "shape"):
            print(f"  dataset {key:50s} {obj.shape} {obj.dtype}")
        else:
            sub = ", ".join(f"{k}{obj[k].shape}" for k in list(obj.keys())[:8])
            print(f"  group   {key:50s} {sub}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hdf5")
    ap.add_argument("outdir", nargs="?")
    ap.add_argument("--info", action="store_true", help="only list the content of the file")
    ap.add_argument("--gamma-range", default="-1.0,2.5", help="kept gamma range (default -1.0,2.5)")
    ap.add_argument("--gamma-every", type=int, default=2, help="keep every n-th gamma (default 2: step 0.1)")
    ap.add_argument("--rmax-every", type=int, default=2, help="keep every n-th R_max (default 2: 0.1 dex)")
    ap.add_argument("--m-every", type=int, default=6, help="keep every n-th m (default 6: step 1)")
    ap.add_argument("--fits", default=",".join(DEFAULT_FITS),
                    help="comma list of fit labels to export (default: all Ch. 4 / App. B fits)")
    ap.add_argument("--extra-fit", action="append", default=[],
                    help="add a fit as 'label|hdf5 group|Auger or TA|xmax model', repeatable")
    ap.add_argument("--axes", nargs=3, metavar=("GAMMA", "RMAX", "M"),
                    help="override the full grid, e.g. linspace,-4,2.5,131 logspace,8.5,11.5,61 linspace,-12,6,109")
    ap.add_argument("--kernel", help="PriNCe kernel (.ppo) to compute lum.npy for I9 fractions (needs prince_cr)")
    args = ap.parse_args()

    import h5py

    with h5py.File(args.hdf5, "r") as f:
        if args.info or not args.outdir:
            info(f)
            return
        egrid, known_spec = f["egrid"][:], f["known_spec"][:]
        states = f["states"]
        specs = [parse_axis(a) for a in args.axes] if args.axes else \
            [FULL_AXES["gamma"], FULL_AXES["rmax"], FULL_AXES["m"]]
        axes = [axis(s) for s in specs]
        shape = tuple(len(a) for a in axes)
        print(f"states {states.shape}, grid {shape}")
        if states.shape[:3] != shape or states.shape[3] != len(SPECIES):
            sys.exit("states shape does not match the grid; check --axes")
        if states.shape[4] != egrid.size * known_spec.size:
            sys.exit("state length != len(egrid) * len(known_spec)")

        fits = {k: DEFAULT_FITS[k] for k in [x.strip() for x in args.fits.split(",") if x.strip()]}
        for spec in args.extra_fit:
            label, grp, det, model = spec.split("|")
            fits[label] = (grp, det, model)
        missing = [k for k, v in fits.items() if v[0] not in f]
        for k in missing:
            print(f"  fit {k!r} ({fits[k][0]}) not in the file, skipped")
            fits.pop(k)

        # best-fit indices of the exported fits are always kept
        keep = [set(), set(), set()]
        for label, (grp, _, _) in fits.items():
            c = first_component(f[grp]["chi2"][...]).astype(float)
            b = np.unravel_index(np.nanargmin(c), c.shape)
            for k in range(3):
                keep[k].add(int(b[k]))
        glo, ghi = (float(x) for x in args.gamma_range.split(","))
        ig = pick(axes[0], glo, ghi, args.gamma_every, keep[0])
        ir = pick(axes[1], axes[1][0], axes[1][-1], args.rmax_every, keep[1])
        im = pick(axes[2], axes[2][0], axes[2][-1], args.m_every, keep[2])
        sel = (ig, ir, im)
        print(f"sub-grid: {len(ig)} gamma x {len(ir)} R_max x {len(im)} m "
              f"= {len(ig) * len(ir) * len(im)} points")

        os.makedirs(args.outdir, exist_ok=True)
        fit_info = [export_fit(f, k, *v, sel, axes, args.outdir) for k, v in fits.items()]

        red = Reducer(egrid, known_spec)
        n = 0
        for a, gi in enumerate(ig):
            for b, ri in enumerate(ir):
                path = os.path.join(args.outdir, f"spec_g{a}_r{b}.npy")
                slab = states[gi, ri, im]  # (n_m, 8, n_state): one read per (gamma, R_max)
                spec = np.zeros((len(im), len(SPECIES), len(ROWS), E_CR.size), np.float32)
                nu = np.zeros((len(im), len(SPECIES), E_NU.size), np.float32)
                for c in range(len(im)):
                    for s in range(len(SPECIES)):
                        rows, nus = red.reduce(np.asarray(slab[c, s], float))
                        spec[c, s], nu[c, s] = rows, nus
                np.save(path, spec)
                np.save(os.path.join(args.outdir, f"nu_g{a}_r{b}.npy"), nu)
                n += 1
            print(f"  gamma {axes[0][gi]:+.2f} done ({n} files)", flush=True)

    lum_done = False
    if args.kernel:
        lum_done = write_lum(args.kernel, [axes[0][i] for i in ig], [axes[1][i] for i in ir],
                             egrid, args.outdir)

    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_file": os.path.abspath(args.hdf5),
        "source_size_bytes": os.path.getsize(args.hdf5),
        "gamma": [float(axes[0][i]) for i in ig],
        "rmax": [float(axes[1][i]) for i in ir],
        "m": [float(axes[2][i]) for i in im],
        "full_axes": {"gamma": axes[0].tolist(), "rmax": axes[1].tolist(), "m": axes[2].tolist()},
        "species": list(SPECIES), "input_spec": list(INPUT_SPEC),
        "rows": ROWS, "groups": [list(g) for g in GROUPS],
        "E_cr": E_CR.tolist(), "E_nu": E_NU.tolist(),
        "spec_file": "spec_g{g}_r{r}.npy", "nu_file": "nu_g{g}_r{r}.npy",
        "spec_units": "E^3 J [GeV^2 cm^-2 s^-1 sr^-1] per unit normalisation (times norm * fraction)",
        "nu_units": "E^2 dN/dE [GeV cm^-2 s^-1 sr^-1], all flavours",
        "fits": fit_info,
        "lum": "lum.npy" if lum_done else None,
    }
    with open(os.path.join(args.outdir, "axes.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"written {n} spectrum files and axes.json to {args.outdir}")


def write_lum(kernel, gammas, rmaxs, egrid, outdir):
    """Injected luminosity above 1e9 GeV per unit normalisation, as in the
    thesis I9 tables (AugerFitSource.integrated_lum)."""
    try:
        import pickle
        from prince_cr.cr_sources import AugerFitSource
    except ImportError:
        print("prince_cr not importable: lum.npy skipped")
        return False
    with open(os.path.expanduser(kernel), "rb") as fh:
        prince_run = pickle.load(fh)
    lum = np.zeros((len(gammas), len(rmaxs), len(SPECIES)))
    for a, g in enumerate(gammas):
        for b, r in enumerate(rmaxs):
            params = {s: (float(g), float(r), 1.0) for s in INPUT_SPEC}
            src = AugerFitSource(prince_run, params=params, m=0.0, norm=1.0)
            lum[a, b] = src.integrated_lum(Emin=1e9)[1]
    np.save(os.path.join(outdir, "lum.npy"), lum)
    print("written lum.npy")
    return True


if __name__ == "__main__":
    main()
