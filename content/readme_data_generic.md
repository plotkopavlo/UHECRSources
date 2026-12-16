# `data_generic/`: the generic source population (thesis, Chapter 4)

Read by `Generic.py` / `Generic.ipynb`. Written by `tools/extract_generic_spectra.py`
from the collected HDF5 file of the population scan.

## Model

Identical sources with comoving density ∝ (1+z)^m inject eight species
(H, He, C, N, O, Na, Si, Fe) with

    Q_A(E) ∝ f_A (E / 1e9 GeV)^-γ × { 1                     E < Z_A R_max
                                     { exp(1 − E / Z_A R_max)  otherwise

PriNCe propagated every species separately on the grid
γ = −4 … 2.5 (131), R_max = 10^8.5 … 10^11.5 GV (61), m = −12 … 6 (109).

## Files

| File | Content |
|---|---|
| `axes.json` | Sub-grid values (`gamma`, `rmax`, `m`), full grid, energy grids, row layout, list of fits, provenance |
| `spec_g<i>_r<j>.npy` | float32 `(n_m, 8, 7, n_E)` for γ index i and R_max index j of the sub-grid |
| `nu_g<i>_r<j>.npy` | float32 `(n_m, 8, n_Eν)`, all-flavour E² dN/dE |
| `fit_<label>.npz` | One stored fit: χ², norm, fractions, shifts on the sub-grid; Δχ² profiles on the full grid; best-fit point |
| `lum.npy` | Optional: injected luminosity above 1e9 GeV per unit normalisation `(n_γ, n_Rmax, 8)`, for I⁹ fractions |

The 7 rows of a spectrum file, per injected species and per m, on the total
energy grid `E_cr` (1e9 … 3.2e11 GeV, 10 per decade):

1. to 5. E³J of the mass groups A = 1, 2–4, 5–14, 15–28, 29–56
6. Σ_A ln A · E³J_A
7. Σ_A (ln A)² · E³J_A

All rows are linear in the injected normalisations, so for weights
w_s = norm × f_s the browser computes `rows = Σ_s w_s spec[m, s]`, then
total = rows[0:5].sum(), ⟨ln A⟩ = rows[5] / total and
Var(ln A) = rows[6] / total − ⟨ln A⟩². This agrees with PriNCe's combined
result to ~0.2 % in flux and ~0.002 in ⟨ln A⟩ (the only difference is the
order of summation and log-log interpolation).

Sub-grid by default: γ from −1.0 to 2.5 in steps of 0.1, every second R_max
(0.1 dex), m in steps of 1, plus the best-fit point of every exported fit,
so the presets reproduce the thesis fits exactly. About 36 × 31 × 21 points,
1 100 files of ~140 kB, ~160 MB.

## Producing the files (on the cluster)

```bash
cd /path/to/scan_3D_talys_population_final
python extract_generic_spectra.py collected_2T_sigma_xmax.hdf5 --info      # check the layout
python extract_generic_spectra.py collected_2T_sigma_xmax.hdf5 data_generic \
       --kernel ~/homepavlo/prince/prince_kernels_plotko/prince_run_talys_test.ppo
```

Needs numpy and h5py; `--kernel` (optional, for `lum.npy`) also needs prince_cr.
The file is read one (γ, R_max) slab at a time. Options: `--gamma-range`,
`--gamma-every`, `--rmax-every`, `--m-every` to change the sub-grid,
`--fits` / `--extra-fit` to choose the fits. Copy `data_generic/` to
`content/data_generic/` and push.

## ⟨X_max⟩ parametrisations

The fits of the thesis use EPOS-LHC, QGSJet-II-04 and SIBYLL 2.3d. Their
parameter sets for the ⟨X_max⟩/σ(X_max) parametrisation are Auger internal and
are not in this repository. Without them the tool uses the public sets
(EPOS 1.99, QGSJet-II-03, SIBYLL 2.1) and SIBYLL 2.3c. To use the thesis sets,
put a file `xmax_parameters.json` next to `Generic.py`:

```json
{"EPOS-LHC": {"X0": ..., "D": ..., "xi": ..., "delta": ..., "p0": ..., "p1": ...,
              "p2": ..., "a0": ..., "a1": ..., "b": ..., "E0": 1e10},
 "QGSJet-II-04": {...}, "SIBYLL 2.3d": {...}}
```

The presets then select the set of the fit's air-shower model automatically.
