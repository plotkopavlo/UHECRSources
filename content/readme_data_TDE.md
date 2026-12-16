# `data_TDE/`: propagated TDE spectra

Precomputed PriNCe propagation results for the three tidal disruption events
(AT2019dsg, AT2019fdr, AT2019aalc), one file per spectrum, so the browser tool
reads only the files it needs for the current plot.

## Files

| File | Content |
|---|---|
| `egrid.npy` | Energy grid per nucleon [GeV], 88 points |
| `known_spec.npy` | Neucosma ids of the 91 propagated species (sorted) |
| `state_<event>_<iR>_<iRmax>_<iB>_<m>.npy` | One propagated state, 91 × 88 values |
| `manifest.json` | Provenance of the export (source HDF5 file, date, scale), written by `tools/extract_tde_states.py` |

- `event`: `dsg`, `fdr`, `aalc`
- `iR`: index into the radius grid `RADIUS` in `TDE.py` (13 values, 5e16 to 5e18 cm)
- `iRmax`: index into `RIGIDITY_MAX` (13 values, 1 to 50 EV)
- `iB`: index into `B_FIELD` (one value)
- `m`: injected species, in the order H, He, C, N, O, Na, Si, Fe

3 events × 13 × 13 × 1 × 8 species = 4056 state files.

## State layout

A state is the PriNCe state vector: the species of `known_spec` in order, each
a block of `len(egrid)` values holding the spectrum in energy per nucleon,
already multiplied by c/4π (as in `plotterTDE`). `tde_result.PropagationResult`
reads it without PriNCe:

```python
import numpy as np
from tde_result import PropagationResult

egrid = np.load("data_TDE/egrid.npy")
known_spec = np.load("data_TDE/known_spec.npy")
res = PropagationResult(np.load("data_TDE/state_dsg_4_4_0_3.npy"), egrid, known_spec)

E, E3J = res.get_solution_group("CR")          # all nuclei, E^3 J
E, mean_lnA, var_lnA = res.get_lnA([s for s in res.known_species if s >= 100])
E, nu = res.get_solution_group([16])           # source neutrinos (E^3 dN/dE)
```

Results can be added and multiplied by numbers, like PriNCe results.

## Regenerating the files

On the cluster, next to the TDE `collected*.hdf5` (needs numpy and h5py only):

```bash
python tools/extract_tde_states.py /path/collected_TDE.hdf5 --info          # inspect
python tools/extract_tde_states.py /path/collected_TDE.hdf5 data_TDE_new \
       --compare content/data_TDE                                          # export + check
```

Copy `data_TDE_new/` over `content/data_TDE/`.
