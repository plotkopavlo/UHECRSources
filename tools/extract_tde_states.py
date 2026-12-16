#!/usr/bin/env python
"""Export the propagated TDE states from a collected HDF5 file to one small
.npy file per spectrum, for the UHECRSources browser tool.

Run on the cluster, next to the TDE ``collected*.hdf5``. Needs only numpy and
h5py (no PriNCe, no prince_analysis_tools). The HDF5 file is read slab by
slab, so memory stays small even for a large file.

Layout expected in the HDF5 file (as read by ``plotterTDE.ScanPlotterTDE``):

    egrid       (n_E,)                     energy per nucleon [GeV]
    known_spec  (n_spec,)                  Neucosma ids, sorted
    states      (3, n_R, n_Rmax, n_B, 8, n_spec * n_E)
                 event order dsg, fdr, aalc; 8 injected species
                 H, He, C, N, O, Na, Si, Fe

Output (the format the browser tool reads):

    OUTDIR/egrid.npy, OUTDIR/known_spec.npy
    OUTDIR/state_<event>_<iR>_<iRmax>_<iB>_<species>.npy   one propagated state
    OUTDIR/manifest.json                                    provenance and grid

Examples:

    # look at the file first (no writing)
    python extract_tde_states.py /path/collected_TDE.hdf5 --info

    # export with the flux normalisation c/4pi applied (as plotterTDE does)
    python extract_tde_states.py /path/collected_TDE.hdf5 data_TDE_new --scale c4pi

    # export and compare file by file with the data already in UHECRSources
    python extract_tde_states.py /path/collected_TDE.hdf5 data_TDE_new --scale c4pi \
        --compare ~/UHECRSources/content/data_TDE
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np

EVENTS = ("dsg", "fdr", "aalc")
SPECIES = ("H", "He", "C", "N", "O", "Na", "Si", "Fe")
C_OVER_4PI = 3e10 / (4.0 * np.pi)  # cm/s / sr, same constant as plotterTDE
SCALES = {"none": 1.0, "c4pi": C_OVER_4PI}


def info(f):
    print(f"File: {f.filename}")
    for key in f.keys():
        obj = f[key]
        if hasattr(obj, "shape"):
            print(f"  dataset {key:30s} shape {obj.shape} dtype {obj.dtype}")
        else:
            print(f"  group   {key:30s} ({len(obj.keys())} members)")
    for key, val in f.attrs.items():
        print(f"  attr {key} = {val}")
    if "states" in f:
        for key, val in f["states"].attrs.items():
            print(f"  states.attr {key} = {val}")


def ratio_summary(new, old):
    """Median and spread of new/old where both are clearly non-zero."""
    m = (np.abs(old) > 1e-300) & (np.abs(new) > 1e-300)
    if not m.any():
        return None
    r = new[m] / old[m]
    return float(np.median(r)), float(r.min()), float(r.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hdf5", help="collected HDF5 file of the TDE scan")
    ap.add_argument("outdir", nargs="?", help="output folder (created if needed)")
    ap.add_argument("--dataset", default="states", help="name of the states dataset (default: states)")
    ap.add_argument("--scale", choices=sorted(SCALES), default="c4pi",
                    help="factor applied to every state: c4pi = 3e10/(4 pi), as in plotterTDE (default); none = raw")
    ap.add_argument("--float32", action="store_true", help="store float32 (half the size, ~1e-7 precision)")
    ap.add_argument("--events", default=",".join(EVENTS), help="comma list, default dsg,fdr,aalc")
    ap.add_argument("--compare", metavar="OLD_DIR", help="compare every written file with the same name in OLD_DIR")
    ap.add_argument("--info", action="store_true", help="only print the content of the HDF5 file")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing files in outdir")
    args = ap.parse_args()

    import h5py

    with h5py.File(args.hdf5, "r") as f:
        if args.info or args.outdir is None:
            info(f)
            return
        for key in ("egrid", "known_spec", args.dataset):
            if key not in f:
                sys.exit(f"'{key}' not found in {args.hdf5}; run with --info to see the content")

        egrid = f["egrid"][:]
        known_spec = f["known_spec"][:]
        states = f[args.dataset]
        shape = states.shape
        print(f"{args.dataset} shape {shape}, dtype {states.dtype}")
        if len(shape) != 6 or shape[0] != len(EVENTS) or shape[4] != len(SPECIES):
            sys.exit(f"unexpected shape {shape}; expected (3, n_R, n_Rmax, n_B, 8, n_spec*n_E)")
        if shape[5] != known_spec.size * egrid.size:
            sys.exit(f"state length {shape[5]} != len(known_spec) * len(egrid) = {known_spec.size * egrid.size}")

        os.makedirs(args.outdir, exist_ok=True)
        np.save(os.path.join(args.outdir, "egrid.npy"), egrid)
        np.save(os.path.join(args.outdir, "known_spec.npy"), known_spec)

        scale = SCALES[args.scale]
        dtype = np.float32 if args.float32 else np.float64
        events = [e.strip() for e in args.events.split(",") if e.strip()]
        n_written = n_skipped = n_empty = 0
        cmp_stats = {}  # species -> list of median ratios

        for ev in events:
            t = EVENTS.index(ev)
            for r in range(shape[1]):
                for rm in range(shape[2]):
                    for b in range(shape[3]):
                        slab = states[t, r, rm, b]  # (8, n): one read per grid point
                        for m in range(shape[4]):
                            name = f"state_{ev}_{r}_{rm}_{b}_{m}.npy"
                            path = os.path.join(args.outdir, name)
                            if os.path.exists(path) and not args.overwrite:
                                n_skipped += 1
                                continue
                            arr = (np.asarray(slab[m], dtype=np.float64) * scale).astype(dtype)
                            if not np.any(arr):
                                n_empty += 1
                            np.save(path, arr)
                            n_written += 1
                            if args.compare:
                                old_path = os.path.join(args.compare, name)
                                if os.path.exists(old_path):
                                    s = ratio_summary(arr.astype(np.float64), np.load(old_path))
                                    if s is not None:
                                        cmp_stats.setdefault(SPECIES[m], []).append(s)
            print(f"  {ev}: done")

    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_file": os.path.abspath(args.hdf5),
        "source_size_bytes": os.path.getsize(args.hdf5),
        "source_mtime": datetime.datetime.fromtimestamp(os.path.getmtime(args.hdf5)).isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "states_shape": list(shape),
        "events": list(EVENTS),
        "injected_species": list(SPECIES),
        "file_pattern": "state_<event>_<iR>_<iRmax>_<iB>_<species index>.npy",
        "scale": args.scale,
        "scale_factor": scale,
        "dtype": np.dtype(dtype).name,
        "n_energy": int(egrid.size),
        "n_known_spec": int(known_spec.size),
        "state_layout": "species sorted by Neucosma id, each a block of len(egrid) values (energy per nucleon)",
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)

    print(f"written {n_written}, skipped (exist) {n_skipped}, all-zero states {n_empty}")
    if args.compare:
        if not cmp_stats:
            print("compare: no files with matching names found")
        for sp, vals in cmp_stats.items():
            med = np.array([v[0] for v in vals])
            print(f"compare {sp:2s}: {len(vals):4d} files, new/old median {np.median(med):.6g} "
                  f"(range of medians {med.min():.6g} .. {med.max():.6g})")
        print("A ratio of 1 means the new export equals the files in UHECRSources.")


if __name__ == "__main__":
    main()
