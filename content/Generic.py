"""Interactive explorer for the generic UHECR source population (thesis, Ch. 4).

Identical sources, distributed with a comoving density (1+z)^m, inject eight
mass groups (H ... Fe) with a common spectral index gamma and a rigidity
cutoff R_max (broken exponential, as in the Auger combined fit). The tool
combines precomputed PriNCe propagation results for any composition and
compares the cosmic-ray spectrum, <Xmax>, sigma(Xmax) and the cosmogenic
neutrino flux with the data. The best fits of the thesis (Auger and TA, three
air-shower models) can be loaded with one click, together with their
Delta chi^2 landscape.

Data: `data_generic/` written by `tools/extract_generic_spectra.py` from the
collected HDF5 file of the population scan. Every file holds, per injected
species and per m, E^3 J of five mass groups and the first two lnA moments on
a fixed energy grid; all are linear in the normalisations, so the browser only
adds weighted arrays. Needs numpy, matplotlib and ipywidgets.

Usage (inside the notebook)::

    ui = GenericUI()
    ui.display()
"""

import json
import os
import time
from functools import lru_cache

_T0 = time.time()
_LOG_LINES = []
_LOG_WIDGET = None


def log(msg):
    """Timestamped progress line, shown in the cell and in the UI's log panel."""
    line = f"[generic {time.time() - _T0:7.2f}s] {msg}"
    _LOG_LINES.append(line)
    if _LOG_WIDGET is None:
        print(line, flush=True)
    else:
        _LOG_WIDGET.value = "\n".join(_LOG_LINES[-200:])


log("importing numpy, matplotlib, ipywidgets")
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from ipywidgets import VBox, HBox, HTML
from IPython.display import display
log("imports done")

DATA_DIR = "data_generic"

ELEMENTS = ("H", "He", "C", "N", "O", "Na", "Si", "Fe")
GROUP_STYLE = [  # (label, colour) for the five mass groups of the spectrum panel
    (r"$\mathrm{A} = 1$", "red"), (r"$2 \leq \mathrm{A} \leq 4$", "gray"),
    (r"$5 \leq \mathrm{A} \leq 14$", "green"), (r"$15 \leq \mathrm{A} \leq 28$", "orange"),
    (r"$29 \leq \mathrm{A} \leq 56$", "blue"),
]
E_MIN_FIT = 6e9          # GeV, lower end of the fitted range (thesis Ch. 4)
DE_SCALE = {"Auger": 14.0, "TA": 21.0}   # energy-scale uncertainty [%] = 1 sigma
CONTOURS_2DOF = (2.30, 6.18, 11.83)      # 1, 2, 3 sigma for two parameters
TOTAL_COLOR = "saddlebrown"

# --------------------------------------------------------------------------- #
# <Xmax> / sigma(Xmax) parametrisation (arXiv:1301.6637)                       #
# --------------------------------------------------------------------------- #
# Public sets of arXiv:1301.6637 plus SIBYLL 2.3c (already used in the TDE
# tool). The fits of the thesis use EPOS-LHC, QGSJet-II-04 and SIBYLL 2.3d,
# whose parameter sets are Auger internal: put them into
# `xmax_parameters.json` ({"EPOS-LHC": {"X0": ..., ...}, ...}) next to this
# file to make them selectable; they are then used for the matching fits.

XMAX_SETS = {
    "EPOS 1.99":    {"X0": 809.7, "D": 62.2, "xi": 0.78, "delta": 0.08, "p0": 3279, "p1": -47,
                     "p2": 228, "a0": -0.461, "a1": -0.0041, "b": 0.059, "E0": 1e10},
    "QGSJet-II-03": {"X0": 781.8, "D": 45.8, "xi": -1.13, "delta": 1.71, "p0": 3163, "p1": -237,
                     "p2": 60, "a0": -0.386, "a1": -0.0006, "b": 0.043, "E0": 1e10},
    "SIBYLL 2.1":   {"X0": 795.1, "D": 57.7, "xi": -0.04, "delta": -0.04, "p0": 2785, "p1": -364,
                     "p2": 152, "a0": -0.368, "a1": -0.0049, "b": 0.039, "E0": 1e10},
    "SIBYLL 2.3c":  {"X0": 824.3, "D": 58.4, "xi": -0.38, "delta": 0.59, "p0": 3810, "p1": -405,
                     "p2": 125, "a0": -0.406, "a1": -0.0016, "b": 0.047, "E0": 1e10},
}
if os.path.exists("xmax_parameters.json"):
    with open("xmax_parameters.json") as _fh:
        XMAX_SETS.update(json.load(_fh))
# Model used by each fit -> preferred parametrisation, with a public fallback.
FIT_XMAX = {"EPOS-LHC": ("EPOS-LHC", "EPOS 1.99"),
            "SIBYLL2.3d": ("SIBYLL 2.3d", "SIBYLL 2.3c"),
            "QGSJET-II04": ("QGSJet-II-04", "QGSJet-II-03")}


class XmaxModel:
    def __init__(self, p):
        self.p = p

    def _f(self, E):
        p = self.p
        lg = np.log10(E / p["E0"])
        return lg, p["xi"] - p["D"] / np.log(10) + p["delta"] * lg

    def mean(self, mean_lnA, E):
        lg, fE = self._f(E)
        return self.p["X0"] + self.p["D"] * lg + fE * mean_lnA

    def sigma(self, mean_lnA, var_lnA, E):
        p = self.p
        lg, fE = self._f(E)
        var_p = p["p0"] + p["p1"] * lg + p["p2"] * lg ** 2
        a = p["a0"] + p["a1"] * lg
        sh = var_p * (1 + a * mean_lnA + p["b"] * (var_lnA + mean_lnA ** 2))
        return np.sqrt(np.clip(sh + fE ** 2 * var_lnA, 0, None))


_CSS = """
<style>
.jp-mod-outputsScrolled .jp-Cell-outputArea, .jp-OutputArea.jp-mod-scrolled,
.jp-Cell-outputArea { max-height: none !important; overflow-y: visible !important; }
.gsm-app { max-width: 1100px; font-family: -apple-system, "Segoe UI", Roboto, sans-serif; }
.gsm-header { background: linear-gradient(135deg,#1f3b2f 0%,#2f6b55 100%);
    color:#fff; padding:18px 22px; border-radius:14px; margin-bottom:6px; }
.gsm-header h1 { margin:0; font-size:22px; font-weight:650; }
.gsm-header p { margin:6px 0 0; font-size:13px; opacity:.85; line-height:1.5; }
.gsm-card { border:1px solid #e6e8eb; border-radius:14px; padding:8px 16px 14px;
    margin:10px 0; background:#fff; box-shadow:0 1px 4px rgba(0,0,0,.06); }
.gsm-card-src { border-left:6px solid #2f6b55; }
.gsm-section-title { font-size:13px; font-weight:700; letter-spacing:.04em;
    text-transform:uppercase; color:#7a8794; margin:2px 0 6px; }
.gsm-note { font-size:12px; color:#5c6670; line-height:1.5; }
.gsm-info { font-size:13px; color:#2b3b4a; background:#f4f7f6; border-radius:9px;
    padding:6px 10px; line-height:1.6; }
.gsm-app .widget-button { border-radius:9px; }
.gsm-app .widget-checkbox { width:auto; margin:1px 0; }
.gsm-app .widget-toggle-buttons .widget-toggle-button { margin:0 4px 4px 0; }
</style>
"""


# --------------------------------------------------------------------------- #
# Data access                                                                  #
# --------------------------------------------------------------------------- #

class GenericData:
    """Sub-grid axes, reduced spectra and stored fits from `data_generic/`."""

    def __init__(self, folder=DATA_DIR):
        self.folder = folder
        with open(f"{folder}/axes.json") as fh:
            self.meta = json.load(fh)
        self.gamma = np.array(self.meta["gamma"])
        self.rmax = np.array(self.meta["rmax"])
        self.m = np.array(self.meta["m"])
        self.E = np.array(self.meta["E_cr"])
        self.E_nu = np.array(self.meta["E_nu"])
        self.full = {k: np.array(v) for k, v in self.meta["full_axes"].items()}
        self.fits = {f["label"]: f for f in self.meta["fits"]}
        self.lum = np.load(f"{folder}/lum.npy") if self.meta.get("lum") else None
        log(f"axes: {self.gamma.size} gamma x {self.rmax.size} R_max x {self.m.size} m, "
            f"{len(self.fits)} fits")

    @lru_cache(maxsize=32)
    def spectra(self, ig, ir):
        """(n_m, 8, 7, n_E) and (n_m, 8, n_Enu) for one (gamma, R_max)."""
        log(f"reading spec_g{ig}_r{ir}.npy")
        return (np.load(f"{self.folder}/spec_g{ig}_r{ir}.npy"),
                np.load(f"{self.folder}/nu_g{ig}_r{ir}.npy"))

    @lru_cache(maxsize=16)
    def fit(self, label):
        log(f"reading {self.fits[label]['file']}")
        with np.load(f"{self.folder}/{self.fits[label]['file']}") as z:
            return {k: z[k] for k in z.files}

    def combine(self, ig, ir, im, weights):
        """Weighted sum over injected species -> groups, total, <lnA>, Var(lnA), nu."""
        spec, nu = self.spectra(ig, ir)
        rows = np.tensordot(np.asarray(weights, float), spec[im].astype(float), axes=(0, 0))
        groups = rows[:5]
        total = groups.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = rows[5] / total
            var = rows[6] / total - mean ** 2
        nu_tot = np.tensordot(np.asarray(weights, float), nu[im].astype(float), axes=(0, 0))
        return {"groups": groups, "total": total, "mean_lnA": mean,
                "var_lnA": np.clip(var, 0, None), "nu": nu_tot}

    def i9(self, ig, ir, weights):
        """Energy fractions above 1e9 GeV [%] (needs lum.npy)."""
        if self.lum is None:
            return None
        L = np.asarray(weights, float) * self.lum[ig, ir]
        return 100 * L / L.sum() if L.sum() > 0 else None


# --------------------------------------------------------------------------- #
# The application                                                             #
# --------------------------------------------------------------------------- #

class GenericUI:
    def __init__(self):
        log("reading spectra_data.json")
        with open("spectra_data.json") as fh:
            self.sd = {name: {k: np.asarray(v, dtype=float) for k, v in fields.items()}
                       for name, fields in json.load(fh).items()}
        if not os.path.exists(f"{DATA_DIR}/axes.json"):
            raise FileNotFoundError(
                f"{DATA_DIR}/axes.json not found. Export the spectra on the cluster with "
                "tools/extract_generic_spectra.py and copy the folder to content/{DATA_DIR}/.")
        self.data = GenericData()
        self.syst = {d: {"E": 0.0, "Xmean": 0.0, "SigmaXmean": 0.0} for d in ("Auger", "TA")}
        self.show = {"cr": {"Auger": True, "TA": False},
                     "nu": {"HESE": True, "IC9yr": True, "ICGen2": True, "RNO-G": True,
                            "GRAND200K": True, "Auger2019": True}}
        self.active_fit = None  # fit whose landscape is shown
        self._busy = False
        plt.rcParams.update({"figure.facecolor": "white", "axes.labelsize": 15,
                             "xtick.labelsize": 13, "ytick.labelsize": 13, "font.size": 13,
                             "legend.fontsize": 10.5, "legend.frameon": True})
        self._build_ui()
        log("UI ready")

    # ---- widgets ------------------------------------------------------- #

    def _build_ui(self):
        d = self.data
        header = HTML(
            '<div class="gsm-header"><h1>UHECR sources: generic source population</h1>'
            '<p>Identical sources with a common spectral index &gamma;, a rigidity cutoff '
            'R<sub>max</sub> and a source evolution (1+z)<sup>m</sup>, injecting H to Fe. '
            'Choose the parameters and the composition, or load a best fit of the thesis '
            '(Chapter 4 and Appendix B), and compare spectrum, &lt;X<sub>max</sub>&gt;, '
            '&sigma;(X<sub>max</sub>) and the cosmogenic neutrinos with the data.</p></div>')

        # presets: one button per stored fit
        self.preset = widgets.ToggleButtons(options=["I want to play"] + list(d.fits),
                                            style={"button_width": "auto"})
        self.preset.observe(self._on_preset, names="value")
        preset_card = VBox([HTML('<span class="gsm-section-title">Best fits of the thesis</span>'),
                            self.preset])
        preset_card.add_class("gsm-card")

        # source parameters
        def sel(label, values, fmt):
            w = widgets.SelectionSlider(options=[(fmt(v), i) for i, v in enumerate(values)],
                                        description=label, continuous_update=False,
                                        style={"description_width": "70px"},
                                        layout={"width": "340px"})
            return w

        self.w_gamma = sel("γ", d.gamma, lambda v: f"{v:+.2f}")
        self.w_rmax = sel("R_max [GV]", d.rmax, lambda v: f"{v:.2e}")
        self.w_m = sel("m", d.m, lambda v: f"{v:+.2f}")
        self.w_gamma.value = int(np.argmin(np.abs(d.gamma - 1.5)))
        self.w_rmax.value = int(np.argmin(np.abs(d.rmax - 5e9)))
        self.w_m.value = int(np.argmin(np.abs(d.m + 5)))

        self.w_frac = {e: widgets.BoundedFloatText(value=0.0, min=0, max=100, step=0.1,
                                                   description=f"{e} %",
                                                   style={"description_width": "38px"},
                                                   layout={"width": "118px"})
                       for e in ELEMENTS}
        self.w_frac["N"].value = 100.0
        frac_box = HBox([VBox([self.w_frac[e] for e in ELEMENTS[:4]]),
                         VBox([self.w_frac[e] for e in ELEMENTS[4:]])])

        self.w_norm_mode = widgets.RadioButtons(
            options=[("Scale to the Auger spectrum", "auto"), ("Fixed normalisation", "fixed")],
            value="auto", layout={"width": "auto"})
        self.w_norm = widgets.FloatText(value=1.0, description="norm",
                                        style={"description_width": "40px"},
                                        layout={"width": "180px"})
        self.w_fit_src = widgets.Dropdown(options=list(d.fits), description="from fit",
                                          style={"description_width": "60px"},
                                          layout={"width": "260px"})
        self.w_take = widgets.Button(description="Best composition at this point",
                                     icon="download", layout={"width": "250px"})
        self.w_take.on_click(lambda _b: self._take_from_fit())
        self.w_info = HTML()

        params = VBox([HTML("<b>Source parameters</b>"), self.w_gamma, self.w_rmax, self.w_m,
                       HTML('<span class="gsm-note">Values of the exported sub-grid.</span>')],
                      layout={"width": "360px"})
        comp = VBox([HTML("<b>Injected fractions at 10<sup>9</sup> GeV</b> "
                          '<span class="gsm-note">(normalised to 100 %)</span>'), frac_box])
        norm = VBox([HTML("<b>Normalisation</b>"), self.w_norm_mode, self.w_norm,
                     HTML("<b>Composition from a fit</b>"), self.w_fit_src, self.w_take])
        src_card = VBox([HTML('<span class="gsm-section-title">Source population</span>'),
                         HBox([params, comp, norm],
                              layout={"flex_flow": "row wrap", "grid_gap": "8px 28px"}),
                         self.w_info])
        src_card.add_class("gsm-card")
        src_card.add_class("gsm-card-src")

        # data, air-shower model, systematics
        self.cr_checks = self._checks([("Auger 2019", "Auger", True), ("TA 2019", "TA", False)], "cr")
        self.nu_checks = self._checks(
            [("IceCube HESE", "HESE", True), ("IceCube 9 yr", "IC9yr", True),
             ("IceCube-Gen2", "ICGen2", True), ("RNO-G", "RNO-G", True),
             ("GRAND200k", "GRAND200K", True), ("Auger 2019", "Auger2019", True)], "nu")
        self.w_xmax = widgets.RadioButtons(options=list(XMAX_SETS), value=self._default_xmax(),
                                           layout={"width": "auto"})
        self.w_landscape = widgets.Checkbox(value=True, description="Show Δχ² landscape of the fit",
                                            indent=False)
        self.syst_widgets = {}
        syst_rows = []
        for field, short, lim, step in (("E", "E", 42, 0.1), ("Xmean", "⟨X⟩", 300, 1),
                                        ("SigmaXmean", "σ(X)", 300, 1)):
            row = []
            for det in ("Auger", "TA"):
                w = widgets.BoundedFloatText(value=0.0, min=-lim, max=lim, step=step,
                                             description=f"{short} {det}",
                                             style={"description_width": "78px"},
                                             layout={"width": "158px"})
                w.observe(lambda ch, d_=det, f=field: self._set_syst(d_, f, ch["new"]),
                          names="value")
                self.syst_widgets[(det, field)] = w
                row.append(w)
            syst_rows.append(HBox(row))
        data_card = VBox([
            HTML('<span class="gsm-section-title">Data, systematics &amp; air-shower model</span>'),
            HBox(layout={"flex_flow": "row wrap", "grid_gap": "8px 28px"}, children=[
                VBox([HTML("<b>UHECR data</b>")] + self.cr_checks),
                VBox([HTML("<b>Neutrino data</b>")] + self.nu_checks),
                VBox([HTML("<b>⟨X<sub>max</sub>⟩ model</b>"), self.w_xmax]),
                VBox([HTML("<b>Systematic shifts</b> "
                           '<span class="gsm-note">E in %, X<sub>max</sub> in % of the '
                           'systematic uncertainty</span>')] + syst_rows + [self.w_landscape]),
            ])])
        data_card.add_class("gsm-card")

        self.plot_button = widgets.Button(description="Create plot", icon="chart-line",
                                          button_style="primary")
        self.plot_button.on_click(lambda _b: self.plot())
        self.w_auto = widgets.Checkbox(value=False, description="Update on every change",
                                       indent=False)
        for w in (self.w_gamma, self.w_rmax, self.w_m):
            w.observe(self._on_change, names="value")
        self.output = widgets.Output()

        self.box_ui = VBox([HTML(_CSS), header, preset_card, src_card, data_card,
                            HBox([self.plot_button, self.w_auto],
                                 layout={"align_items": "center", "grid_gap": "16px"}),
                            self.output])
        self.box_ui.add_class("gsm-app")

    def _checks(self, items, kind):
        boxes = []
        for desc, key, val in items:
            cb = widgets.Checkbox(value=val, description=desc, indent=False)
            cb.observe(lambda ch, k=key: self.show[kind].__setitem__(k, ch["new"]), names="value")
            boxes.append(cb)
        return boxes

    def _default_xmax(self):
        return "EPOS-LHC" if "EPOS-LHC" in XMAX_SETS else "EPOS 1.99"

    def _set_syst(self, det, field, value):
        self.syst[det][field] = value

    def _on_change(self, _change):
        if self.w_auto.value and not self._busy:
            self.plot()

    # ---- state --------------------------------------------------------- #

    def _index(self):
        return self.w_gamma.value, self.w_rmax.value, self.w_m.value

    def _fractions(self):
        f = np.array([self.w_frac[e].value for e in ELEMENTS], float)
        return f / f.sum() if f.sum() > 0 else np.full(8, 1 / 8)

    def _set_fractions(self, frac):
        frac = np.asarray(frac, float)
        frac = frac / frac.sum() if frac.sum() > 0 else frac
        for e, v in zip(ELEMENTS, frac):
            self.w_frac[e].value = round(100 * float(v), 4)

    def _fit_at(self, label, ig, ir, im):
        z = self.data.fit(label)
        out = {"chi2": float(z["chi2"][ig, ir, im])}
        if "fractions" in z:
            out["fractions"] = np.asarray(z["fractions"][ig, ir, im], float)
        if "norm" in z:
            out["norm"] = float(z["norm"][ig, ir, im])
        for k in ("delta_E", "xmax_shift", "sigma_shift"):
            if k in z:
                out[k] = np.atleast_1d(np.asarray(z[k][ig, ir, im], float))
        return out

    def _apply_fit_shifts(self, label, values):
        det = self.data.fits[label]["detector"]
        dets = ["Auger", "TA"] if values.get("delta_E", np.zeros(1)).size > 1 else [det]
        for d in ("Auger", "TA"):
            for f in ("E", "Xmean", "SigmaXmean"):
                self.syst_widgets[(d, f)].value = 0.0
        for col, d in enumerate(dets):
            if "delta_E" in values:
                self.syst_widgets[(d, "E")].value = round(float(values["delta_E"][col]) * DE_SCALE[d], 2)
            if "xmax_shift" in values:
                self.syst_widgets[(d, "Xmean")].value = round(float(values["xmax_shift"][col]) * 100, 1)
            if "sigma_shift" in values:
                self.syst_widgets[(d, "SigmaXmean")].value = round(float(values["sigma_shift"][col]) * 100, 1)
        if det == "TA":
            self.cr_checks[1].value = True
            self.cr_checks[0].value = False
        else:
            self.cr_checks[0].value = True

    def _take_from_fit(self, label=None, replot=True):
        label = label or self.w_fit_src.value
        ig, ir, im = self._index()
        v = self._fit_at(label, ig, ir, im)
        if "fractions" in v:
            self._set_fractions(v["fractions"])
        if "norm" in v:
            self.w_norm.value = float(v["norm"])
            self.w_norm_mode.value = "fixed"
        self._apply_fit_shifts(label, v)
        model = FIT_XMAX.get(self.data.fits[label]["xmax_model"])
        if model:
            self.w_xmax.value = model[0] if model[0] in XMAX_SETS else model[1]
        self.active_fit = label
        log(f"composition, normalisation and shifts from {label} at this grid point "
            f"(chi2 {v['chi2']:.1f})")
        if replot:
            self.plot()

    def _on_preset(self, change):
        label = change["new"]
        if label == "I want to play":
            self.active_fit = None
            return
        fit = self.data.fits[label]
        g, r, m = fit["best"]
        self._busy = True
        self.w_gamma.value = int(np.argmin(np.abs(self.data.gamma - g)))
        self.w_rmax.value = int(np.argmin(np.abs(np.log(self.data.rmax / r))))
        self.w_m.value = int(np.argmin(np.abs(self.data.m - m)))
        self.w_fit_src.value = label
        self._busy = False
        self._take_from_fit(label)

    # ---- physics ------------------------------------------------------- #

    def _model(self):
        ig, ir, im = self._index()
        frac = self._fractions()
        unit = self.data.combine(ig, ir, im, frac)
        if self.w_norm_mode.value == "auto":
            scale = self._scale_to_auger(unit["total"])
            self.w_norm.value = float(scale)
        else:
            scale = self.w_norm.value
        res = {k: (v * scale if k in ("groups", "total", "nu") else v) for k, v in unit.items()}
        res.update(frac=frac, norm=scale, index=(ig, ir, im))
        return res

    def _scale_to_auger(self, total):
        """Least-squares factor of the model to the Auger spectrum above E_min (shifted data)."""
        a = self.sd["auger2019"]
        s = 1 + self.syst["Auger"]["E"] / 100
        E = a["energy"] * s
        D = a["spectrum"] * s ** 2
        err = 0.5 * (a["lower_err"] + a["upper_err"]) * s ** 2
        ok = (E >= E_MIN_FIT) & (D > 0) & (err > 0) & (E <= self.data.E[-1])
        good = total > 0
        if not ok.any() or good.sum() < 2:
            return 1.0
        M = np.exp(np.interp(np.log(E[ok]), np.log(self.data.E[good]), np.log(total[good])))
        w = 1 / err[ok] ** 2
        return float(np.sum(w * M * D[ok]) / np.sum(w * M * M))

    # ---- plotting ------------------------------------------------------ #

    def plot(self):
        log("plot requested")
        try:
            self._plot()
        except Exception:
            import traceback
            log("ERROR while plotting:\n" + traceback.format_exc())
            raise

    def _plot(self):
        res = self._model()
        xm = XmaxModel(XMAX_SETS[self.w_xmax.value])
        self._update_info(res)
        landscape = self.w_landscape.value and self.active_fit is not None
        with self.output:
            self.output.clear_output(wait=True)
            fig = plt.figure(figsize=(14, 14.2 if landscape else 9.8))
            gs = fig.add_gridspec(3 if landscape else 2, 6,
                                  height_ratios=(1, 0.66, 0.62) if landscape else (1, 0.66),
                                  hspace=0.36, wspace=1.4, top=0.95, bottom=0.05,
                                  left=0.07, right=0.95)
            ax_cr = fig.add_subplot(gs[0, :3])
            ax_nu = fig.add_subplot(gs[0, 3:])
            ax_xm = fig.add_subplot(gs[1, :3])
            ax_xs = fig.add_subplot(gs[1, 3:])
            self._plot_cr(ax_cr, res)
            self._plot_nu(ax_nu, res)
            self._plot_xmax(ax_xm, ax_xs, res, xm)
            if landscape:
                self._plot_landscape([fig.add_subplot(gs[2, 2 * k:2 * k + 2]) for k in range(3)])
            g, r, m = (self.data.gamma[res["index"][0]], self.data.rmax[res["index"][1]],
                       self.data.m[res["index"][2]])
            fig.suptitle(f"Generic source population:  γ = {g:.2f},  R$_{{max}}$ = {r:.2e} GV,  "
                         f"m = {m:+.2f}", color="gray", fontsize=19, weight="bold", y=0.99)
            plt.show()
        log("plot done")

    def _plot_cr(self, ax, res):
        E = self.data.E
        for (label, color), y in zip(GROUP_STYLE, res["groups"]):
            ax.loglog(E, y, color=color, lw=2, alpha=0.35, label=label)
        ax.loglog(E, res["total"], color=TOTAL_COLOR, lw=3, label="Total")
        for det, key, fmt, color in (("Auger", "auger2019", "o", "black"),
                                     ("TA", "TA2019", "s", "tab:brown")):
            if not self.show["cr"][det]:
                continue
            a = self.sd[key]
            s = 1 + self.syst[det]["E"] / 100
            ax.errorbar(a["energy"] * s, a["spectrum"] * s ** 2,
                        yerr=(a["lower_err"] * s ** 2, a["upper_err"] * s ** 2),
                        fmt=fmt, color=color, ms=5, label=f"{det} 2019")
        lower = min(self.syst[d]["E"] for d in ("Auger", "TA") if self.show["cr"][d]) \
            if any(self.show["cr"].values()) else 0.0
        ax.axvspan(1e9, E_MIN_FIT * (1 + lower / 100), color="gray", alpha=0.3, lw=0)
        ax.set_xlim(1e9, 3e11)
        ax.set_ylim(1, 6e2)
        ax.set_xlabel("E [GeV]")
        ax.set_ylabel(r"$E^3 J$ [GeV$^2$ cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
        ax.legend(ncol=3, loc="lower left", fontsize=9)

    def _plot_nu(self, ax, res):
        sd, on = self.sd, self.show["nu"]
        plt.sca(ax)
        if on["HESE"]:
            h = sd["HESE"]
            plt.errorbar(h["energy"], h["flux"], (h["lower_err"], h["upper_err"]),
                         uplims=h["upper_err"] == 0, xerr=(h["energy"] * 0.3, h["energy"] * 0.43),
                         ls="none", color="k")
            plt.text(2e5, 7e-8, "HESE", color="k")
        for key, name, color, txt in (("ic_9yr", "IC9yr", "blue", (8e6, 3e-8, "IC 9 year")),
                                      ("rno_g_2020", "RNO-G", "tab:olive", (3.5e8, 1e-8, "RNO-G")),
                                      ("GRAND200K_new", "GRAND200K", "r", (1.6e9, 2e-9, "GRAND\n200k"))):
            if on[name]:
                fac = 0.5 if name == "RNO-G" else 1.0
                plt.loglog(sd[key]["energy"], sd[key]["limit"] * fac, color=color, lw=1)
                plt.text(*txt[:2], txt[2], color=color)
        if on["ICGen2"]:
            g2 = sd["gen2"]
            plt.loglog(g2["energy"], g2["limit"], color="k", lw=0.9)
            plt.text(2.7e7, g2["limit"][g2["limit"].size // 15] * 0.55, "IC Gen2", color="k")
        if on["Auger2019"]:
            p = sd["PAO_nu_2019"]
            plt.loglog(p["energy"], p["limit"], color="magenta", lw=0.9)
            plt.text(p["energy"][0] * 2, p["limit"][0] * 0.5, "Auger 2019", color="magenta")
        nu = res["nu"]
        ok = nu > 0
        if ok.any():
            plt.loglog(self.data.E_nu[ok], nu[ok], color=TOTAL_COLOR, lw=3, label="Cosmogenic")
            plt.legend(loc="upper right")
        plt.axis([2e4, 2e10, 1e-11, 9e-7])
        plt.xlabel("E [GeV]")
        plt.ylabel(r"$E^2\, dN/dE$ [GeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")

    def _plot_xmax(self, ax_m, ax_s, res, xm):
        E = self.data.E
        ok = res["total"] > 0
        for A, c, name in zip((1, 4, 14, 56), ("red", "gray", "green", "blue"), ("H", "He", "N", "Fe")):
            ax_m.semilogx(E, xm.mean(np.log(A), E), color=c, lw=1)
            ax_s.semilogx(E, xm.sigma(np.log(A), 0.0, E), color=c, lw=1)
            i = np.argmin(np.abs(E - 1e11))
            ax_m.annotate(name, (1.05e11, xm.mean(np.log(A), E)[i]), color=c, annotation_clip=False)
            ax_s.annotate(name, (1.05e11, xm.sigma(np.log(A), 0.0, E)[i]), color=c,
                          annotation_clip=False)
        ax_m.semilogx(E[ok], xm.mean(res["mean_lnA"][ok], E[ok]), color=TOTAL_COLOR, lw=2.5,
                      label=f"Model ({self.w_xmax.value})")
        ax_s.semilogx(E[ok], xm.sigma(res["mean_lnA"][ok], res["var_lnA"][ok], E[ok]),
                      color=TOTAL_COLOR, lw=2.5, label=f"Model ({self.w_xmax.value})")
        for det, mk, sk, fmt, color in (("Auger", "Xmax2019", "XRMS2019", "o", "black"),
                                        ("TA", "XmaxTA2018", "XRMSTA2018", "s", "tab:brown")):
            if self.show["cr"][det]:
                self._xmax_data(ax_m, self.sd[mk], det, "Xmean", fmt, color)
                self._xmax_data(ax_s, self.sd[sk], det, "SigmaXmean", fmt, color)
        for ax, lim, lab in ((ax_m, (650, 900), r"$\langle X_\mathrm{max}\rangle$ [g cm$^{-2}$]"),
                             (ax_s, (10, 70), r"$\sigma(X_\mathrm{max})$ [g cm$^{-2}$]")):
            ax.axvspan(1e8, E_MIN_FIT, color="gray", alpha=0.3, lw=0)
            ax.set_xlim(1e9, 1e11)
            ax.set_ylim(*lim)
            ax.set_xlabel("E [GeV]")
            ax.set_ylabel(lab)
            ax.legend(loc="upper right", fontsize=9)

    def _xmax_data(self, ax, data, det, field, fmt, color):
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        boxes = [Rectangle((x - xl, y - yl), xl + xu, yl + yu) for x, y, xl, xu, yl, yu in
                 zip(data["energy"], data["val"], data["energy_Low"], data["energy_Up"],
                     data["sys_Low"], data["sys_Up"])]
        ax.add_collection(PatchCollection(boxes, facecolor="gray" if det == "Auger" else "tab:brown",
                                          alpha=0.35 if det == "Auger" else 0.15, edgecolor="none"))
        syst = self.syst[det][field]
        corr = syst * (data["sys_Up"] if syst > 0 else data["sys_Low"]) / 100
        ax.errorbar(data["energy"], data["val"] + corr, xerr=(data["energy_Low"], data["energy_Up"]),
                    yerr=(data["stat"], data["stat"]), fmt=fmt, ms=5, color=color,
                    label=f"{det} data")

    def _plot_landscape(self, axes):
        label = self.active_fit
        z = self.data.fit(label)
        full = self.data.full
        best = z["best_params"]
        ig, ir, im = self._index()
        cur = (self.data.gamma[ig], self.data.rmax[ir], self.data.m[im])
        panels = (("profile_gamma_rmax", full["gamma"], full["rmax"], 0, 1, "γ", "R$_{max}$ [GV]"),
                  ("profile_gamma_m", full["gamma"], full["m"], 0, 2, "γ", "m"),
                  ("profile_rmax_m", full["rmax"], full["m"], 1, 2, "R$_{max}$ [GV]", "m"))
        for ax, (key, x, y, ix, iy, lx, ly) in zip(axes, panels):
            prof = np.asarray(z[key], float).T  # rows: y, cols: x
            pc = ax.pcolormesh(x, y, np.sqrt(np.clip(prof, 0, None)), cmap="viridis_r",
                               vmin=0, vmax=5, shading="auto")
            ax.contour(x, y, prof, levels=CONTOURS_2DOF, colors=["orange", "seagreen", "dodgerblue"],
                       linewidths=1.5)
            ax.plot(best[ix], best[iy], "o", color="white", ms=8, mec="k", label="best fit")
            ax.plot(cur[ix], cur[iy], "x", color="red", ms=10, mew=2.5, label="this plot")
            if key.startswith("profile_rmax"):
                ax.set_xscale("log")
            if "rmax" in key and key.endswith("rmax"):
                ax.set_yscale("log")
            ax.set_xlabel(lx)
            ax.set_ylabel(ly)
        axes[0].legend(loc="lower left", fontsize=8)
        cb = plt.colorbar(pc, ax=axes, fraction=0.025, pad=0.01)
        cb.set_label(r"$\sqrt{\Delta\chi^2}$")
        axes[1].set_title(f"{label}: Δχ² profiles (contours 1, 2, 3σ)", fontsize=12, color="gray")

    def _update_info(self, res):
        ig, ir, im = res["index"]
        parts = [f"norm = {res['norm']:.3g}"]
        i9 = self.data.i9(ig, ir, res["frac"])
        if i9 is not None:
            parts.append("I<sup>9</sup> [%]: " + ", ".join(
                f"{e} {v:.1f}" for e, v in zip(ELEMENTS, i9) if v >= 0.05))
        else:
            parts.append("injected fractions [%]: " + ", ".join(
                f"{e} {100 * v:.1f}" for e, v in zip(ELEMENTS, res["frac"]) if v >= 5e-4))
        if self.active_fit:
            v = self._fit_at(self.active_fit, ig, ir, im)
            fit = self.data.fits[self.active_fit]
            parts.append(f"{self.active_fit}: χ² at this point (best composition) "
                         f"{v['chi2']:.1f}, minimum {fit['chi2_min']:.1f}")
        self.w_info.value = '<div class="gsm-info">' + " &nbsp;|&nbsp; ".join(parts) + "</div>"

    # ---- entry point --------------------------------------------------- #

    def display(self):
        global _LOG_WIDGET
        _LOG_WIDGET = widgets.Textarea(value="\n".join(_LOG_LINES), disabled=True,
                                       layout=widgets.Layout(width="100%", height="160px"))
        log_box = widgets.Accordion(children=[_LOG_WIDGET], titles=("Log",))
        return display(VBox([self.box_ui, log_box]))
