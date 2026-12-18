"""Fit panel of the TDE tool: chi2 fit of AT2019aalc and AT2019fdr in the browser.

For each event the radius and R_max are either fixed or scanned over the
grid, the composition is fixed (the composition chosen in the event card) or
fitted species by species, and the local rate is always fitted. The three
systematic shifts are fitted or held at the values of the systematics card.
For every grid combination Minuit minimises the penalised chi2 of the thesis
(``uhecr_fit``, a copy of prince_analysis: Auger 2019 spectrum above 6e9 GeV,
upper limits from 2e9 GeV, <Xmax>, sigma(Xmax), one-sided IceCube neutrino
term); the best combination is reported and can be plotted.

AT2019dsg is not fitted.
"""

import asyncio
import itertools
import time

import numpy as np
import ipywidgets as widgets
from ipywidgets import VBox, HBox, HTML

from uhecr_fit import datasets
from uhecr_fit.chi2 import Chi2, LEGACY
from uhecr_fit.fit import FitSetup, nuisance_block, run_fit
from uhecr_fit.templates import TemplateSet

FIT_EVENTS = ("aalc", "fdr")
MAX_COMBINATIONS = 400
NORM_LIMITS = (-6.0, 4.0)        # log10 of the local rate / species normalisation
DEFAULT_FREE_SPECIES = ("H", "He", "N", "Na", "Fe")
STEPS = [{"migrad": 20000}, {"migrad_if_invalid": 20000}]
NEUTRINO = ("icecube_hese", "icecube_ehe_9yr")
DE_SCALE = 14.0                  # Auger energy-scale uncertainty [%]


class FitPanel:
    def __init__(self, ui, tde):
        self.ui = ui          # the TDEsUI instance
        self.tde = tde        # the TDE module (constants, log, PropagationResult)
        self._templates = {}
        self._stop = False
        self.best = None
        self._build()

    # ---- widgets ------------------------------------------------------- #

    def _build(self):
        T = self.tde
        self.ev = {}
        rows = []
        for key in FIT_EVENTS:
            radius = widgets.Dropdown(
                options=[("free (scan)", -1)] + [(f"{r:.2e}", i) for i, r in enumerate(T.RADIUS)],
                value=-1, description="Radius [cm]", style={"description_width": "80px"},
                layout={"width": "210px"})
            rmax = widgets.Dropdown(
                options=[("free (scan)", -1)] + [(f"{r:g}", i) for i, r in enumerate(T.RIGIDITY_MAX)],
                value=-1, description="R_max [EV]", style={"description_width": "80px"},
                layout={"width": "210px"})
            comp = widgets.ToggleButtons(options=[("fixed (event card)", "fixed"), ("fitted", "free")],
                                         value="free", style={"button_width": "130px"})
            species = {e: widgets.Checkbox(value=e in DEFAULT_FREE_SPECIES, description=e,
                                           indent=False, layout={"width": "52px"})
                       for e in T.ELEMENTS}
            sp_box = HBox(list(species.values()))
            comp.observe(lambda ch, b=sp_box: setattr(b.layout, "display",
                                                      "flex" if ch["new"] == "free" else "none"),
                         names="value")
            self.ev[key] = {"radius": radius, "rmax": rmax, "comp": comp, "species": species}
            rows.append(VBox([HTML(f"<b>{T.SCENARIO_LABELS[key]}</b>"),
                              HBox([radius, rmax], layout={"grid_gap": "12px"}),
                              comp, sp_box]))
        self.ev["aalc"]["radius"].value = 8
        self.ev["aalc"]["rmax"].value = 4
        self.ev["fdr"]["radius"].value = 2
        self.ev["fdr"]["rmax"].value = 12

        self.free_syst = {f: widgets.Checkbox(value=v, description=d, indent=False)
                          for f, d, v in (("E", "δE", True), ("Xmean", "δ⟨Xmax⟩", True),
                                          ("SigmaXmean", "δσ(Xmax)", False))}
        self.w_nu = widgets.Checkbox(value=True, description="IceCube neutrino constraint",
                                     indent=False)
        self.run_button = widgets.Button(description="Run fit", icon="play", button_style="success")
        self.stop_button = widgets.Button(description="Stop", icon="stop", disabled=True)
        self.plot_button = widgets.Button(description="Plot best fit", icon="chart-line",
                                          disabled=True)
        self.run_button.on_click(lambda _b: self._start())
        self.stop_button.on_click(lambda _b: setattr(self, "_stop", True))
        self.plot_button.on_click(lambda _b: self.plot_best())
        self.progress = widgets.IntProgress(value=0, min=0, max=1, layout={"width": "260px"})
        self.status = HTML()
        self.result = HTML()

        syst = VBox([HTML("<b>Systematic shifts fitted</b> "
                          '<span class="tde-note">(unticked: held at the Auger values of the '
                          'card below)</span>'),
                     HBox(list(self.free_syst.values()), layout={"grid_gap": "14px"}), self.w_nu])
        self.card = VBox([
            HTML('<span class="tde-section-title">Fit (AT2019aalc and AT2019fdr)</span>'),
            HTML('<span class="tde-note">Fixed values or "free (scan)" for radius and R_max; the '
                 'local rate is always fitted. Each grid combination is one Minuit fit. '
                 f'At most {MAX_COMBINATIONS} combinations.</span>'),
            HBox(rows, layout={"flex_flow": "row wrap", "grid_gap": "8px 40px"}),
            syst,
            HBox([self.run_button, self.stop_button, self.progress, self.plot_button],
                 layout={"align_items": "center", "grid_gap": "10px"}),
            self.status, self.result])
        self.card.add_class("tde-card")

    # ---- templates and chi2 -------------------------------------------- #

    def _template_set(self, key, ir, irm):
        k = (key, ir, irm)
        if k not in self._templates:
            res = [self.ui._load_state(key, ir, irm, 0, m) for m in range(len(self.tde.ELEMENTS))]
            self._templates[k] = TemplateSet(res, [f"{key}{e}" for e in self.tde.ELEMENTS],
                                             with_neutrinos=True)
            if len(self._templates) > 300:
                self._templates.pop(next(iter(self._templates)))
        return self._templates[k]

    def _xmax_model(self):
        self.ui.change_xmax_model()
        return self.ui.air_shower_model["model"].model

    def _lum_fraction(self, key, irm):
        """Fixed composition of the event card -> fractions of the templates (as the fit scripts)."""
        T = self.tde
        comp = self.ui.scenarios[key].params["comp"]
        e_p_max = T.RIGIDITY_MAX[irm] * 1e9
        w = comp * np.log(T.Z_NUCLEI * e_p_max / (T.A_NUCLEI * self.ui.E_p_min))
        return w / w.sum()

    def _setup(self, chi2, irm):
        """Parameter set-up: shifts, then per event either one rate or one norm per species."""
        T = self.tde
        syst = self.ui.cr_syst["Auger"]
        start_shifts = [syst["E"] / DE_SCALE, syst["Xmean"] / 100.0, syst["SigmaXmean"] / 100.0]
        names, start, limits, errors, fixed = nuisance_block(
            1, self.free_syst["E"].value, self.free_syst["Xmean"].value,
            self.free_syst["SigmaXmean"].value, start=start_shifts)
        n_sp = len(T.ELEMENTS)
        columns = []
        for j, key in enumerate(FIT_EVENTS):
            e = self.ev[key]
            if e["comp"].value == "fixed":
                col = np.zeros(2 * n_sp)
                col[j * n_sp:(j + 1) * n_sp] = self._lum_fraction(key, irm[key])
                columns.append(col)
                names.append(f"log10_rate_{key}")
                start.append(np.log10(50.0))
            else:
                chosen = [i for i, el in enumerate(T.ELEMENTS) if e["species"][el].value]
                if not chosen:
                    raise ValueError(f"{T.SCENARIO_LABELS[key]}: no species ticked")
                for i in chosen:
                    col = np.zeros(2 * n_sp)
                    col[j * n_sp + i] = 1.0
                    columns.append(col)
                    names.append(f"log10_n_{key}_{T.ELEMENTS[i]}")
                    start.append(np.log10(50.0 / len(chosen)))
            limits += [NORM_LIMITS] * (len(names) - len(limits))
        n_norm = len(columns)
        errors += [0.05] * n_norm
        fixed += [False] * n_norm
        return FitSetup(names, start, limits, errors, fixed, np.array(columns).T,
                        np.zeros(2 * n_sp), 1, list(STEPS))

    def _chi2(self, ir, irm):
        sets = [self._template_set(k, ir[k], irm[k]) for k in FIT_EVENTS]
        nu = [datasets.neutrino(n) for n in NEUTRINO] if self.w_nu.value else []
        return Chi2(sets, datasets.experiments("PAO2019"), self._xmax_model(), LEGACY["tde"], nu)

    # ---- running ------------------------------------------------------- #

    def _grid(self):
        T = self.tde
        axes, n_grid = [], 0
        for key in FIT_EVENTS:
            for what, values in (("radius", T.RADIUS), ("rmax", T.RIGIDITY_MAX)):
                v = self.ev[key][what].value
                axes.append(range(len(values)) if v == -1 else [v])
                n_grid += v == -1
        combos = list(itertools.product(*axes))
        return combos, n_grid

    def _start(self):
        combos, _ = self._grid()
        if len(combos) > MAX_COMBINATIONS:
            self.status.value = (f'<span style="color:#c0392b">{len(combos)} grid combinations: '
                                 f'fix more parameters (at most {MAX_COMBINATIONS}).</span>')
            return
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self._run(combos))   # browser: keeps the page responsive
                return
        except RuntimeError:
            pass
        asyncio.run(self._run(combos))

    async def _run(self, combos):
        T = self.tde
        self._stop = False
        self.run_button.disabled, self.stop_button.disabled = True, False
        self.progress.max, self.progress.value = len(combos), 0
        _, n_grid = self._grid()
        best, t0 = None, time.time()
        T.log(f"fit: {len(combos)} grid combination(s)")
        try:
            try:
                import iminuit  # noqa: F401
            except ImportError:  # browser: install on first use
                self.status.value = "loading iminuit ..."
                import micropip
                await micropip.install("iminuit")
            for n, c in enumerate(combos, 1):
                if self._stop:
                    T.log("fit stopped")
                    break
                ir = {"aalc": c[0], "fdr": c[2]}
                irm = {"aalc": c[1], "fdr": c[3]}
                chi2 = self._chi2(ir, irm)
                setup = self._setup(chi2, irm)
                res = run_fit(chi2, setup)
                if best is None or res.fval < best["res"].fval:
                    best = {"res": res, "ir": ir, "irm": irm, "chi2": chi2, "setup": setup}
                self.progress.value = n
                dt = time.time() - t0
                left = dt / n * (len(combos) - n)
                self.status.value = (f"{n} / {len(combos)} fits, {dt:.0f} s"
                                     + (f", about {left:.0f} s left" if n < len(combos) else "")
                                     + f", best χ² so far {best['res'].fval:.2f}")
                await asyncio.sleep(0)
        except Exception:
            import traceback
            T.log("ERROR in fit:\n" + traceback.format_exc())
            self.status.value = '<span style="color:#c0392b">Fit failed, see the log.</span>'
            raise
        finally:
            self.run_button.disabled, self.stop_button.disabled = False, True
        if best is not None:
            best["n_grid"] = n_grid
            self.best = best
            self.plot_button.disabled = False
            self._show(best)
            T.log(f"fit done: chi2 {best['res'].fval:.2f}")
            self.plot_best()

    # ---- output -------------------------------------------------------- #

    def _event_values(self, best):
        T = self.tde
        n_sp = len(T.ELEMENTS)
        norms = best["res"].norms
        out = {}
        for j, key in enumerate(FIT_EVENTS):
            n = norms[j * n_sp:(j + 1) * n_sp]
            rate = float(n.sum())
            out[key] = {"rate": rate, "frac": n / rate if rate > 0 else n}
        return out

    def _show(self, best):
        T = self.tde
        res, setup = best["res"], best["setup"]
        k = setup.n_free + best["n_grid"]
        n = best["chi2"].n_data + 3
        dof = n - k - 1
        aicc = res.fval + 2 * k + 2 * k * (k + 1) / (n - k - 1)
        parts = {name: sum(v) for name, v in res.parts.items()}
        ev = self._event_values(best)
        err = dict(zip(res.names, res.errors))
        val = dict(zip(res.names, res.values))
        rows = []
        for key in FIT_EVENTS:
            fr = ", ".join(f"{e} {100 * f:.1f}" for e, f in zip(T.ELEMENTS, ev[key]["frac"]) if f >= 5e-4)
            rows.append(f"<tr><td><b>{T.SCENARIO_LABELS[key]}</b></td>"
                        f"<td>{T.RADIUS[best['ir'][key]]:.2e}</td>"
                        f"<td>{T.RIGIDITY_MAX[best['irm'][key]]:g}</td>"
                        f"<td>{ev[key]['rate']:.3g}</td><td>{fr}</td></tr>")
        shifts = []
        for name, label, scale, unit in (("deltaE0", "δE", DE_SCALE, "%"),
                                         ("xmax_shift0", "δ⟨Xmax⟩", 100, "%"),
                                         ("sigma_shift0", "δσ(Xmax)", 100, "%")):
            fixed = setup.fixed[setup.names.index(name)]
            shifts.append(f"{label} = {val[name] * scale:.1f}{unit}"
                          + (" (fixed)" if fixed else f" ± {err[name] * scale:.1f}"))
        valid = "valid" if res.valid else '<span style="color:#c0392b">not valid</span>'
        self.result.value = (
            '<div class="tde-result">'
            f"<b>χ² = {res.fval:.2f}</b> &nbsp; χ²/d.o.f. = {res.fval:.1f}/{dof} &nbsp; AICc = {aicc:.1f}"
            f" &nbsp; ({k} free parameters, {best['n_grid']} of them on the grid; "
            f"Minuit {valid})<br>"
            f"spectrum {parts['spectrum']:.1f}, limits {parts['limits']:.1f}, ⟨Xmax⟩ {parts['xmax']:.1f}, "
            f"σ(Xmax) {parts['sigma_xmax']:.1f}, neutrinos {parts['neutrino']:.1f}, "
            f"shift penalties {res.penalty:.1f}<br>"
            '<table style="margin-top:6px"><tr><th></th><th>radius [cm]</th><th>R_max [EV]</th>'
            '<th>rate [Gpc⁻³ yr⁻¹]</th><th>fractions of the injected templates [%]</th></tr>'
            + "".join(rows) + "</table>" + " &nbsp; ".join(shifts) + "</div>")

    def plot_best(self):
        best = self.best
        if best is None:
            return
        T, ui = self.tde, self.ui
        ev = self._event_values(best)
        res = best["res"]
        val = dict(zip(res.names, res.values))
        ui.syst_widgets[("Auger", "E")].value = round(val["deltaE0"] * DE_SCALE, 2)
        ui.syst_widgets[("Auger", "Xmean")].value = round(val["xmax_shift0"] * 100, 1)
        ui.syst_widgets[("Auger", "SigmaXmean")].value = round(val["sigma_shift0"] * 100, 1)
        frac_lr, index = {}, []
        for key in T.SCENARIOS:
            if key in FIT_EVENTS:
                ir, irm = best["ir"][key], best["irm"][key]
                frac_lr[f"frac_{key}"] = ev[key]["frac"]
                frac_lr[f"lr_{key}"] = ev[key]["rate"]
            else:  # dsg: off
                p = ui.scenarios[key].params
                ir, irm = p["radius_index"], p["r_max_index"]
                frac_lr[f"frac_{key}"] = np.full(len(T.ELEMENTS), 1 / len(T.ELEMENTS))
                frac_lr[f"lr_{key}"] = 1e-5
            index += [ir, irm, 0]
        ui.fit_override = {"frac_lr": frac_lr, "plot_index": tuple(index)}
        ui.plot_data_simple(title=f"Best fit: χ² = {res.fval:.1f}")
