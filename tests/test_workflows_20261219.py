"""Custom workflows (explicit user request, 2026-12-19): the engine in
``opennmr.notebook.workflows`` and the GUI panel in ``opennmr.gui.workflow_panel``."""

import json

import numpy as np
import pytest

from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
from opennmr.io import base as io_base
from opennmr.notebook import workflows as wf

DELAYS = [0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 5.0, 10.0]


def _lor(x, x0, w, a):
    return a * (w / 2) ** 2 / ((x - x0) ** 2 + (w / 2) ** 2)


def _series(t1=2.0, n=8, noise=0.0, seed=0):
    ppm = np.linspace(-10, 10, 2000)
    rng = np.random.default_rng(seed)
    data = np.array([_lor(ppm, 0.5, 0.8, 1 - 2 * np.exp(-t / t1)) + 0.01 for t in DELAYS[:n]])
    data = data + noise * rng.standard_normal(data.shape)
    meta = NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0, pseudo_2d=True)
    return NMRSpectrum(
        data=data, metadata=meta,
        axes=[NMRAxis(kind="index", index=np.arange(1, n + 1)),
              NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)])


def _one_d(a=1.0):
    ppm = np.linspace(-10, 10, 2000)
    meta = NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0)
    return NMRSpectrum(data=_lor(ppm, 0.5, 0.8, a) + 0.01, metadata=meta,
                       axes=[NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)])


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENNMR_WORKFLOW_DIR", str(tmp_path / "wf"))
    return tmp_path / "wf"


# ---------------------------------------------------------------- the model

def test_every_step_type_is_described_and_has_defaults():
    assert set(wf.STEP_GROUPS) >= {t.group for t in wf.STEP_TYPES.values()}
    for key, st in wf.STEP_TYPES.items():
        step = wf.Step(key)
        assert step.params == st.defaults()
        assert isinstance(step.describe(), str) and step.describe()
    info = {d["key"]: d for d in wf.describe_step_types()}
    assert set(info) == set(wf.STEP_TYPES)


def test_add_edit_move_remove_duplicate_disable():
    w = wf.Workflow("w")
    w.add_step("line_broadening", lb_hz=5)
    w.add_step("zero_fill", points=32768)
    w.add_step("line_broadening", index=1, lb_hz=7)
    assert [s.kind for s in w.steps] == ["line_broadening", "line_broadening", "zero_fill"]
    w.edit_step(0, lb_hz=12.5)
    assert w.steps[0].params["lb_hz"] == 12.5 and w.steps[1].params["lb_hz"] == 7
    w.move_step(2, 0)
    assert w.steps[0].kind == "zero_fill"
    w.duplicate_step(0)
    assert len(w.steps) == 4 and w.steps[1].params == w.steps[0].params
    w.set_enabled(1, False)
    assert not w.steps[1].enabled
    w.remove_step(1)
    assert len(w.steps) == 3
    with pytest.raises(wf.WorkflowError):
        w.remove_step(10)
    with pytest.raises(wf.WorkflowError):
        w.edit_step(0, nonsense=1)
    with pytest.raises(wf.WorkflowError):
        w.edit_step(1, lb_hz=-3)
    with pytest.raises(wf.WorkflowError):
        w.add_step("no_such_step")


def test_json_round_trip_and_file(tmp_path):
    w = wf.workflow_from_template("Pseudo-2D T1")
    w.set_enabled(1, False)
    again = wf.Workflow.from_dict(json.loads(w.to_json()))
    assert again.to_dict() == w.to_dict()
    path = tmp_path / "w.json"
    w.save(str(path))
    assert wf.Workflow.load(str(path)).to_dict() == w.to_dict()
    assert "Integrate" in w.describe()


def test_problems_flag_bad_orderings():
    w = wf.Workflow("w", [wf.Step("fit_curve")])
    assert w.problems()
    w = wf.Workflow("w", [wf.Step("extract_slice"), wf.Step("integrate_series", {"regions": "1-2"})])
    assert w.problems()
    assert not wf.workflow_from_template("Pseudo-2D T1").problems()


def test_parsers_round_trip():
    assert wf.parse_regions("4.5-5.5; -10 to -5") == [(4.5, 5.5), (-10.0, -5.0)]
    assert wf.parse_regions("") == []
    assert wf.parse_numbers("1, 2 3\n4") == [1.0, 2.0, 3.0, 4.0]
    peaks = wf.parse_peaks("pseudo_voigt shift=-3.2 fwhm=0.8 A=2 eta=0.4 fix=eta|fwhm\nlorentzian shift=1 fwhm=0.5")
    assert peaks[0]["type"] == "pseudo_voigt" and peaks[0]["shift"] == -3.2
    assert peaks[0]["fixed"]["eta"] and peaks[0]["fixed"]["fwhm"]
    assert peaks[1]["type"] == "lorentzian"
    assert wf.parse_peaks(wf.format_peaks(peaks))[0]["shift"] == -3.2
    with pytest.raises(wf.WorkflowError):
        wf.parse_regions("abc")


# --------------------------------------------------------------- the library

def test_library_save_load_rename_delete(library):
    assert wf.list_workflows() == []
    w = wf.workflow_from_template("Line-broaden, zero-fill and fit")
    wf.save_workflow(w)
    assert wf.list_workflows() == [w.name]
    assert wf.load_workflow(w.name).to_dict() == w.to_dict()
    wf.rename_workflow(w.name, "Mine")
    assert wf.list_workflows() == ["Mine"]
    other = wf.Workflow("Other", [wf.Step("zero_fill")])
    wf.save_workflow(other)
    with pytest.raises(wf.WorkflowError):
        wf.rename_workflow("Mine", "Other")
    wf.delete_workflow("Mine")
    assert wf.list_workflows() == ["Other"]
    with pytest.raises(wf.WorkflowError):
        wf.load_workflow("Mine")
    with pytest.raises(wf.WorkflowError):
        wf.delete_workflow("Mine")


def test_templates_are_valid_and_independent():
    for name in wf.template_names():
        w = wf.workflow_from_template(name)
        assert w.steps
        w.steps.clear()
        assert wf.workflow_from_template(name).steps
    with pytest.raises(wf.WorkflowError):
        wf.workflow_from_template("nope")


# ------------------------------------------------------------------ running

def test_series_integrals_and_curve_fit_recover_t1():
    s = _series(t1=2.0)
    w = wf.workflow_from_template("Pseudo-2D T1")
    w.edit_step(0, regions="-3 to 3")
    w.edit_step(1, x_source="list", x_values=" ".join(str(d) for d in DELAYS))
    r = wf.run_workflow(w, s, label="series")
    assert r.ok, r.error
    row = r.table("curve_fit")[0]
    assert row["T1"] == pytest.approx(2.0, rel=1e-3)
    assert len(r.table("integral_series")) == 8
    assert "Integrate" in r.log_text()


def test_slice_baseline_peak_fit_and_integrate():
    w = wf.Workflow("one slice", [
        wf.Step("extract_slice", {"slice": 8}),
        wf.Step("baseline", {"method": "polynomial", "degree": 1, "regions": "-10 to -6; 6 to 10"}),
        wf.Step("fit_peaks", {"peaks": "lorentzian shift=0.4 fwhm=1", "fit_regions": "-4 to 4"}),
        wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False,
                              "noise_region": "7 to 9"})])
    r = wf.run_workflow(w, _series())
    assert r.ok, r.error
    peak = r.table("peaks")[0]
    assert peak["shift"] == pytest.approx(0.5, abs=1e-3)
    assert peak["fwhm"] == pytest.approx(0.8, abs=0.02)
    assert r.table("integrals")[0]["integral"] > 0.9
    assert r.spectrum.ndim == 1


def test_negative_slice_counts_from_the_end():
    w = wf.Workflow("last", [wf.Step("extract_slice", {"slice": -1}),
                             wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False})])
    a = wf.run_workflow(w, _series())
    b = wf.run_workflow(wf.Workflow("8", [wf.Step("extract_slice", {"slice": 8}),
                                          wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False})]),
                        _series())
    assert a.table("integrals")[0]["integral"] == pytest.approx(b.table("integrals")[0]["integral"])


def test_fit_peaks_in_series():
    w = wf.Workflow("p", [wf.Step("fit_peaks_series", {
        "peaks": "lorentzian shift=0.4 fwhm=1", "slices": "5-8", "fit_regions": "-4 to 4"})])
    r = wf.run_workflow(w, _series())
    assert r.ok, r.error
    assert sorted({row["slice"] for row in r.table("peak_series")}) == [5, 6, 7, 8]


def test_fit_across_spectra_and_csv(tmp_path):
    w = wf.Workflow("across", [
        wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False}),
        wf.Step("fit_across", {"table": "integrals", "row": 1, "x_source": "list",
                               "x_values": "1 2 3 4 5 6 7 8", "model": "custom",
                               "equation": "a*x+b"})])
    spectra = [(f"s{i}", _one_d(a=0.5 + 0.25 * i)) for i in range(8)]
    b = wf.run_many(w, spectra)
    assert not b.errors, b.errors
    assert len(b.succeeded) == 8
    fit = b.table("across_fit")[0]
    # each step of 0.25 in height adds about 0.25 * (pi * 0.8 / 2) of the line's area inside +-3 ppm
    assert fit["a"] == pytest.approx(0.25 * np.pi * 0.8 / 2, rel=0.1)
    csv_path = tmp_path / "i.csv"
    text = b.to_csv("integrals", str(csv_path))
    assert text.splitlines()[0].startswith("spectrum,")
    assert csv_path.read_text().count("\n") == 9
    assert "across the spectra" in b.log_text().lower()


def test_one_spectrum_failing_does_not_stop_the_others():
    w = wf.Workflow("mix", [wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False})])
    b = wf.run_many(w, [("good", _one_d()), ("bad series", _series()), ("good2", _one_d())])
    assert [r.ok for r in b.results] == [True, False, True]
    assert b.failed[0].failed_step == 1
    assert "series" in b.failed[0].error.lower() or "extract" in b.failed[0].error.lower()


def test_disabled_steps_are_skipped_and_stop_is_honoured():
    w = wf.Workflow("d", [wf.Step("integrate", {"regions": "-3 to 3", "subtract_baseline": False}, enabled=False)])
    r = wf.run_workflow(w, _one_d())
    assert r.ok and not r.tables
    b = wf.run_many(wf.workflow_from_template("Line-broaden, zero-fill and fit"),
                    [("a", _one_d()), ("b", _one_d())], stop=lambda: True)
    assert b.results == []


def test_integrate_without_regions_and_empty_peaks_are_reported():
    r = wf.run_workflow(wf.Workflow("e", [wf.Step("integrate", {"regions": ""})]), _one_d())
    assert not r.ok and "region" in r.error.lower()
    r = wf.run_workflow(wf.Workflow("e", [wf.Step("fit_peaks", {"peaks": ""})]), _one_d())
    assert not r.ok and "peak" in r.error.lower()


def test_processing_without_raw_data_is_refused_clearly():
    r = wf.run_workflow(wf.Workflow("lb", [wf.Step("line_broadening", {"lb_hz": 10}),
                                           wf.Step("integrate", {"regions": "-3 to 3"})]), _one_d())
    assert not r.ok and "raw" in r.error.lower() or "disk" in r.error.lower()


def test_the_spectrum_you_pass_in_is_not_changed():
    s = _series()
    before = s.data.copy()
    wf.run_workflow(wf.Workflow("x", [wf.Step("extract_slice", {"slice": 2}),
                                      wf.Step("baseline", {"method": "linear", "regions": ""})]), s)
    assert np.array_equal(s.data, before)


# ----------------------------------- rebuilding from the raw FID (fake vendor)

@pytest.fixture
def fake_vendor(tmp_path, monkeypatch):
    folder = tmp_path / "exp" / "1"
    folder.mkdir(parents=True)
    (folder / "marker").write_text("x")
    n, sw, sfo = 4096, 4000.0, 100.0
    t = np.arange(n) / sw
    fid = np.exp(2j * np.pi * 400.0 * t - t / 0.25)
    calls = []

    def read(path, window=None, window_kwargs=None, zero_fill=None, truncate=None,
             phase0=None, phase1=None, procno=None, pseudo_2d=None, **kw):
        calls.append({"window": window, "window_kwargs": window_kwargs, "zero_fill": zero_fill,
                      "truncate": truncate, "phase0": phase0})
        f = fid.copy()
        if truncate:
            f = f[: int(truncate)]
        tt = np.arange(len(f)) / sw
        lb = (window_kwargs or {}).get("lb", 0.0) if window == "exponential" else 0.0
        f = f * np.exp(-np.pi * lb * tt)
        spec = np.fft.fftshift(np.fft.fft(f, int(zero_fill) if zero_fill else len(f)))
        hz = np.fft.fftshift(np.fft.fftfreq(len(spec), 1 / sw))
        meta = NMRMetadata(vendor="wftest", nucleus="1H", sfo1=sfo, source_path=str(path),
                           raw={"fid_raw": True})
        return NMRSpectrum(data=spec.real, data_imag=spec.imag, metadata=meta,
                           axes=[NMRAxis(kind="frequency", ppm=hz / sfo, hz=hz)])

    monkeypatch.setitem(io_base._REGISTRY, "wftest",
                        io_base.VendorReader(name="wftest", detect=lambda p: False, read=read, peek=None))
    spectrum = read(str(folder))
    return spectrum, calls


def test_line_broadening_and_zero_fill_rebuild_from_the_fid(fake_vendor):
    spectrum, calls = fake_vendor
    fit = {"peaks": "lorentzian shift=4 fwhm=1", "fit_regions": "2 to 6", "positive_only": True}
    plain = wf.run_workflow(wf.Workflow("a", [wf.Step("fit_peaks", fit)]), spectrum)
    broad = wf.run_workflow(wf.Workflow("b", [
        wf.Step("line_broadening", {"lb_hz": 20.0}), wf.Step("zero_fill", {"points": 16384}),
        wf.Step("fit_peaks", fit)]), spectrum)
    assert plain.ok and broad.ok, (plain.error, broad.error)
    assert calls[-1]["window"] == "exponential" and calls[-1]["window_kwargs"] == {"lb": 20.0}
    assert calls[-1]["zero_fill"] == 16384
    widening = broad.table("peaks")[0]["fwhm"] - plain.table("peaks")[0]["fwhm"]
    assert widening == pytest.approx(20.0 / 100.0, abs=0.04)    # 20 Hz at 100 MHz = 0.2 ppm
    assert len(broad.spectrum.data) == 16384


def test_state_a_rebuild_would_lose_is_refused(fake_vendor):
    spectrum, _ = fake_vendor
    spectrum.metadata.raw["phase0_f1"] = 12.0
    r = wf.run_workflow(wf.Workflow("a", [wf.Step("line_broadening", {"lb_hz": 5})]), spectrum)
    assert not r.ok and "indirect-dimension phase" in r.error.lower()


# ------------------------------------------------- parity with the GUI mapping

def test_recipe_translation_matches_the_gui():
    pytest.importorskip("PySide6")
    from opennmr.gui.main_window import MainWindow
    assert dict(wf._RECIPE_TO_READER) == {k: v for k, v in MainWindow._SAVED_TO_READER_KEYS.items()
                                          if k in wf._RECIPE_TO_READER}
    recipes = [
        {}, {"live_window": "exponential", "live_lb": 12.0, "live_zero_fill": 32768},
        {"live_window": "gaussian", "live_lb": -5.0, "live_gb": 0.3, "phase0": 10.0, "phase1": -3.0},
        {"live_window": "qsine", "live_ssb": 2.0, "live_truncate": 1000},
        {"live_window": "none"}, {"live_window": "hann"},
    ]
    for recipe in recipes:
        assert wf.recipe_to_read_kwargs(recipe) == MainWindow._saved_processing_read_kwargs(recipe), recipe


# ------------------------------------------------------------------ the GUI

@pytest.fixture
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_step_dialog_builds_a_form_for_every_step_and_returns_it(qapp):
    from opennmr.gui.workflow_panel import StepDialog
    dlg = StepDialog()
    groups = [dlg.group_list.item(i).text() for i in range(dlg.group_list.count())]
    assert "Processing" in groups and "Single spectrum analysis" in groups
    for key, st in wf.STEP_TYPES.items():
        dlg._build_form(key)
        assert set(dlg._getters) == {p.name for p in st.params}
        dlg._accept()
        assert dlg.step.kind == key
        assert set(dlg.step.params) == {p.name for p in st.params}


def test_step_dialog_edits_an_existing_step(qapp):
    from opennmr.gui.workflow_panel import StepDialog
    step = wf.Step("line_broadening", {"lb_hz": 12.5})
    dlg = StepDialog(step=step)
    assert dlg._kind == "line_broadening"
    dlg.widgets["lb_hz"].setValue(30.0)
    dlg._accept()
    assert dlg.step.params["lb_hz"] == 30.0


def test_workflow_panel_edits_saves_runs_and_shows_results(qapp, library):
    from opennmr.gui.workflow_panel import WorkflowPanel
    spectra = {"a": _one_d(1.0), "b": _one_d(2.0)}
    added = []
    panel = WorkflowPanel(
        open_items=lambda: [(k, k.upper()) for k in spectra],
        selected_keys=lambda: ["b"],
        get_spectrum=lambda k: (spectra[k], None),
        add_result=lambda spec, label, desc: added.append(label) or 0)
    panel.workflow = wf.Workflow("My flow", [wf.Step("integrate", {"regions": "-3 to 3",
                                                                    "subtract_baseline": False})])
    panel._fill_table(0)
    assert panel.table.rowCount() == 1
    # remove, then put a step back by duplicating
    panel.table.selectRow(0)
    panel.duplicate_selected()
    assert panel.table.rowCount() == 2
    panel.table.selectRow(1)
    panel.remove_selected()
    assert panel.table.rowCount() == 1
    panel.table.item(0, 0).setCheckState(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.CheckState.Unchecked)
    assert not panel.workflow.steps[0].enabled
    panel.table.item(0, 0).setCheckState(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.CheckState.Checked)
    panel.save_current()
    assert "My flow" in wf.list_workflows()
    panel.new_workflow()
    assert panel.table.rowCount() == 0
    panel.saved_combo.setCurrentIndex(panel.saved_combo.findText("My flow"))
    panel.load_chosen()
    assert panel.table.rowCount() == 1
    panel.check_selected()
    assert panel.targets() == ["b"]
    panel._check_all(True)
    panel.run()
    assert panel.batch is not None and len(panel.batch.succeeded) == 2
    assert panel.result_table.rowCount() == 2
    assert "Integrate" in panel.log_view.toPlainText()
    assert not panel.add_spectra_button.isVisible()


# ------------------------------------------- fixes from the first real use (2026-12-21)

def test_k_shorthand_in_whole_number_settings():
    assert wf.expand_k("2k") == 2048 and wf.expand_k("16K") == 16384 and wf.expand_k("3k") == 4096
    assert wf.expand_k("2.5k") == 2048 and wf.expand_k("abc") is None and wf.expand_k("0k") is None
    step = wf.Step("zero_fill", {"points": "16k"})
    assert step.params["points"] == 16384
    w = wf.Workflow("k")
    w.add_step("truncate", points="8k")
    assert w.steps[0].params["points"] == 8192
    w.edit_step(0, points="4096")
    assert w.steps[0].params["points"] == 4096


def test_k_shorthand_matches_the_process_tab():
    pytest.importorskip("PySide6")
    from opennmr.gui.widgets.typed_spinbox import expand_k
    for text in ("1k", "2k", "3k", "5k", "8K", "16k", "2.5k", "0.5k", "100k", "x", "k", "0k", "12"):
        assert wf.expand_k(text) == expand_k(text), text


def test_a_zeroed_recorded_phase_is_reproduced_not_refused(tmp_path, monkeypatch):
    """A processed Bruker spectrum whose recorded phase the user zeroed (Process > Phase > Zero
    Phase 0/1) must still be re-processable: the workflow applies that phase itself."""
    from opennmr.io import bruker as io_bruker
    folder = tmp_path / "exp" / "1"
    folder.mkdir(parents=True)
    n, sw, sfo = 4096, 4000.0, 100.0
    t = np.arange(n) / sw
    fid = np.exp(2j * np.pi * 400.0 * t - t / 0.25)
    plain = np.fft.fftshift(np.fft.fft(fid))
    hz = np.fft.fftshift(np.fft.fftfreq(n, 1 / sw))

    def read(path, zero_fill=None, procno=None, pseudo_2d=None, **kw):
        # the reader applies the file's own PHC0/PHC1 (40 / 10 degrees), as the real one does
        spec = io_bruker.apply_recorded_phase(plain.copy(), 40.0, 10.0)
        meta = NMRMetadata(vendor="bruker", nucleus="1H", sfo1=sfo, source_path=str(path), procno=1,
                           raw={"fid_raw": True, "recorded_phase0": 40.0, "recorded_phase1": 10.0})
        return NMRSpectrum(data=spec.real, data_imag=spec.imag, metadata=meta,
                           axes=[NMRAxis(kind="frequency", ppm=hz / sfo, hz=hz)])

    monkeypatch.setitem(io_base._REGISTRY, "bruker",
                        io_base.VendorReader(name="bruker", detect=lambda p: False, read=read, peek=None))
    spectrum = read(str(folder))
    spectrum.metadata.raw.update({"recorded_phase0": 0.0, "recorded_phase1": 0.0,
                                  "recorded_phase_user_set": True})
    w = wf.Workflow("lb", [wf.Step("zero_fill", {"points": 4096})])
    r = wf.run_workflow(w, spectrum)
    assert r.ok, r.error
    assert np.allclose(r.spectrum.data, plain.real, atol=1e-6)         # no recorded phase left
    assert np.allclose(r.spectrum.data_imag, plain.imag, atol=1e-6)
    assert r.spectrum.metadata.raw["recorded_phase0"] == 0.0
    # and a user who did not touch it keeps the file's own phase
    spectrum.metadata.raw.update({"recorded_phase0": 40.0, "recorded_phase1": 10.0})
    spectrum.metadata.raw.pop("recorded_phase_user_set")
    r = wf.run_workflow(w, spectrum)
    assert r.ok and not np.allclose(r.spectrum.data, plain.real, atol=1e-3)


def test_drift_correction_is_carried_into_the_rebuild(fake_vendor):
    spectrum, calls = fake_vendor
    spectrum.metadata.raw["drift_correction"] = {"start_hz": -50.0, "end_hz": 50.0}
    assert "drift_correction" in wf.base_recipe(spectrum)
    r = wf.run_workflow(wf.Workflow("a", [wf.Step("line_broadening", {"lb_hz": 5})]), spectrum)
    assert r.ok, r.error


def test_custom_workflows_sit_in_apply_not_compare(qapp):
    pytest.importorskip("PySide6")
    from opennmr.gui.main_window import MainWindow
    from opennmr.gui.widgets.collapsible_section import CollapsibleSection
    window = MainWindow()
    try:
        titles = {}
        for i in range(window.side_tabs.count()):
            page = window.side_tabs.widget(i)
            titles[window.side_tabs.tabText(i)] = [s.title() for s in page.findChildren(CollapsibleSection)]
        assert "Custom Workflows" in titles["Apply"]
        assert "Custom Workflows" not in titles["Compare"]
    finally:
        window.close()


def test_whole_number_boxes_in_the_step_dialog_take_k(qapp):
    from opennmr.gui.workflow_panel import StepDialog
    dlg = StepDialog(step=wf.Step("zero_fill", {"points": 8192}))
    spin = dlg.widgets["points"]
    spin.lineEdit().setText("16k")
    assert dlg._getters["points"]() == 16384
    dlg._accept()
    assert dlg.step.params["points"] == 16384


def test_processed_spectra_are_added_to_open_experiments(qapp, library):
    from opennmr.gui.workflow_panel import WorkflowPanel
    spectra = {"a": _series(), "b": _series()}
    added = []
    panel = WorkflowPanel(
        open_items=lambda: [(k, k.upper()) for k in spectra], selected_keys=lambda: [],
        get_spectrum=lambda k: (spectra[k], None),
        add_result=lambda spec, label, desc: added.append((spec, label, desc)) or 0)
    panel._check_all(True)
    # analysis only: nothing to add
    panel.workflow = wf.Workflow("Fit", [wf.Step("integrate_series", {"regions": "-3 to 3"})])
    panel.run()
    assert added == [] and not panel.batch.results[0].processed
    # a slice changes the spectrum: each experiment gives one
    panel.workflow = wf.Workflow("Slice 3", [wf.Step("extract_slice", {"slice": 3}),
                                             wf.Step("integrate", {"regions": "-3 to 3"})])
    panel.run()
    assert [a[1] for a in added] == ["A (Slice 3)", "B (Slice 3)"]
    assert all(a[0].ndim == 1 for a in added) and "Slice 3" in added[0][2]
    # and the box turns it off
    added.clear()
    panel.add_processed_check.setChecked(False)
    panel.run()
    assert added == []


# ---------------------------------------- Autophase and Align echo (2026-12-21)

N_FID, SW, SFO = 4096, 4000.0, 100.0


def _phased_reader(monkeypatch, row_phases, name="bruker"):
    """A fake reader: a decaying line at 400 Hz whose FID carries ``row_phases`` (degrees; one
    row each, or a single 1D if there is one number). It honours phase0/phase1 (the user's phase,
    pivot at the centre), align_echo and window kwargs, like the real reader's keywords."""
    from opennmr.processing import ft
    calls = []
    hz = np.fft.fftshift(np.fft.fftfreq(N_FID, 1 / SW))
    t = np.arange(N_FID) / SW
    ppm = hz / SFO
    pseudo = len(row_phases) > 1

    def read(path, phase0=None, phase1=None, align_echo=False, echo_offset=0.0, window=None,
             window_kwargs=None, zero_fill=None, procno=None, pseudo_2d=None, autophase=True, **kw):
        calls.append({"phase0": phase0, "phase1": phase1, "align_echo": align_echo,
                      "echo_offset": echo_offset, "autophase": autophase})
        rows = []
        for k, ph in enumerate(row_phases):
            fid = np.exp(2j * np.pi * 400.0 * t - t / 0.25) * np.exp(1j * np.deg2rad(ph)) * (1 + 0.3 * k)
            row = np.fft.fftshift(np.fft.fft(fid))
            if phase0 or phase1:
                row = ft.apply_phase(row, ppm, phase0 or 0.0, phase1 or 0.0, pivot_frac=0.5)
            rows.append(row)
        data = np.array(rows) if pseudo else rows[0]
        meta = NMRMetadata(vendor="bruker", nucleus="1H", sfo1=SFO, source_path=str(path), procno=1,
                           pseudo_2d=pseudo, raw={"fid_raw": True})
        f2 = NMRAxis(kind="frequency", ppm=ppm, hz=hz)
        axes = [NMRAxis(kind="index", index=np.arange(1, len(rows) + 1)), f2] if pseudo else [f2]
        return NMRSpectrum(data=data.real, data_imag=data.imag, metadata=meta, axes=axes)

    monkeypatch.setitem(io_base._REGISTRY, name,
                        io_base.VendorReader(name=name, detect=lambda p: False, read=read, peek=None))
    return read, calls


def _absorptive(real, imag):
    """1 for a perfectly absorptive line, less as it mixes with dispersion (phase independent of scale)."""
    return float(np.sum(real) / np.sum(np.hypot(real, imag)))


def _dir(tmp_path):
    folder = tmp_path / "exp" / "1"
    folder.mkdir(parents=True)
    return str(folder)


def _phased_reference(monkeypatch, tmp_path):
    """The same line with no phase error, for comparison."""
    read, _ = _phased_reader(monkeypatch, [0.0])
    ref = read(str(tmp_path))
    return ref.data, ref.data_imag


def test_autophase_finds_the_phase_error_of_a_1d_spectrum(tmp_path, monkeypatch):
    best = _absorptive(*_phased_reference(monkeypatch, tmp_path))      # before the reader under test
    read, _ = _phased_reader(monkeypatch, [37.0])
    spectrum = read(_dir(tmp_path))
    assert _absorptive(spectrum.data, spectrum.data_imag) < 0.9 * best               # not absorptive
    w = wf.Workflow("ap", [wf.Step("autophase", {"mode": "zero"})])
    r = wf.run_workflow(w, spectrum)
    assert r.ok, r.error
    assert _absorptive(r.spectrum.data, r.spectrum.data_imag) == pytest.approx(best, rel=0.02)
    assert r.recipe["phase0"] == pytest.approx(37.0, abs=4.0)      # the FFT of a causal FID adds ~1 degree
    assert "Autophase" in r.log_text() and "phase 0" in r.log_text()
    # joint zero- and first-order runs too, and keeps phase 1 at ~0 for a pure zero-order error
    r = wf.run_workflow(wf.Workflow("ap", [wf.Step("autophase", {"mode": "joint"})]), spectrum)
    assert r.ok, r.error
    assert abs(r.recipe["phase1"]) < 5.0


def test_autophase_on_a_region_and_after_line_broadening(tmp_path, monkeypatch):
    read, _ = _phased_reader(monkeypatch, [-60.0])
    spectrum = read(_dir(tmp_path))
    w = wf.Workflow("ap", [wf.Step("line_broadening", {"lb_hz": 5.0}),
                           wf.Step("autophase", {"region": "2 to 6", "score": "negarea"})])
    r = wf.run_workflow(w, spectrum)
    assert r.ok, r.error
    assert r.recipe["phase0"] == pytest.approx(-60.0, abs=3.0)
    assert not w.problems()
    # the wrong order is pointed out
    wrong = wf.Workflow("bad", [wf.Step("autophase"), wf.Step("line_broadening", {"lb_hz": 5.0})])
    assert any("Autophase" in text for text in wrong.problems())


def test_autophase_each_slice_phases_every_row_and_survives_a_second_run(tmp_path, monkeypatch):
    best = _absorptive(*_phased_reference(monkeypatch, tmp_path))      # before the reader under test
    read, _ = _phased_reader(monkeypatch, [20.0, -50.0, 80.0, 140.0])
    spectrum = read(_dir(tmp_path))
    w = wf.Workflow("each", [wf.Step("autophase", {"series": "each"})])
    r = wf.run_workflow(w, spectrum)
    assert r.ok, r.error
    for row_re, row_im in zip(r.spectrum.data, r.spectrum.data_imag):
        assert _absorptive(row_re, row_im) == pytest.approx(best, rel=0.03)
    assert len(r.spectrum.metadata.raw["slice_phase0"]) == 4
    # a spectrum that already carries per-slice phases is re-created, not refused
    spectrum.metadata.raw["slice_phase0"] = [20.0, -50.0, 80.0, 140.0]
    again = wf.run_workflow(wf.Workflow("lb", [wf.Step("line_broadening", {"lb_hz": 3.0})]), spectrum)
    assert again.ok, again.error
    for row_re, row_im in zip(again.spectrum.data, again.spectrum.data_imag):
        assert _absorptive(row_re, row_im) == pytest.approx(best, rel=0.05)


def test_autophase_one_phase_for_a_series_uses_the_strongest_slice(tmp_path, monkeypatch):
    read, _ = _phased_reader(monkeypatch, [45.0, 45.0, 45.0])
    spectrum = read(_dir(tmp_path))
    r = wf.run_workflow(wf.Workflow("shared", [wf.Step("autophase", {"series": "shared"})]), spectrum)
    assert r.ok, r.error
    assert r.recipe["phase0"] == pytest.approx(45.0, abs=2.0)
    assert "slice 3" in r.log_text()
    # on one extracted slice it is the 1D case
    r = wf.run_workflow(wf.Workflow("sl", [wf.Step("extract_slice", {"slice": 2}),
                                           wf.Step("autophase")]), spectrum)
    assert r.ok, r.error
    assert r.spectrum.ndim == 1


def test_align_echo_is_passed_to_the_reader_like_the_process_tab(tmp_path, monkeypatch):
    read, calls = _phased_reader(monkeypatch, [0.0])
    spectrum = read(_dir(tmp_path))
    w = wf.Workflow("echo", [wf.Step("align_echo", {"enabled": True, "offset": 1.5})])
    r = wf.run_workflow(w, spectrum)
    assert r.ok, r.error
    assert calls[-1]["align_echo"] is True and calls[-1]["echo_offset"] == 1.5
    assert "Echo aligned" in r.log_text()
    off = wf.run_workflow(wf.Workflow("o", [wf.Step("align_echo", {"enabled": False})]), spectrum)
    assert calls[-1]["align_echo"] is False and "off" in off.log_text()
    # the recipe -> reader translation is the GUI's
    assert wf.recipe_to_read_kwargs({"live_align_echo": True, "live_echo_offset": 2.0, "phase0": 5.0}) == {
        "align_echo": True, "echo_offset": 2.0, "phase0": 5.0, "autophase": False}


def test_new_processing_steps_appear_in_the_step_dialog(qapp):
    from opennmr.gui.workflow_panel import StepDialog
    dlg = StepDialog()
    dlg._fill_steps("Processing")
    labels = [dlg.step_list.item(i).text() for i in range(dlg.step_list.count())]
    assert "Autophase" in labels and "Align echo" in labels
    for kind in ("autophase", "align_echo"):
        dlg._build_form(kind)
        dlg._accept()
        assert dlg.step.kind == kind
