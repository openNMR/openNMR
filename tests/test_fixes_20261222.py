"""Four fixes of 2026-12-22 (and one found on the way):

1. the frequency axis is spaced SW/SI;
2. reduced chi^2 is weighted by the noise measured from the data;
3. the baseline is fitted with the peaks and enters their uncertainties;
4. a Solid-state NMR fit left above the noise retries and warns;
5. notebook peak fits: amplitude and integral errors are in raw units.
"""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from opennmr.io.bruker import _ppm_hz_axis
from opennmr.io.history import KEY_INFO, format_value
from opennmr.notebook import combined_fitting as CF
from opennmr.notebook import fitting as NF
from opennmr.notebook.combined_hamiltonian import Site, simulate_combined
from opennmr.processing import fitting as PF


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


# ---- 1. axis ------------------------------------------------------------------------------

def test_axis_step_is_sw_over_si():
    ppm, hz = _ppm_hz_axis(o1=1000.0, sf=400.0, obs=400.0, sw=8000.0, si=16)
    assert np.allclose(np.diff(hz), -500.0)
    assert hz[0] == pytest.approx(5000.0)        # O1 + SW/2
    assert hz[8] == pytest.approx(1000.0)        # O1 sits on point SI/2
    assert hz[-1] == pytest.approx(-2500.0)      # one step short of O1 - SW/2
    assert np.allclose(ppm, hz / 400.0)


def test_resizing_an_axis_keeps_the_spectral_width():
    from opennmr.core.spectrum import resized_ppm_axis
    _ppm, hz8 = _ppm_hz_axis(o1=1000.0, sf=400.0, obs=400.0, sw=8000.0, si=8)
    _ppm, hz32 = _ppm_hz_axis(o1=1000.0, sf=400.0, obs=400.0, sw=8000.0, si=32)
    assert np.allclose(resized_ppm_axis(hz8, 32), hz32)
    assert np.allclose(resized_ppm_axis(hz32, 8), hz8)


# ---- 2. noise and reduced chi^2 -----------------------------------------------------------

def _lorentzian(x, x0, w, h):
    return h / (1 + ((x - x0) / (w / 2)) ** 2)


def test_noise_is_measured_from_data_with_peaks_and_reduced_chi2_is_about_one():
    rng = np.random.default_rng(1)
    x = np.linspace(-10, 10, 8192)
    clean = _lorentzian(x, -3, 0.3, 1.0) + _lorentzian(x, 4, 0.5, 0.5)
    y = clean + rng.normal(0, 0.01, x.size)
    assert PF.estimate_fit_noise(y) == pytest.approx(0.01, rel=0.1)
    q = PF.fit_quality(y, clean, 6)
    assert q["reduced_chi2"] == pytest.approx(1.0, abs=0.2)
    assert q["chi2"] == pytest.approx(np.sum((y - clean) ** 2))
    assert q["residual_variance"] == pytest.approx(q["chi2"] / (x.size - 6))
    # a model missing a line is many times the noise
    assert PF.fit_quality(y, _lorentzian(x, -3, 0.3, 1.0), 3)["reduced_chi2"] > 5
    # scale does not matter, and a given sigma is used as is
    assert PF.fit_quality(1e6 * y, 1e6 * clean, 6)["reduced_chi2"] == pytest.approx(q["reduced_chi2"])
    assert PF.fit_quality(y, clean, 6, noise_sigma=0.02)["reduced_chi2"] == pytest.approx(
        q["residual_variance"] / 0.02 ** 2)


def test_noise_is_nan_when_it_cannot_be_measured():
    assert np.isnan(PF.estimate_fit_noise(np.random.default_rng(0).standard_normal(20)))
    assert np.isnan(PF.estimate_fit_noise(np.zeros(1024)))
    assert np.isnan(PF.fit_quality(np.ones(1024), np.ones(1024), 1)["reduced_chi2"])
    assert NF.fit_quality is PF.fit_quality


# ---- 3 and 5. baseline, amplitude errors --------------------------------------------------

def _results(y, x):
    return {"x_ppm": x, "x_Hz": x * 400.0, "real_spectrum": y, "SFO1": 400.0}


def _peaks():
    return [{"type": "lorentzian", "shift": 0.05, "fwhm": 0.8}]


def _window():
    x = np.linspace(-3.0, 3.0, 601)          # narrow: the tails reach the edges
    return x, _lorentzian(x, 0.0, 1.0, 1.0)


def test_fitted_baseline_removes_the_bias_of_a_fixed_one():
    x, y = _window()
    fwhm = {}
    for mode in PF.BASELINE_MODES:
        popt, _cov, is_free, _s, _x = NF.fit_spectrum(_results(y, x), _peaks(), baseline=mode)
        fwhm[mode] = popt[1]
        assert list(is_free[-2:]) == [mode == "fit"] * 2
        if mode == "none":
            assert list(popt[-2:]) == [0.0, 0.0]
    assert fwhm["fit"] == pytest.approx(1.0, abs=1e-3)
    assert fwhm["none"] == pytest.approx(1.0, abs=1e-3)
    assert abs(fwhm["fixed"] - 1.0) > 10 * abs(fwhm["fit"] - 1.0)
    with pytest.raises(ValueError, match="baseline must be"):
        NF.fit_spectrum(_results(y, x), _peaks(), baseline="free")


def test_the_processing_fit_takes_the_same_baseline_choice():
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    x, y = _window()
    spectrum = NMRSpectrum(data=y, axes=[NMRAxis(kind="frequency", ppm=x, hz=x * 400.0)],
                           metadata=NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0))
    for mode in PF.BASELINE_MODES:
        popt, _cov, is_free, _s, _x = PF.fit_spectrum(spectrum, _peaks(), baseline=mode)
        assert list(is_free[-2:]) == [mode == "fit"] * 2
    popt = PF.fit_spectrum(spectrum, _peaks())[0]       # the default is "fit"
    assert popt[1] == pytest.approx(1.0, abs=1e-3)


def test_amplitude_and_baseline_errors_scale_with_the_data():
    x, y = _window()
    y = y + np.random.default_rng(2).normal(0, 0.01, x.size)
    out = {}
    for factor in (1.0, 1e6):
        popt, cov, is_free, _s, _x = NF.fit_spectrum(_results(factor * y, x), _peaks())
        out[factor] = popt, np.sqrt(np.diag(PF.expand_pcov(cov, is_free, len(popt))))
    ratio = out[1e6][1] / out[1.0][1]
    # shift, fwhm (unchanged), amplitude, b0, b1 (scaled with the data)
    assert ratio == pytest.approx([1, 1, 1e6, 1e6, 1e6], rel=0.02)
    assert out[1e6][0][2] / out[1.0][0][2] == pytest.approx(1e6, rel=1e-3)


# ---- 4. local minima ----------------------------------------------------------------------

NU0 = 125.75e6


def _site(label, delta_iso, fwhm_Hz, aniso, asym, amount=1.0):
    return Site("13C", delta_iso, label=label, amount=amount, fwhm=fwhm_Hz / NU0 * 1e6,
                lineshape="lorentzian").add_csa(aniso, asym)


def _csa_data():
    truth = [_site("a", 130, 250, 80, 0.25, amount=0.65), _site("b", 70, 250, -35, 0.7, amount=0.35)]
    x = np.linspace(300.0, -100.0, 4096)
    y = simulate_combined(truth, x[::-1], NU0, mas_Hz=0, n_zcw=17711)["real_spec"][::-1]
    y = y / y.max() + np.random.default_rng(3).normal(0, 0.02, x.size)
    return {"x_ppm": x, "real_spectrum": y, "SFO1": NU0 / 1e6, "nuclide": "13C"}


def _start(sign_a=1, sign_b=1):
    return [_site("a", 126, 200, sign_a * 65, 0.4), _site("b", 75, 200, sign_b * -45, 0.5)]


def _values(fit):
    return {f"{p['label']}.{p['name']}": p["value"] for p in fit["parameters"]}


def test_a_model_missing_a_site_is_flagged():
    res = _csa_data()
    fit = CF.fit_combined(res, _start()[:1], n_zcw=2584, restarts=0)
    assert fit["quality"]["reduced_chi2"] > 1.3
    assert any("local minimum" in w for w in fit["warnings"])
    assert "Misfit check: No restarts were tried" in fit["log"]


def test_restarts_recover_from_wrong_signs_of_the_anisotropy():
    res = _csa_data()
    fit = CF.fit_combined(res, _start(sign_a=-1, sign_b=-1), n_zcw=2584)
    v = _values(fit)
    assert v["a.aniso"] == pytest.approx(80, abs=2)
    assert v["b.aniso"] == pytest.approx(-35, abs=2)
    assert v["a.delta_iso"] == pytest.approx(130, abs=1)
    assert v["b.delta_iso"] == pytest.approx(70, abs=1)
    assert fit["quality"]["reduced_chi2"] < 1.3
    assert not any("local minimum" in w for w in fit["warnings"])


def test_a_restart_is_kept_only_when_it_is_clearly_better(monkeypatch):
    res = _csa_data()
    real = CF._fit_combined_once
    first = real(res, _start(), n_zcw=2584)
    bad = dict(first, quality=dict(first["quality"], chi2=10 * first["quality"]["chi2"],
                                   reduced_chi2=17.0, rmse=0.2), warnings=[], log="")
    calls = []

    def fake(results, sites, **kwargs):
        calls.append(kwargs["n_zcw"])
        return bad if len(calls) == 1 else dict(first, warnings=[], log="")

    monkeypatch.setattr(CF, "_fit_combined_once", fake)
    fit = CF.fit_combined(res, _start(), n_zcw=28657)
    assert calls == [28657] + [2584] * 8 + [28657]    # first, coarse screen, full refit
    assert fit["quality"]["chi2"] == first["quality"]["chi2"]
    assert "a restart is reported" in fit["log"]


# ---- GUI and workflow expose the baseline choice -------------------------------------------

def test_gui_offers_the_baseline_choice_and_passes_it_to_the_fit(qapp, monkeypatch):
    from opennmr.gui.main_window import MainWindow
    window = MainWindow()
    combo = window.peak_baseline_combo
    assert [combo.itemData(i) for i in range(combo.count())] == list(PF.BASELINE_MODES)
    assert combo.currentData() == "fit"
    monkeypatch.setattr(window, "_read_peak_defs", _peaks)
    combo.setCurrentIndex(combo.findData("none"))
    assert window._spectral_fit_plan([])["kwargs"]["baseline"] == "none"


def test_workflow_step_and_history_know_the_baseline_choice():
    from opennmr.notebook.workflows import _PEAK_PARAMS
    param = next(p for p in _PEAK_PARAMS if p.name == "baseline")
    assert param.default == "fit"
    assert "analysis_state.peak_baseline" in KEY_INFO
    assert format_value("analysis_state.peak_baseline", "fixed") == "fixed at the estimate"


def test_an_inverted_peak_does_not_get_a_false_peak_from_the_free_baseline():
    """Positive-only amplitudes cannot describe a negative peak: the height
    stays zero and the baseline is not freed to make room for a false one."""
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    from opennmr.processing import fitting

    ppm = np.linspace(3.0, 7.0, 1000)
    data = 0.005 - 0.8 * np.exp(-4 * np.log(2) * ((ppm - 5.0) / 0.05) ** 2)
    spectrum = NMRSpectrum(data=data, axes=[NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)],
                           metadata=NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0))

    popt = fitting.fit_spectrum(spectrum, [{"type": "gaussian", "shift": 5.0, "fwhm": 0.05}],
                                use_normalised=False)[0]

    assert popt[2] == pytest.approx(0.0, abs=1e-6)
    assert popt[0] == pytest.approx(5.0, abs=0.05)


def _two_peak_spectrum(second):
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum

    ppm = np.linspace(3.0, 7.0, 1000)
    line = lambda x0: np.exp(-4 * np.log(2) * ((ppm - x0) / 0.05) ** 2)
    return NMRSpectrum(data=line(4.0) + second * line(6.0),
                       axes=[NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)],
                       metadata=NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0))


_TWO_PEAKS = [{"type": "gaussian", "shift": 4.0, "fwhm": 0.05},
              {"type": "gaussian", "shift": 6.0, "fwhm": 0.05}]


def _fit_two(second, **kwargs):
    from opennmr.processing import fitting

    spectrum = _two_peak_spectrum(second)
    spectrum.metadata.raw = {"slice": {"index": 1, "shift": None}}
    return fitting.NMR2D_fit_slices({"rows": [spectrum]}, _TWO_PEAKS, mode="rows",
                                    show_report=False, show_warnings=False, **kwargs)["rows"][0]


def test_an_absent_peak_in_a_multi_peak_fit_is_reported():
    result = _fit_two(0.0)
    assert result["zero_height_peaks"] == [1]
    assert any("Peak 2 fitted no higher than the noise" in w for w in result["warnings"])


def test_allowing_negative_intensity_warns_and_fits_an_inverted_peak():
    with pytest.warns(UserWarning, match="Negative peak intensities"):
        result = _fit_two(-0.5, positive_intensity=False)
    assert result["negative_allowed"]
    assert result["zero_height_peaks"] == []
    assert result["popt"][5] == pytest.approx(-0.5, rel=0.02)


def test_gui_negative_intensity_is_off_by_default_and_warns_when_ticked(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from opennmr.gui.main_window import MainWindow

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    window = MainWindow()
    assert not window.allow_negative_checkbox.isChecked()
    window.allow_negative_checkbox.click()
    assert window.allow_negative_checkbox.isChecked()
    assert len(shown) == 1 and "Negative peak intensities" in shown[0]


def test_gui_region_limits_above_100_can_keep_more_figures(qapp):
    from opennmr.gui.main_window import MainWindow

    window = MainWindow()
    window._add_region_row(12.34567, 123.456)
    window.region_digits_spin.setValue(6)
    window._add_region_row(12.34567, 123.456)
    cell = lambda r, c: window.region_table.item(r, c).text()
    assert (cell(0, 0), cell(0, 1)) == ("12.35", "123.5")
    assert (cell(1, 0), cell(1, 1)) == ("12.35", "123.456")


def test_noisy_inversion_recovery_holds_the_baseline_and_fits_t1_with_negative_peaks():
    """True T1 = 0.8 s at SNR 100. With positive-only peaks the inverted slices
    come out at zero, flagged, with the baseline held (no broad false peak).
    The T1 check is on the fit with negative peaks allowed."""
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    from opennmr.processing import fitting, relaxation, slicing

    delays = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0])
    ppm = np.linspace(3.0, 7.0, 1000)
    line = np.exp(-4 * np.log(2) * ((ppm - 5.0) / 0.05) ** 2)
    rng = np.random.default_rng(0)
    data = np.array([(1 - 2 * np.exp(-d / 0.8)) * line + 0.005 + rng.normal(0, 0.01, ppm.size)
                     for d in delays])
    spectrum = NMRSpectrum(
        data=data,
        axes=[NMRAxis(kind="index", index=np.arange(1, len(delays) + 1)),
              NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)],
        metadata=NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0, pseudo_2d=True))
    slices = slicing.get_slices(spectrum, rows=list(range(1, len(delays) + 1)))
    peaks = [{"type": "gaussian", "shift": 5.0, "fwhm": 0.05}]
    options = dict(mode="rows", show_report=False, show_warnings=False)

    positive = fitting.NMR2D_fit_slices(slices, peaks, **options)["rows"]
    for row in positive[:6]:          # delays before the null at 0.55 s
        assert row["zero_height_peaks"] == [0]
        assert not row["is_free"][-2:].any()
        assert row["popt"][3] == pytest.approx(0.005, abs=0.01)
    assert all(row["zero_height_peaks"] == [] for row in positive[7:])

    with pytest.warns(UserWarning, match="Negative peak intensities"):
        negative = fitting.NMR2D_fit_slices(slices, peaks, positive_intensity=False,
                                            **options)["rows"]
    vdlist = {"name": "vdlist", "raw": [str(d) for d in delays], "seconds": delays}
    result = relaxation.NMR2D_fit_relaxation(
        negative, model="inversion_recovery", vdlist=vdlist, value_source="amplitude",
        show_report=False)
    assert result[0]["params"]["T1"] == pytest.approx(0.8, rel=0.03)


def test_shear_round_trip_on_axes_that_step_sw_over_n():
    """openNMR's axes start at carrier + SW/2 and step SW/n. F1 comes out
    reversed here, so the second shear must use the recorded width and carrier."""
    from test_shearing import _rel_err, make_2d, sh, two_site_mqmas
    from opennmr.core.spectrum import NMRAxis

    crystallites, _ = two_site_mqmas()
    source = make_2d(crystallites)
    sf, carrier = 104.2, 800.0
    axes = []
    for n, sw in zip(source.data.shape, (20000.0, 50000.0)):
        hz = carrier + sw / 2 - np.arange(n) * sw / n
        assert sh._carrier(hz, sw) == pytest.approx(carrier)
        axes.append(NMRAxis(kind="frequency", ppm=hz / sf, hz=hz))
    source.axes = axes

    k = -19 / 12
    first = sh.shear_2d(source, sh.make_shear_plan("custom_kappa", kappa_t2=k, cs=(-3.0, 1.0),
                                                   convention="none"))
    back = sh.shear_2d(first, sh.make_shear_plan("custom_kappa", kappa_t2=k, convention="none"))

    assert "the previous shear" in back.metadata.raw["shear"]["log"]
    expected = np.conj((source.data + 1j * source.data_imag)[::-1])
    assert _rel_err(back.data + 1j * back.data_imag, expected) < 1e-9


# ---- inversion recovery: inverted slices are not zeros --------------------------------------

def _inversion_rows(noise=0.01, **kwargs):
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    from opennmr.processing import fitting, slicing

    delays = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0])
    ppm = np.linspace(3.0, 7.0, 1000)
    line = np.exp(-4 * np.log(2) * ((ppm - 5.0) / 0.05) ** 2)
    rng = np.random.default_rng(0)
    data = np.array([(1 - 2 * np.exp(-d / 0.8)) * line + 0.005 + rng.normal(0, noise, ppm.size)
                     for d in delays])
    spectrum = NMRSpectrum(
        data=data,
        axes=[NMRAxis(kind="index", index=np.arange(1, len(delays) + 1)),
              NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)],
        metadata=NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0, pseudo_2d=True))
    slices = slicing.get_slices(spectrum, rows=list(range(1, len(delays) + 1)))
    rows = fitting.NMR2D_fit_slices(
        slices, [{"type": "gaussian", "shift": 5.0, "fwhm": 0.05}], mode="rows",
        show_report=False, show_warnings=False, **kwargs)["rows"]
    return rows, {"name": "vdlist", "raw": [str(d) for d in delays], "seconds": delays}


@pytest.mark.parametrize("value_source", ["amplitude", "area"])
def test_inverted_slices_are_left_out_of_t1_and_reported(value_source):
    from opennmr.processing import relaxation

    rows, vdlist = _inversion_rows()
    with pytest.warns(UserWarning, match="left out of this fit"):
        result = relaxation.NMR2D_fit_relaxation(
            rows, model="inversion_recovery", vdlist=vdlist, value_source=value_source,
            show_report=False)[0]
    assert result["params"]["T1"] == pytest.approx(0.8, rel=0.04)
    assert "Allow negative peak intensities" in result["warnings"][0]
    assert "Warning:" in relaxation.format_relaxation_report(result)


def test_zeros_stay_in_a_decay_fit():
    from opennmr.processing import relaxation

    rows, _vdlist = _inversion_rows()
    keep, note = relaxation.inversion_exclusion(rows, 0, "exponential_decay")
    assert keep.all() and note is None


def test_too_few_positive_slices_are_all_used_and_the_times_flagged():
    from opennmr.processing import relaxation

    rows, _vdlist = _inversion_rows()
    keep, note = relaxation.inversion_exclusion(rows[:8], 0, "inversion_recovery")
    assert keep.all()
    assert "Do not trust" in note


def test_gui_curve_fit_notes_name_the_peak():
    from opennmr.gui.main_window import MainWindow

    text = MainWindow._curve_fit_notes([{"peak_label": "A", "warnings": ["3 slice(s) left out"]},
                                        {"peak_label": "B", "warnings": []}])
    assert text == "A: 3 slice(s) left out"


# ---- a stopped combined fit is not restarted -------------------------------------------------

def test_a_stopped_combined_fit_is_not_restarted(monkeypatch):
    res = _csa_data()
    real = CF._fit_combined_once
    first = real(res, _start(), n_zcw=2584)
    bad = dict(first, quality=dict(first["quality"], reduced_chi2=17.0, rmse=0.2),
               warnings=[], log="")
    calls = []

    def fake(results, sites, **kwargs):
        calls.append(1)
        return bad

    monkeypatch.setattr(CF, "_fit_combined_once", fake)
    monkeypatch.setattr(CF._fit_progress, "stopped_early", lambda: True)
    assert CF.fit_combined(res, _start(), n_zcw=2584) is bad
    assert len(calls) == 1


# ---- shearing data whose F1 grid is reversed (Spinsolve) ------------------------------------

def test_shearing_finds_the_carrier_of_a_reversed_grid():
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    from opennmr.notebook import shearing

    n1, n2, sw1, sw2, c1, c2 = 64, 128, 4000.0, 8000.0, 300.0, 500.0
    ascending = c1 - sw1 / 2 + np.arange(n1) * sw1 / n1
    y_hz = ascending + sw1 / n1                      # descending from here once reversed
    y_hz = y_hz[::-1] - sw1 / n1                     # c1 + SW/2 - SW/n ... c1 - SW/2
    x_hz = c2 + sw2 / 2 - np.arange(n2) * sw2 / n2
    spectrum = NMRSpectrum(
        data=np.zeros((n1, n2)),
        axes=[NMRAxis(kind="frequency", ppm=y_hz / 80.0, hz=y_hz),
              NMRAxis(kind="frequency", ppm=x_hz / 80.0, hz=x_hz)],
        metadata=NMRMetadata(vendor="spinsolve", nucleus="1H", nucleus_indirect="1H",
                             sfo1=80.0, sfo1_indirect=80.0, homonuclear=True,
                             raw={"fid_dt": 1 / sw2, "fid_dt_f1": 1 / sw1,
                                  "grid_reversed": (True, False)}))
    view = shearing._view(spectrum)
    assert view["c1"] == pytest.approx(c1)
    assert view["c2"] == pytest.approx(c2)
