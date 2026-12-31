"""Fixes from the 2026-12-31 code review: processed Bruker reading
(byte order, data type, scaling, cropping), peak integrals and their
errors, decimal commas in ppm ranges, relaxation weighting, and smaller
items. Synthetic data only."""
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from opennmr.io import bruker
from opennmr.notebook import (combined_fitting, combined_hamiltonian, csa_fitting, csa_relaxation,
                              fit_ranges, jcoupling_fitting, one_d, series_fitting, two_d, utils)
from opennmr.notebook import fitting as nb_fitting
from opennmr.notebook import relaxation as nb_relaxation
from opennmr.plotting import style
from opennmr.processing import fitting as p_fitting
from opennmr.processing import relaxation as p_relaxation


def _write(path, text):
    with open(path, "w") as handle:
        handle.write(text)


def _dtype(bytordp, dtypp):
    return (">" if bytordp else "<") + ("f8" if dtypp == 2 else "i4")


def _acqu(nuc):
    return (f"##$NUC1= <{nuc}>\n##$BF1= 400.0\n##$SFO1= 400.0\n##$O1= 0\n"
            "##$NS= 1\n##$SW_h= 8000\n##$TD= 2048\n")


def _make_1d(root, bytordp=0, dtypp=0, nc=0, imag=True):
    """A +/-10 ppm spectrum (1024 points, descending) with a peak at point 256."""
    pdata = os.path.join(str(root), "pdata", "1")
    os.makedirs(pdata)
    _write(os.path.join(str(root), "acqus"), _acqu("1H"))
    _write(os.path.join(pdata, "procs"),
           f"##$SW_p= 8000\n##$SI= 1024\n##$SF= 400.0\n##$NC_proc= {nc}\n"
           f"##$BYTORDP= {bytordp}\n##$DTYPP= {dtypp}\n")
    y = np.round(1e6 * np.exp(-((np.arange(1024) - 256) / 8.0) ** 2))
    y.astype(_dtype(bytordp, dtypp)).tofile(os.path.join(pdata, "1r"))
    if imag:
        (y / 2).astype(_dtype(bytordp, dtypp)).tofile(os.path.join(pdata, "1i"))
    return str(root), y


# ------------------------------------------------------------
# Processed Bruker data
# ------------------------------------------------------------

@pytest.mark.parametrize("bytordp,dtypp", [(0, 0), (1, 0), (0, 2), (1, 2)])
def test_1d_readers_honour_byte_order_type_and_scale(tmp_path, bytordp, dtypp):
    path, y = _make_1d(tmp_path, bytordp, dtypp, nc=-2)
    loaded = bruker.read_1d_processed(path)
    results = one_d.NMR1dimport(path)
    for data in (loaded.data, results["real_spectrum"]):
        assert data.size == 1024
        np.testing.assert_allclose(data, y / 4)
    np.testing.assert_allclose(results["x_ppm"], loaded.axes[0].ppm)


def test_missing_imaginary_part_warns_instead_of_failing(tmp_path):
    path, _ = _make_1d(tmp_path, imag=False)
    with pytest.warns(UserWarning, match="imaginary"):
        results = one_d.NMR1dimport(path)
    assert not results["imag_spectrum"].any()


@pytest.mark.parametrize("f1p,f2p,lo,hi", [(5, -5, -5, 5), (-5, 5, -5, 5),
                                           (5, -50, -10, 5), (50, -50, -10, 10)])
def test_ppm_window_is_the_one_asked_for(tmp_path, f1p, f2p, lo, hi):
    path, _ = _make_1d(tmp_path)
    x = one_d.NMR1dimport(path, f1p=f1p, f2p=f2p)["x_ppm"]
    assert x.min() == pytest.approx(lo, abs=0.05)
    assert x.max() == pytest.approx(hi, abs=0.05)


def test_ppm_window_outside_the_data_raises(tmp_path):
    path, _ = _make_1d(tmp_path)
    with pytest.raises(ValueError, match="covers"):
        one_d.NMR1dimport(path, f1p=50, f2p=40)


@pytest.mark.parametrize("bytordp,dtypp", [(1, 0), (0, 2)])
def test_2d_readers_honour_byte_order_type_and_scale(tmp_path, bytordp, dtypp):
    pdata = tmp_path / "pdata" / "1"
    os.makedirs(pdata)
    _write(tmp_path / "acqus", _acqu("1H"))
    _write(tmp_path / "acqu2s", _acqu("off"))
    _write(pdata / "procs", "##$SW_p= 8000\n##$SI= 64\n##$SF= 400.0\n##$NC_proc= 3\n"
                            f"##$XDIM= 64\n##$BYTORDP= {bytordp}\n##$DTYPP= {dtypp}\n")
    _write(pdata / "proc2s", "##$SW_p= 1\n##$SI= 4\n##$SF= 400.0\n##$NC_proc= 0\n##$XDIM= 1\n")
    block = np.arange(256, dtype=float).reshape(4, 64)
    block.astype(_dtype(bytordp, dtypp)).tofile(str(pdata / "2rr"))
    np.testing.assert_allclose(bruker.read_2d_processed(str(tmp_path)).data, block * 8)
    np.testing.assert_allclose(two_d.NMR2dimport(str(tmp_path))["spectrum"], block * 8)

    # A window given low-to-high is that window, not what lies below it.
    x = two_d.NMR2dimport(str(tmp_path), f2l=-2, f2r=2)["x_ppm"]
    assert x.min() >= -2 and x.max() <= 2 and x.size > 1


# ------------------------------------------------------------
# Integrals
# ------------------------------------------------------------

_LORENTZ_AREA = 100 * 2 * np.pi / 2


@pytest.mark.parametrize("module", [nb_fitting, p_fitting])
def test_peak_area_does_not_depend_on_the_window(module):
    peaks = [{"type": "lorentzian", "shift": 0.0, "fwhm": 2.0}]
    popt = np.array([0.0, 2.0, 100.0, 0.0, 0.0])
    x = np.linspace(10, -10, 2001)
    components = [p_fitting.lorentzian(x, 0.0, 2.0, 100.0), np.zeros_like(x)]
    area = module.compute_integrals(x, components, popt, peaks)[0][0]
    assert area == pytest.approx(_LORENTZ_AREA)
    assert module.window_integrals(x, components)[0] < 0.95 * _LORENTZ_AREA


def test_notebook_and_gui_share_the_integral_code():
    assert nb_fitting.compute_integrals is p_fitting.compute_integrals
    assert nb_fitting.compute_integral_errors is p_fitting.compute_integral_errors


@pytest.mark.parametrize("kind", ["gaussian", "lorentzian", "pseudo_voigt"])
def test_integral_error_matches_the_scatter_of_sampled_parameters(kind):
    peak = {"type": kind, "shift": 0.0, "fwhm": 1.0}
    mean = np.array([0.0, 1.0, 10.0] + ([0.5] if kind == "pseudo_voigt" else []))
    n = mean.size
    root = np.random.default_rng(1).normal(size=(n, n)) * 0.004
    cov = root @ root.T
    errors = p_fitting.compute_integral_errors(mean, cov, [peak], [1.0])
    samples = np.random.default_rng(2).multivariate_normal(mean, cov, 40000)
    areas = [p_fitting.compute_integrals(None, None, s, [peak])[0][0] for s in samples]
    assert errors[0] == pytest.approx(np.std(areas), rel=0.05)


# ------------------------------------------------------------
# Decimal commas
# ------------------------------------------------------------

@pytest.mark.parametrize("text", ["1,5 to 2,5", "1,5-2,5", "0 to 2,5", "(1,5 to 2,5)", "5,10"])
def test_decimal_comma_is_refused(text):
    with pytest.raises(ValueError):
        fit_ranges.parse_ppm_ranges(text)


@pytest.mark.parametrize("text", ["5 to 10, 12 to 30", "5 to 10,12 to 30", "(5,10), (12,30)",
                                  "5-10,12-30", "5:10; 12:30"])
def test_separator_commas_still_work(text):
    assert fit_ranges.parse_ppm_ranges(text) == [(5.0, 10.0), (12.0, 30.0)]


# ------------------------------------------------------------
# Relaxation weighting
# ------------------------------------------------------------

@pytest.mark.parametrize("module", [nb_relaxation, p_relaxation])
def test_one_zero_error_does_not_switch_weighting_off(module):
    t = np.linspace(0.1, 10, 12)
    y = 1 - 2 * np.exp(-t / 2.0) + np.random.default_rng(3).normal(0, 0.02, t.size)
    errors = np.linspace(0.01, 0.1, t.size)
    errors[4] = 0.0
    with pytest.warns(UserWarning, match="1 of 12"):
        fit = module.fit_relaxation(t, y, y_err=errors)
    assert fit["weighted"] and fit["warnings"]
    usable = np.where(errors > 0, errors, np.median(errors[errors > 0]))
    expected = module.fit_relaxation(t, y, y_err=usable)
    assert fit["popt"] == pytest.approx(expected["popt"])


@pytest.mark.parametrize("module", [nb_relaxation, p_relaxation])
def test_nan_intensity_is_named(module):
    with pytest.raises(ValueError, match="point"):
        module.fit_relaxation([1, 2, 3, 4], [0.1, np.nan, 0.5, 0.7])


# ------------------------------------------------------------
# Smaller items
# ------------------------------------------------------------

def test_one_mass_applies_to_every_spectrum():
    assert utils.broadcast_per_spectrum([5.5], 3, "mass") == [5.5] * 3
    with pytest.raises(ValueError, match="mass"):
        utils.broadcast_per_spectrum([1, 2], 3, "mass")


def test_normalisation_keeps_zero_at_zero():
    np.testing.assert_allclose(utils.normalise_to_peak([0.0, -4.0, 2.0]), [0.0, -1.0, 0.5])


def test_missing_font_is_substituted_with_one_warning():
    with pytest.warns(UserWarning, match="not installed"):
        first = style.installed_font("No Such Font 123")
    assert first != "No Such Font 123"
    assert style.installed_font("No Such Font 123") == first
    assert style.installed_font("DejaVu Sans") == "DejaVu Sans"


# ------------------------------------------------------------
# fit_spectrum returns the spectrum's own units
# ------------------------------------------------------------

def _raw_peak_spectrum(scale=1000.0, offset=50.0):
    from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
    x = np.linspace(4.0, 6.0, 1500)
    y = p_fitting.lorentzian(x, 5.0, 0.06, scale) + offset
    y = y + np.random.default_rng(4).normal(0, scale / 500, x.size)
    metadata = NMRMetadata(vendor="bruker", nucleus="1H", sfo1=400.0, raw={"slice": {"index": 1, "shift": 0}})
    return NMRSpectrum(data=y, axes=[NMRAxis(kind="frequency", ppm=x, hz=x * 400.0)], metadata=metadata)


_PEAK = [{"type": "lorentzian", "shift": 5.0, "fwhm": 0.06}]


def test_normalised_and_raw_fits_return_the_same_numbers():
    spectrum = _raw_peak_spectrum()
    a = p_fitting.fit_spectrum(spectrum, _PEAK, use_normalised=True)
    b = p_fitting.fit_spectrum(spectrum, _PEAK, use_normalised=False)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-3, atol=0.1)
    np.testing.assert_allclose(np.sqrt(np.diag(a[1])), np.sqrt(np.diag(b[1])), rtol=0.05)


def test_normalised_slice_fit_is_consistent_with_its_data():
    spectrum = _raw_peak_spectrum()
    out = p_fitting.NMR2D_fit_slices({"rows": [spectrum]}, _PEAK, normalize=True, show_warnings=False,
                                     amplitude_bound_regions=[(4.0, 6.0)])["rows"][0]
    assert out["popt"][2] * out["scale"] == pytest.approx(1000.0, rel=0.02)
    assert np.abs(out["y"] - out["y_fit"]).max() < 0.02


# ------------------------------------------------------------
# Full-pattern areas
# ------------------------------------------------------------

def test_jcoupling_area_covers_the_whole_multiplet():
    info = {"site_slices": [(0, 4)], "larmor_Hz": 400e6, "lineshape": "lorentzian", "x_ref": 0.0,
            "topologies": [[{"nuclide": "1H", "n": 1, "spin": 0.5, "abundance": 1.0}]], "labels": ["a"]}
    popt = np.array([1.0, 7.0, 0.01, 5.0, 0.0, 0.0])
    wide = np.linspace(-99.0, 101.0, 2_000_001)
    component = jcoupling_fitting.evaluate_jcoupling_fit(wide, popt, info, return_components=True)[1][0]
    area = jcoupling_fitting.jcoupling_full_areas(popt, info)[0]
    assert area == pytest.approx(np.trapezoid(component, wide), rel=1e-3)


def _csa_fit(lineshape):
    x = np.linspace(-60.0, 60.0, 512)          # cuts the pattern's tails
    info = {"n_sites": 1, "x_ref": 0.0, "labels": ["A"],
            "sim_kwargs": {"lineshape": lineshape, "n_theta": 60, "n_phi": 120}}
    return x, np.array([0.0, 80.0, 0.3, 3.0, 100.0, 0.0, 0.0, 0.0]), info


def test_csa_area_does_not_stop_at_the_window():
    x, popt, info = _csa_fit("lorentzian")
    component = csa_fitting.evaluate_csa_fit(x, popt, info, return_components=True)[1][0]
    area = csa_relaxation.compute_csa_integrals(x, popt, info)[0][0]
    assert area > 1.01 * np.trapezoid(component, x)

    wide, curves = series_fitting.model_components("csa", {"x": x, "popt": popt, "info": info})[1:]
    assert np.trapezoid(curves[0], wide) == pytest.approx(area)
    # Equal at the fitted peak and close in the middle. They differ towards the
    # edges, where the curve on x lacks what is broadened in from outside it.
    again = np.interp(x, wide, curves[0])
    peak = np.argmax(component)
    assert again[peak] == pytest.approx(component[peak])
    centre = np.abs(x) < 30
    np.testing.assert_allclose(again[centre], component[centre], rtol=0.02)


def test_csa_area_error_includes_the_width():
    x, popt, info = _csa_fit("gaussian")
    integrals = csa_relaxation.compute_csa_integrals(x, popt, info)[0]
    cov = np.zeros((8, 8))
    cov[4, 4] = 1.0
    amplitude_only = csa_relaxation.compute_csa_integral_errors(popt, cov, info, integrals, x=x)[0]
    assert amplitude_only == pytest.approx(integrals[0] / 100.0)
    cov[3, 3] = 0.25
    assert csa_relaxation.compute_csa_integral_errors(popt, cov, info, integrals, x=x)[0] > amplitude_only


def test_combined_fit_records_full_site_areas():
    x = np.linspace(-200.0, 200.0, 2048)
    step = x[1] - x[0]
    site = (combined_hamiltonian.Site(nucleus="7Li", label="A", delta_iso=0.0, amount=100.0, fwhm=3.0)
            .add_csa(60.0, 0.3).to_dict())
    kwargs = {"larmor_Hz": 155e6, "mas_Hz": 8000.0, "n_zcw": 610}
    y = combined_hamiltonian.simulate_combined([site], x, **kwargs)["real_spec"]
    narrow = np.abs(x) < 30          # some spinning sidebands lie outside
    fit = combined_fitting.fit_combined({"x_ppm": x[narrow], "real_spectrum": y[narrow]},
                                        [dict(site, amount=80.0)], **kwargs)
    assert fit["site_areas"]["A"] == pytest.approx(100.0 * step, rel=0.02)
    assert fit["site_spectra"]["A"].sum() * step < 0.9 * fit["site_areas"]["A"]
    assert series_fitting.reference_areas("combined", fit) == [fit["site_areas"]["A"]]


def test_new_area_helpers_are_on_the_notebook_api():
    import opennmr.notebook as nmr
    for name in ("jcoupling_full_areas", "reference_areas", "full_site_area"):
        assert name in nmr.__all__ and callable(getattr(nmr, name))
