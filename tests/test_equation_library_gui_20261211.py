"""The equation library in the Relaxation tab, and the units/ppm-Hz canvas path."""
import numpy as np
import pytest

from opennmr.gui.main_window import MainWindow

from test_gui import qapp  # noqa: F401 -- fixture


def _custom(win):
    win.relaxation_model_combo.setCurrentIndex(win.relaxation_model_combo.findData("custom"))


def test_library_lists_categories_as_unselectable_headings(qapp):
    win = MainWindow()
    combo = win.custom_library_combo
    headings = [i for i in range(combo.count()) if not combo.model().item(i).isEnabled()]
    assert len(headings) == 8
    assert combo.itemData(0) is None and combo.itemData(headings[0]) is None
    assert combo.findData("avrami") > 0


def test_library_choice_fills_the_equation_and_stays_editable(qapp):
    win = MainWindow()
    _custom(win)
    win.custom_library_combo.setCurrentIndex(win.custom_library_combo.findData("avrami"))
    win._on_equation_library_chosen(win.custom_library_combo.currentIndex())
    assert win.custom_equation_edit.text() == "Xinf*(1 - exp(-(k*x)**n))"
    assert "Xinf, k, n" in win.custom_params_label.text()
    assert "Avrami" in win.custom_library_note.text()
    win.custom_equation_edit.setText("Xinf*(1 - exp(-(k*x)**2))")           # edit it
    spec = win._build_custom_relaxation_model()
    assert spec["params"] == ["Xinf", "k"]


def test_equation_box_gives_a_plain_error_for_a_missing_x(qapp):
    win = MainWindow()
    _custom(win)
    win.custom_equation_edit.setText("A + B")
    assert "no 'x'" in win.custom_params_label.text()


def test_minutes_and_hours_are_offered_as_time_units(qapp):
    win = MainWindow()
    labels = [win.delay_unit_combo.itemText(i) for i in range(win.delay_unit_combo.count())]
    assert labels[:3] == ["s", "ms", "µs"] and "min" in labels and "h" in labels


def test_mm_axis_runs_the_same_way_for_a_negative_gamma_nucleus(qapp):
    from opennmr.gui.widgets.canvas import MplCanvas
    from opennmr.core.spectrum import NMRAxis
    canvas = MplCanvas()
    canvas.set_imaging_gradient_params(-4.317e6, 10.0)                      # 15N
    assert canvas._imaging_hz_per_mm() > 0
    ppm = np.linspace(5, -5, 11)
    axis = NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 40.0)
    mm = canvas._axis_values_in_unit(axis, "mm")
    assert np.all(np.sign(np.diff(mm)) == np.sign(np.diff(axis.hz)))


def test_ppm_only_axis_does_not_raise_for_hz(qapp):
    from opennmr.gui.widgets.canvas import MplCanvas
    from opennmr.core.spectrum import NMRAxis
    canvas = MplCanvas()
    axis = NMRAxis(kind="frequency", ppm=np.linspace(5, -5, 11))
    assert canvas._axis_values_in_unit(axis, "hz") is None                  # no field known: refuse
    assert canvas._axis_values_in_unit(axis, "mm") is None
    assert canvas._axis_values_in_unit(axis, "ppm") is not None
