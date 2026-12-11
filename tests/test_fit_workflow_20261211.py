"""The order of an analysis and the three ways to begin a fit
(opennmr.notebook.fit_workflow, and the Start From… menu in the Fit tab)."""
import numpy as np
import pytest

from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
from opennmr.notebook import fit_workflow as fw


def _spec(raw=None):
    ppm = np.linspace(10, -10, 16)
    meta = NMRMetadata(vendor="simulated", nucleus="1H", sfo1=400.0, raw=dict(raw or {}))
    return NMRSpectrum(data=np.zeros(16), axes=[NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400)],
                       metadata=meta)


PEAKS = {"slice_fit_results": [{"popt": [1.0], "r_squared": 0.99}, {"popt": [1.1], "r_squared": 0.98}]}
INTEGRALS = {"slice_fit_results": [{"regions": [{"integral": 1.0}]}]}


def test_render_is_always_the_last_step():
    assert fw.STEPS[-1] == "render" and fw.STEPS.index("fit") < fw.STEPS.index("render")
    assert all(step in fw.STEP_LABELS for step in fw.STEPS)


def test_order_problems_names_what_is_missing():
    assert fw.order_problems({"load", "process", "regions", "fit"}, "render") == []
    problems = fw.order_problems({"load"}, "fit")
    assert len(problems) == 2 and "Process" in problems[0] and "regions" in problems[1]
    assert fw.order_problems({"load", "process"}, "fit", needs_regions=False) == []
    assert fw.order_problems({"load", "process", "regions", "fit"}, "render") == []   # export optional
    with pytest.raises(ValueError):
        fw.order_problems(set(), "dance")


def test_next_step():
    assert fw.next_step({"load", "process"}) == "regions" and fw.next_step(fw.STEPS) is None


def test_render_is_current_only_after_every_change():
    assert not fw.render_is_current(None)
    assert fw.render_is_current(5, processed_at=3, fitted_at=5, style_at=4)
    assert not fw.render_is_current(5, fitted_at=6)
    assert not fw.render_is_current(5, style_at=9)


def test_has_fit_distinguishes_peak_fits_from_integrals():
    assert fw.has_fit(_spec(PEAKS), "peaks") and not fw.has_fit(_spec(PEAKS), "integrals")
    assert fw.has_fit(_spec(INTEGRALS), "integrals") and not fw.has_fit(_spec(INTEGRALS), "peaks")
    assert not fw.has_fit(_spec(), "peaks") and not fw.has_fit(_spec(), "curve")
    assert fw.has_fit(_spec({"relaxation_fit_results": [{"t": [1]}]}), "curve")
    assert fw.has_fit(_spec({"fits": {"csa": {}}}), "csa") and not fw.has_fit(_spec(), "csa")


def test_describe_fit():
    assert fw.describe_fit(_spec(PEAKS), "peaks") == "peak fit of 2 slice(s)"
    assert fw.describe_fit(_spec(INTEGRALS), "integrals") == "integrals of 1 slice"
    assert fw.describe_fit(_spec(), "peaks") == ""


def test_no_fit_anywhere_offers_only_a_new_fit():
    options = fw.fit_start_options(_spec(), [("other", _spec())], "peaks")
    assert [o["key"] for o in options] == ["new"]


def test_existing_fit_and_other_datasets_are_offered_in_a_fixed_order():
    here, a, b = _spec(PEAKS), _spec(PEAKS), _spec(INTEGRALS)
    options = fw.fit_start_options(here, [("here", here), ("A", a), ("B", b)], "peaks")
    assert [o["key"] for o in options] == ["existing", "new", "from"]
    assert options[2]["source"] == 1 and "A" in options[2]["label"]     # not itself, not integrals
    assert options[0]["label"].startswith("Use the fit already made")


def test_start_menu_in_the_gui(qapp):
    from opennmr.gui.main_window import MainWindow
    win = MainWindow()
    assert "isotropic" in win.fit_start_buttons
    menu = win.fit_start_buttons["isotropic"].menu()
    menu.aboutToShow.emit()                      # nothing selected: must not raise
    assert [a.text() for a in menu.actions()] == ["Select a dataset first"]


from test_gui import qapp  # noqa: E402,F401 -- fixture


def test_f5_refreshes_the_open_list(qapp):
    from PySide6.QtGui import QKeySequence
    from opennmr.gui.main_window import MainWindow
    win = MainWindow()
    seen = []
    win.data_browser.refreshRequested.connect(lambda: seen.append(1))
    assert win.refresh_open_shortcut.key() == QKeySequence("F5")
    win.refresh_open_shortcut.activated.emit()
    assert seen == [1]


def test_ctrl_j_opens_the_sample_information_panel(qapp):
    from PySide6.QtGui import QKeySequence
    from opennmr.gui.main_window import MainWindow
    win = MainWindow()
    assert win.sample_info_action.shortcut() == QKeySequence("Ctrl+J")
    assert win.notes_drawer_action.shortcut() == QKeySequence("Ctrl+T")       # unchanged
    win._focus_sample_info()                       # no experiment selected: opens, must not raise
    assert win.notes_drawer.isOpen()
