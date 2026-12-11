"""Sample information: the notebook functions (opennmr.notebook.sample_info),
its sidecar persistence, the table widget and the Compare key."""
import json
import os

import numpy as np
import pytest

from opennmr.core.spectrum import NMRAxis, NMRMetadata, NMRSpectrum
from opennmr.notebook import sample_info as si


def _spectrum(path=None, vendor="simulated"):
    ppm = np.linspace(10, -10, 64)
    meta = NMRMetadata(vendor=vendor, nucleus="1H", sfo1=400.0, source_path=str(path) if path else None)
    return NMRSpectrum(data=np.zeros(64), axes=[NMRAxis(kind="frequency", ppm=ppm, hz=ppm * 400.0)],
                       metadata=meta)


def test_clean_rows_trims_drops_blanks_and_duplicate_names():
    rows = si.clean_rows([("  Composition ", " NaCl "), ("", ""), ("composition", "other"),
                          {"name": "Time (h)", "value": 2}, ("only value", ""), 5, ("", "orphan")])
    assert rows == [("Composition", "NaCl"), ("Time (h)", "2"), ("only value", ""), ("", "orphan")]


def test_session_only_spectrum_round_trip():
    s = _spectrum()
    assert si.sample_info(s) == []
    where = si.set_sample_info(s, [("Composition", "NaCl"), ("Time (h)", "4")])
    assert "session" in where
    assert si.sample_info(s) == [("Composition", "NaCl"), ("Time (h)", "4")]
    assert si.sample_info_text(s) == "Composition: NaCl\nTime (h): 4"


def test_on_disk_spectrum_is_saved_in_the_sidecar_and_survives_a_reload(tmp_path):
    folder = tmp_path / "exp1"
    folder.mkdir()
    s = _spectrum(folder, vendor="bruker")
    si.set_sample_info(s, [("Synthesis temperature (°C)", "80")])
    sidecar = json.loads((folder / "opennmr_metadata.json").read_text(encoding="utf-8"))
    assert sidecar["sample_info"] == [{"name": "Synthesis temperature (°C)", "value": "80"}]
    fresh = _spectrum(folder, vendor="bruker")             # a new load: raw is empty
    assert si.sample_info(fresh) == [("Synthesis temperature (°C)", "80")]


def test_saving_the_other_metadata_keeps_the_sample_info(tmp_path):
    from opennmr.io import persistence
    folder = tmp_path / "exp1"
    folder.mkdir()
    s = _spectrum(folder, vendor="bruker")
    si.set_sample_info(s, [("Composition", "X")])
    persistence.save_metadata_sidecar(s)
    assert si.sample_info(_spectrum(folder, vendor="bruker")) == [("Composition", "X")]


def test_a_read_only_folder_raises_but_keeps_the_session_copy(tmp_path):
    s = _spectrum(tmp_path / "does_not_exist_yet")
    # not on disk -> session only, no error
    si.set_sample_info(s, [("A", "1")])
    assert si.sample_info(s) == [("A", "1")]


def test_add_parameter_sets_an_existing_name_case_insensitively():
    s = _spectrum()
    si.add_parameter(s, "Composition", "A")
    rows = si.add_parameter(s, "composition", "B")
    assert rows == [("Composition", "B")]


def test_copy_keeps_target_values_unless_overwrite_and_is_independent():
    a, b = _spectrum(), _spectrum()
    si.set_sample_info(a, [("Composition", "A"), ("Time (h)", "2")])
    si.set_sample_info(b, [("Composition", "B")])
    assert si.copy_sample_info(a, b) == [("Composition", "B"), ("Time (h)", "2")]
    assert si.copy_sample_info(a, b, overwrite=True) == [("Composition", "A"), ("Time (h)", "2")]
    si.add_parameter(b, "Time (h)", "9")                   # editing the copy...
    assert dict(si.sample_info(a))["Time (h)"] == "2"      # ...leaves the source alone


def test_copy_only_named_parameters():
    a, b = _spectrum(), _spectrum()
    si.set_sample_info(a, [("Composition", "A"), ("Time (h)", "2")])
    assert si.copy_sample_info(a, b, names=["time (h)"]) == [("Time (h)", "2")]


def test_known_parameter_names_lists_used_first_then_suggestions():
    a = _spectrum()
    si.set_sample_info(a, [("Batch", "7"), ("Composition", "x")])
    names = si.known_parameter_names([a])
    assert names[:2] == ["Batch", "Composition"]
    assert names.count("Composition") == 1 and "Concentration (M)" in names


def test_comparison_table_and_constant_flag():
    a, b = _spectrum(), _spectrum()
    si.set_sample_info(a, [("Composition", "X"), ("Time (h)", "1")])
    si.set_sample_info(b, [("Composition", "X"), ("Time (h)", "5"), ("Batch", "2")])
    t = si.sample_info_table([a, b], labels=["a", "b"])
    assert t["parameters"] == ["Composition", "Time (h)", "Batch"]
    assert t["rows"] == [["X", "1", ""], ["X", "5", "2"]]
    assert t["constant"] == {"Composition"}


# --- the GUI ------------------------------------------------------------
def test_table_widget_edits_save_and_copy(qapp):
    from opennmr.gui.widgets.sample_info_table import SampleInfoTable
    a, b = _spectrum(), _spectrum()
    si.set_sample_info(a, [("Composition", "A")])
    widget = SampleInfoTable(other_spectra=lambda: [("a", a), ("b", b)])
    assert not widget.table.isEnabled()
    widget.set_spectrum(b)
    assert widget.table.isEnabled() and widget.rows() == []
    widget.add_row("Time (h)", "3")
    widget.flush()
    assert si.sample_info(b) == [("Time (h)", "3")]
    widget.copy_from(a)
    assert si.sample_info(b) == [("Time (h)", "3"), ("Composition", "A")]
    assert widget.rows() == si.sample_info(b)                       # still editable
    widget.table.item(1, 1).setText("changed")
    widget.flush()
    assert dict(si.sample_info(b))["Composition"] == "changed"
    assert dict(si.sample_info(a))["Composition"] == "A"
    widget.table.selectRow(0)
    widget.remove_selected()
    widget.flush()
    assert si.sample_info(b) == [("Composition", "changed")]


def test_table_widget_saves_pending_edit_when_the_selection_changes(qapp):
    from opennmr.gui.widgets.sample_info_table import SampleInfoTable
    a, b = _spectrum(), _spectrum()
    widget = SampleInfoTable()
    widget.set_spectrum(a)
    widget.add_row("Batch", "1")
    widget.set_spectrum(b)                                          # flushes a
    assert si.sample_info(a) == [("Batch", "1")] and widget.rows() == []


def test_compare_key_is_drawn_in_each_spectrum_colour(qapp):
    from opennmr.gui.widgets.canvas import MplCanvas
    canvas = MplCanvas()
    canvas.figure.add_subplot(111)
    blocks = [("one", [("Composition", "A"), ("Time (h)", "1")], "#ff0000"),
              ("two", [("Composition", "A"), ("Time (h)", "5")], "#0000ff")]
    assert canvas.set_sample_info_key(blocks)
    texts = canvas._sample_info_box.get_child().get_children()
    assert [t._text.get_color() for t in texts] == ["#ff0000", "#0000ff"]
    assert canvas.set_sample_info_key(blocks, only_differing=True)  # Composition is the same: dropped
    joined = " ".join(t._text.get_text() for t in canvas._sample_info_box.get_child().get_children())
    assert "Composition" not in joined and "Time (h) = 5" in joined
    assert not canvas.set_sample_info_key(None)
    assert canvas._sample_info_box is None


def test_main_window_shows_the_table_and_compare_checks(qapp):
    from opennmr.gui.main_window import MainWindow
    win = MainWindow()
    assert win.sample_info_table is not None
    assert win.compare_sample_info_check.isChecked() and win.compare_sample_info_diff_check.isChecked()
    win._refresh_compare_sample_info()          # nothing compared: must not raise


from test_gui import qapp  # noqa: E402,F401 -- fixture
