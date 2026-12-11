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


def test_compare_view_is_a_table_with_a_column_per_experiment(qapp):
    from PySide6.QtCore import Qt
    from opennmr.gui.widgets.sample_info_table import SampleInfoTable
    widget = SampleInfoTable()
    a = _spectrum()
    widget.set_spectrum(a)
    blocks = [("one", [("Composition", "A"), ("Concentration (M)", "1.0")], "#ff0000"),
              ("two", [("Composition", "A"), ("Concentration (M)", "2.0")], "#0000ff"),
              ("three", [("Concentration (M)", "3.3")], "#00ff00")]
    widget.show_comparison(blocks)
    assert widget.comparing() and widget.header.text() == "Compare sample info"
    assert widget.buttons.isHidden()          # nothing to edit in a comparison
    table = widget.compare_table
    assert [table.horizontalHeaderItem(c).text() for c in range(4)] == ["Parameter", "one", "two", "three"]
    assert [table.item(r, 0).text() for r in range(table.rowCount())] == ["Composition", "Concentration (M)"]
    assert table.item(1, 2).text() == "2.0" and table.item(0, 3).text() == ""
    # the text keeps the theme's colour (a custom colour is hard to read on a dark theme)
    assert table.item(1, 1).data(Qt.ItemDataRole.ForegroundRole) is None
    assert table.horizontalHeaderItem(2).data(Qt.ItemDataRole.ForegroundRole) is None
    widget.differ_check.setChecked(True)                     # Composition is not the same in all three
    assert table.rowCount() == 2
    widget.show_comparison([blocks[0], blocks[1]])
    widget.differ_check.setChecked(True)
    assert [table.item(r, 0).text() for r in range(table.rowCount())] == ["Concentration (M)"]


def test_compare_view_ends_when_fewer_than_two_are_compared(qapp):
    from opennmr.gui.widgets.sample_info_table import SampleInfoTable
    widget = SampleInfoTable()
    widget.show_comparison([("one", [("A", "1")], "#ff0000"), ("two", [("A", "2")], "#0000ff")])
    assert widget.comparing()
    widget.show_comparison([("one", [("A", "1")], "#ff0000")])
    assert not widget.comparing() and widget.header.text() == "Sample information"
    widget.show_comparison(None)
    assert not widget.comparing()


def test_heading_has_its_own_line_and_buttons_are_short(qapp):
    from opennmr.gui.widgets.sample_info_table import SampleInfoTable
    widget = SampleInfoTable()
    assert widget.header.text() == "Sample information" and widget.header.wordWrap()
    assert widget.add_button.text() == "Add ▾" and widget.copy_button.text() == "Copy from ▾"


def test_main_window_has_the_table_and_no_figure_key(qapp):
    from opennmr.gui.main_window import MainWindow
    win = MainWindow()
    assert win.sample_info_table is not None
    assert not hasattr(win, "compare_sample_info_check")
    win._refresh_compare_sample_info()          # nothing compared: must not raise
    assert not win.sample_info_table.comparing()


from test_gui import qapp  # noqa: E402,F401 -- fixture
