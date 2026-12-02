"""Settings ▸ Updates ▸ Uninstall openNMR… (gui/update_panel.py over
opennmr.uninstall; 2026-12-01). Nothing is uninstalled: planning, asking and
launching are seams, and the app is never really closed."""
import pytest

from opennmr import uninstall
from opennmr.gui import update_panel


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    from opennmr.gui.main_window import MainWindow
    return MainWindow()


def _panel(window, monkeypatch, kind="pip", answer=(True, False), manual=False):
    panel = update_panel.UpdatesPanel({}, parent=window)
    panel._kind = kind
    plans, launched, asked = [], [], []

    def plan(remove_settings):
        p = uninstall.UninstallPlan(kind=kind, platform="linux", argv=[] if manual else ["helper"],
                                    manual=manual, message="By hand.", command="pip uninstall opennmr",
                                    remove_settings=remove_settings)
        plans.append(p)
        return p

    monkeypatch.setattr(panel, "_plan_uninstall", plan)
    monkeypatch.setattr(panel, "_launch_uninstall", lambda p: launched.append(p))
    monkeypatch.setattr(panel, "_confirm_uninstall", lambda p: (asked.append(p), answer)[1])
    exits = []
    monkeypatch.setattr(panel, "_exit_app", lambda: exits.append(True))
    return panel, plans, launched, asked, exits


def test_settings_has_uninstall_button(window):
    panel = window.updates_panel
    assert panel.isAncestorOf(panel.uninstall_button)
    assert "Uninstall" in panel.uninstall_button.text()


def test_uninstall_asks_first_and_declining_changes_nothing(window, monkeypatch):
    panel, plans, launched, asked, exits = _panel(window, monkeypatch, answer=(False, False))
    panel._on_uninstall_clicked()
    assert asked and not launched and not exits
    assert panel.status_label.text() == "Nothing was removed."


def test_uninstall_confirmed_launches_and_quits(window, monkeypatch):
    panel, plans, launched, asked, exits = _panel(window, monkeypatch, answer=(True, False))
    panel._on_uninstall_clicked()
    assert len(launched) == 1 and not launched[0].remove_settings and exits


def test_ticking_delete_settings_is_passed_to_the_plan(window, monkeypatch):
    panel, plans, launched, asked, exits = _panel(window, monkeypatch, answer=(True, True))
    panel._on_uninstall_clicked()
    assert launched[0].remove_settings is True


def test_manual_plan_shows_the_command_and_removes_nothing(window, monkeypatch):
    panel, plans, launched, asked, exits = _panel(window, monkeypatch, manual=True)
    panel._on_uninstall_clicked()
    assert not asked and not launched and not exits
    assert "By hand." in panel.status_label.text()
    assert panel.command_edit.text() == "pip uninstall opennmr"


def test_launch_failure_leaves_openNMR_open(window, monkeypatch):
    panel, plans, launched, asked, exits = _panel(window, monkeypatch)

    def boom(plan):
        raise uninstall.InstallError("denied")
    monkeypatch.setattr(panel, "_launch_uninstall", boom)
    panel._on_uninstall_clicked()
    assert not exits and "nothing was removed" in panel.status_label.text()
