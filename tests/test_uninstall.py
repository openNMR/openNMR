"""opennmr.uninstall: what Uninstall shows and what the detached helpers do
(Settings ▸ Updates ▸ Uninstall, ``python -m opennmr.uninstall``,
``opennmr.notebook.uninstall_opennmr``; 2026-12-01).

Nothing is really uninstalled: the Linux/macOS helper *scripts* run against
throw-away files (macOS with stand-in osascript), the pip helper against a
stand-in "python" that records its arguments, and the Windows plan is checked
as data -- the Inno Setup uninstaller itself can only be exercised on Windows
(packaging README)."""
import json
import os
import stat
import subprocess
import sys
import time

import pytest

from opennmr import uninstall, update_install
from opennmr.update_install import InstallError

posix_only = pytest.mark.skipif(sys.platform.startswith("win"), reason="runs /bin/sh helpers")


@pytest.fixture
def state(tmp_path, monkeypatch):
    folder = tmp_path / "home" / ".opennmr"
    folder.mkdir(parents=True)
    (folder / "ui_settings.json").write_text("{}")
    monkeypatch.setenv(update_install.STATE_DIR_ENV, str(folder))
    return folder


def _run(argv, timeout=60):
    return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=timeout)


# ---------------------------------------------------------------- planning

def test_plan_says_what_goes_and_what_stays(state, tmp_path):
    plan = uninstall.plan_uninstall("pip", scripts_dir=str(tmp_path))
    text = plan.describe()
    assert "This will remove:" in text and "This will NOT remove:" in text
    assert "spectra" in text                       # data is never touched
    assert str(state).replace(os.path.expanduser("~"), "~") in text or ".opennmr" in text
    assert not plan.remove_settings
    assert any("settings" in k for k in plan.keeps)


def test_remove_settings_moves_them_from_kept_to_removed(state, tmp_path):
    plan = uninstall.plan_uninstall("pip", remove_settings=True, scripts_dir=str(tmp_path))
    assert plan.remove_settings and plan.settings_dir == str(state)
    assert any("settings" in r for r in plan.removes)
    assert not any("settings" in k for k in plan.keeps)


def test_settings_folder_that_could_take_more_is_never_deleted(monkeypatch, tmp_path):
    for bad in ("", os.path.expanduser("~"), os.path.abspath(os.sep)):
        monkeypatch.setenv(update_install.STATE_DIR_ENV, bad)
        monkeypatch.setattr(update_install, "state_dir", lambda bad=bad: bad)
        plan = uninstall.plan_uninstall("pip", remove_settings=True, scripts_dir=str(tmp_path))
        assert not plan.remove_settings and plan.settings_dir == ""


def test_source_install_only_unlinks(state, tmp_path):
    plan = uninstall.plan_uninstall("source", scripts_dir=str(tmp_path))
    assert "folder itself" in plan.removes[0] and "git history" in plan.removes[0]


def test_pip_plan_runs_helper_with_pip_uninstall(state, tmp_path):
    plan = uninstall.plan_uninstall("pip", pid=4321, scripts_dir=str(tmp_path))
    if plan.manual:                                # the test Python may be system-managed
        pytest.skip(plan.message)
    helper, config = plan.argv[1], plan.argv[2]
    assert os.path.isfile(helper) and os.path.isfile(config)
    cfg = json.load(open(config))
    assert cfg["pid"] == 4321
    assert cfg["pip_argv"][1:] == ["-m", "pip", "uninstall", "-y", "opennmr"]
    assert cfg["remove_settings"] is False


def test_pip_blocked_environment_gives_manual_plan(state, monkeypatch):
    monkeypatch.setattr(update_install, "upgrade_blocker", lambda kind=None, python=None: "No permission.")
    plan = uninstall.plan_uninstall("pip")
    assert plan.manual and plan.argv == []
    assert "No permission." in plan.message and plan.command == "pip uninstall opennmr"
    with pytest.raises(InstallError):
        uninstall.launch_uninstall(plan)


def test_windows_app_uses_the_inno_uninstaller(state, tmp_path):
    app = tmp_path / "openNMR"
    app.mkdir()
    (app / "openNMR.exe").write_bytes(b"")
    (app / "unins000.exe").write_bytes(b"")
    plan = uninstall.plan_uninstall("app", platform="windows", exe=str(app / "openNMR.exe"))
    assert plan.argv[0].endswith("unins000.exe")
    assert "/SILENT" in plan.argv and "/REMOVESETTINGS=1" not in plan.argv
    plan = uninstall.plan_uninstall("app", platform="windows", exe=str(app / "openNMR.exe"),
                                    remove_settings=True)
    assert "/REMOVESETTINGS=1" in plan.argv


def test_windows_portable_copy_is_manual(state, tmp_path):
    (tmp_path / "openNMR.exe").write_bytes(b"")
    plan = uninstall.plan_uninstall("app", platform="windows", exe=str(tmp_path / "openNMR.exe"))
    assert plan.manual and "uninstaller" in plan.message


def test_inno_script_removes_settings_only_when_asked():
    iss = os.path.join(os.path.dirname(__file__), "..", "packaging", "windows", "openNMR.iss")
    text = open(iss, encoding="utf-8").read()
    assert "CurUninstallStepChanged" in text and "REMOVESETTINGS" in text
    assert "UninstallSilent" in text and "MB_DEFBUTTON2" in text   # default answer: keep


def test_appimage_and_bundle_not_found_are_manual(state, tmp_path):
    plan = uninstall.plan_uninstall("app", platform="linux", environ={}, exe="/x/openNMR")
    assert plan.manual
    plan = uninstall.plan_uninstall("app", platform="darwin", exe="/usr/bin/openNMR")
    assert plan.manual


def test_launch_start_failure_is_reported(state, tmp_path):
    plan = uninstall.UninstallPlan(kind="pip", platform="linux", argv=["nope"])

    def boom(*a, **k):
        raise OSError("denied")
    with pytest.raises(InstallError, match="denied"):
        uninstall.launch_uninstall(plan, popen=boom)


# ---------------------------------------------------------------- helpers

def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


@posix_only
def test_linux_script_removes_appimage_keeps_settings_by_default(state, tmp_path):
    image = tmp_path / "openNMR.AppImage"
    image.write_text("x")
    plan = uninstall.plan_uninstall("app", platform="linux", environ={"APPIMAGE": str(image)},
                                    pid=_dead_pid(), scripts_dir=str(tmp_path), log=str(tmp_path / "log"))
    assert _run(plan.argv).returncode == 0
    assert not image.exists() and state.exists()


@posix_only
def test_linux_script_removes_settings_when_asked(state, tmp_path):
    image = tmp_path / "openNMR.AppImage"
    image.write_text("x")
    plan = uninstall.plan_uninstall("app", platform="linux", environ={"APPIMAGE": str(image)},
                                    remove_settings=True, pid=_dead_pid(), scripts_dir=str(tmp_path),
                                    log=str(tmp_path / "log"))
    assert _run(plan.argv).returncode == 0
    assert not image.exists() and not state.exists()


@posix_only
def test_linux_script_waits_for_the_app_to_quit(state, tmp_path):
    image = tmp_path / "openNMR.AppImage"
    image.write_text("x")
    app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    plan = uninstall.plan_uninstall("app", platform="linux", environ={"APPIMAGE": str(image)},
                                    pid=app.pid, scripts_dir=str(tmp_path), log=str(tmp_path / "log"))
    helper = subprocess.Popen(plan.argv)
    time.sleep(0.7)
    assert image.exists()                           # the app is still running: nothing removed
    helper.wait(timeout=30)
    assert not image.exists()


@posix_only
def test_macos_script_trash_failure_falls_back_to_delete(state, tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "osascript"                    # Finder not available: fails
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    bundle = tmp_path / "Apps" / "openNMR.app"
    (bundle / "Contents" / "MacOS").mkdir(parents=True)
    exe = bundle / "Contents" / "MacOS" / "openNMR"
    exe.write_text("x")
    plan = uninstall.plan_uninstall("app", platform="darwin", exe=str(exe), remove_settings=True,
                                    pid=_dead_pid(), scripts_dir=str(tmp_path), log=str(tmp_path / "log"))
    assert not plan.manual
    assert _run(plan.argv).returncode == 0
    assert not bundle.exists() and not state.exists()


def _fake_python(tmp_path, exit_code):
    """A stand-in for ``python -m pip uninstall``: records its arguments."""
    record = tmp_path / "pip-args.txt"
    script = tmp_path / "fakepy.py"
    script.write_text(f"import sys\nopen({str(record)!r}, 'w').write(' '.join(sys.argv[1:]))\n"
                      f"sys.exit({exit_code})\n")
    return record, script


def _run_pip_helper(tmp_path, state, remove_settings, exit_code):
    record, script = _fake_python(tmp_path, exit_code)
    config = {"pid": _dead_pid(), "pip_argv": [sys.executable, str(script), "-m", "pip", "uninstall", "-y",
                                              "opennmr"],
              "remove_settings": remove_settings, "settings_dir": str(state) if remove_settings else "",
              "settle": 0, "wait": 30, "pip_timeout": 60, "log": str(tmp_path / "log")}
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.json").write_text(json.dumps(config))
    helper = work / "helper.py"
    helper.write_text(uninstall._PIP_HELPER)
    assert _run([sys.executable, str(helper), str(work / "config.json")]).returncode == 0
    return record, work


def test_pip_helper_uninstalls_then_removes_settings(state, tmp_path):
    record, work = _run_pip_helper(tmp_path, state, True, 0)
    assert "uninstall -y opennmr" in record.read_text()
    assert not state.exists()
    assert not work.exists()                        # the helper cleans up after itself


def test_pip_helper_keeps_settings_by_default(state, tmp_path):
    _run_pip_helper(tmp_path, state, False, 0)
    assert state.exists()


def test_pip_helper_failure_keeps_settings_and_says_why(state, tmp_path):
    _run_pip_helper(tmp_path, state, True, 1)
    assert state.exists()                           # nothing further removed after a failure
    assert "failed" in (tmp_path / "log").read_text()


# ---------------------------------------------------------------- entry points

def test_notebook_dry_run_removes_nothing(state, capsys):
    from opennmr.notebook import uninstall_opennmr
    plan = uninstall_opennmr()
    out = capsys.readouterr().out
    assert "confirm=True" in out or plan.manual
    assert state.exists()


def test_notebook_confirm_launches_the_helper(state, monkeypatch, capsys):
    launched = []
    monkeypatch.setattr(uninstall, "launch_uninstall", lambda plan, popen=None: launched.append(plan))
    plan = uninstall.plan_uninstall("pip")
    monkeypatch.setattr(uninstall, "plan_uninstall", lambda **kw: plan)
    uninstall.uninstall_opennmr(confirm=True)
    assert launched == ([] if plan.manual else [plan])


def test_cli_dry_run_and_decline(state, monkeypatch, capsys):
    monkeypatch.setattr(uninstall, "launch_uninstall", lambda plan, popen=None: pytest.fail("ran"))
    assert uninstall.main(["--dry-run"]) == 0
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    rc = uninstall.main([])
    assert rc in (0, 1)                             # 1 only if this Python must be done by hand
    assert state.exists()


def test_cli_yes_launches(state, monkeypatch, capsys):
    launched = []
    monkeypatch.setattr(uninstall, "launch_uninstall", lambda plan, popen=None: launched.append(plan))
    rc = uninstall.main(["--yes", "--remove-settings"])
    if rc == 0:
        assert launched and launched[0].remove_settings
