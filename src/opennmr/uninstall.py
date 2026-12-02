"""Uninstall openNMR from inside openNMR: Settings ▸ Updates ▸ Uninstall,
``python -m opennmr.uninstall`` in a terminal, or
:func:`opennmr.notebook.uninstall_opennmr` in a notebook.

Like :mod:`opennmr.update_install` (whose helpers it reuses) nothing here
needs Qt. A running program cannot delete itself, so the work is handed to
a small detached helper that waits for openNMR to quit first:

* Windows app: the Inno Setup uninstaller (``unins000.exe`` beside
  ``openNMR.exe``), silent. ``/REMOVESETTINGS=1`` makes it delete
  ``%USERPROFILE%\\.opennmr`` too (``packaging/windows/openNMR.iss``);
  run by hand it asks.
* macOS app: a shell script that moves ``openNMR.app`` to the Trash
  (deleting it if the Trash is not reachable).
* Linux AppImage: a shell script that deletes the AppImage file.
* pip, pip-from-git and source-folder installs: a Python helper that runs
  ``pip uninstall -y opennmr`` in the environment openNMR runs from. A
  source folder is only *unlinked*: the folder and its git history are
  never touched.

Settings, saved styles and calibrations (``~/.opennmr``) are **kept**
unless ``remove_settings`` is chosen -- reinstalling then picks up where
the user left off. Their data (spectra, ``.opennmr`` states, exported
figures) is never touched in either case. If anything fails, nothing
further is removed (in particular the settings), and the reason is in
``<temp>/opennmr-uninstall.log``.

TopSpin's toolbar button is a separate file inside TopSpin: remove it
*before* uninstalling with ``python -m opennmr.topspin.install --uninstall``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

from . import update, update_install
from .update_install import InstallError

#: Where the helpers write what they did (the settings folder may be the
#: very thing they delete, so it is not used).
LOG_NAME = "opennmr-uninstall.log"


def log_path() -> str:
    return os.path.join(tempfile.gettempdir(), LOG_NAME)


@dataclass
class UninstallPlan:
    """What an uninstall will do, shown to the user *before* anything is
    removed. ``argv`` is started detached by :func:`launch_uninstall`;
    ``manual`` means openNMR cannot remove itself here and ``message``
    says why and what to run instead (nothing is started)."""

    kind: str
    platform: str
    argv: list = field(default_factory=list)
    manual: bool = False
    message: str = ""
    command: str = ""                     # the same thing by hand
    removes: list = field(default_factory=list)
    keeps: list = field(default_factory=list)
    remove_settings: bool = False
    settings_dir: str = ""

    def describe(self) -> str:
        """Plain-language summary: what goes, what stays."""
        lines = ["This will remove:"] + [f"  - {item}" for item in self.removes]
        lines += ["", "This will NOT remove:"] + [f"  - {item}" for item in self.keeps]
        if self.manual:
            lines += ["", self.message]
        if self.command:
            lines += ["", f"By hand: {self.command}"]
        return "\n".join(lines)


# ============================================================
# Settings folder
# ============================================================

def settings_dir() -> str:
    """``~/.opennmr`` (or ``OPENNMR_STATE_DIR``): settings, saved plot
    styles, DFT calibrations, the update log."""
    return update_install.state_dir()


def _safe_settings_dir(path: str) -> str:
    """``path`` if deleting it as "settings" cannot take anything else
    with it, else ``""`` (an empty variable, a drive root or the home
    folder itself must never be deleted by a typo or a stray setting)."""
    if not path:
        return ""
    full = os.path.abspath(os.path.expanduser(path))
    home = os.path.abspath(os.path.expanduser("~"))
    if os.path.dirname(full) == full or os.path.normcase(full) == os.path.normcase(home):
        return ""
    return full


# ============================================================
# The helpers
# ============================================================

_LINUX_SCRIPT = """#!/bin/sh
# openNMR uninstall helper (Linux AppImage), started by the running app,
# which exits straight afterwards. Args: app pid, AppImage, log,
# remove settings (1/0), settings folder.
PID="$1"; TARGET="$2"; LOG="$3"; RMSET="$4"; SETDIR="$5"
exec >>"$LOG" 2>&1
echo "$(date) removing $TARGET"
n=0
while kill -0 "$PID" 2>/dev/null; do
  n=$((n+1))
  if [ "$n" -gt 240 ]; then echo "openNMR did not exit; nothing was removed"; exit 1; fi
  sleep 0.5
done
rm -f "$TARGET" || { echo "could not remove $TARGET"; exit 1; }
echo "removed $TARGET"
if [ "$RMSET" = "1" ] && [ -n "$SETDIR" ] && [ "$SETDIR" != "/" ] && [ "$SETDIR" != "$HOME" ]; then
  rm -rf "$SETDIR" && echo "removed settings $SETDIR"
fi
"""

_MACOS_SCRIPT = """#!/bin/sh
# openNMR uninstall helper (macOS), started by the running app, which exits
# straight afterwards. Args: app pid, app bundle, log, remove settings
# (1/0), settings folder.
PID="$1"; APP="$2"; LOG="$3"; RMSET="$4"; SETDIR="$5"
exec >>"$LOG" 2>&1
echo "$(date) removing $APP"
n=0
while kill -0 "$PID" 2>/dev/null; do
  n=$((n+1))
  if [ "$n" -gt 240 ]; then echo "openNMR did not exit; nothing was removed"; exit 1; fi
  sleep 0.5
done
# The Trash first, so the user can still get it back.
if osascript -e "tell application \\"Finder\\" to delete POSIX file \\"$APP\\"" >/dev/null 2>&1 \\
   && [ ! -e "$APP" ]; then
  echo "moved $APP to the Trash"
elif rm -rf "$APP" && [ ! -e "$APP" ]; then
  echo "deleted $APP"
else
  echo "could not remove $APP"; exit 1
fi
if [ "$RMSET" = "1" ] && [ -n "$SETDIR" ] && [ "$SETDIR" != "/" ] && [ "$SETDIR" != "$HOME" ]; then
  rm -rf "$SETDIR" && echo "removed settings $SETDIR"
fi
"""

_PIP_HELPER = r'''"""openNMR uninstall helper (pip): started by the running app, which quits.

Waits for openNMR to exit, runs ``pip uninstall -y opennmr`` in the same
Python, and only if that worked removes the settings folder (when asked).
Shows nothing; the outcome goes to a log. Standard library only.
Argument: the path of its JSON settings.
"""
import json
import os
import shutil
import subprocess
import sys
import time

CONFIG_PATH = sys.argv[1]
with open(CONFIG_PATH, encoding="utf-8") as handle:
    CFG = json.load(handle)
WINDOWS = os.name == "nt"
NO_WINDOW = 0x08000000 if WINDOWS else 0


def log(text):
    try:
        with open(CFG["log"], "a", encoding="utf-8") as handle:
            handle.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
    except OSError:
        pass


def alive(pid):
    if WINDOWS:
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # still running
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not zombie(pid)


def zombie(pid):
    try:
        with open("/proc/%d/stat" % int(pid), "rb") as handle:
            return handle.read().rsplit(b")", 1)[1].split()[0] == b"Z"
    except (OSError, IndexError):
        pass
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(int(pid))], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=10).stdout
        return out.strip().startswith(b"Z")
    except (OSError, subprocess.SubprocessError):
        return False


def wait_for_exit(pid, seconds):
    end = time.time() + seconds
    while alive(pid):
        if time.time() > end:
            return False
        time.sleep(0.25)
    time.sleep(CFG["settle"])  # Windows lets go of the files a moment later
    return True


def main():
    log("uninstalling openNMR; waiting for it to close")
    if not wait_for_exit(CFG["pid"], CFG["wait"]):
        log("openNMR did not close; nothing was removed")
        return
    try:
        done = subprocess.run(CFG["pip_argv"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace",
                              timeout=CFG["pip_timeout"], creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        log("pip could not be run: %r; nothing was removed" % (exc,))
        return
    tail = "\n".join((done.stdout or "").strip().splitlines()[-8:])
    if done.returncode != 0:
        log("pip uninstall failed (%s); settings were kept:\n%s" % (done.returncode, tail))
        return
    log("openNMR was uninstalled:\n" + tail)
    folder = CFG.get("settings_dir") or ""
    if CFG.get("remove_settings") and folder:
        shutil.rmtree(folder, ignore_errors=True)
        log("removed settings " + folder)


try:
    main()
except Exception as exc:  # never raise into the void; the log is the only witness
    log("unexpected error: %r" % (exc,))
finally:
    shutil.rmtree(os.path.dirname(CONFIG_PATH), ignore_errors=True)
'''


# ============================================================
# Planning
# ============================================================

def _keeps(remove_settings: bool, folder: str) -> list:
    shown = folder.replace(os.path.expanduser("~"), "~", 1) if folder else "~/.opennmr"
    keeps = ["your data: spectra, saved .opennmr states and exported figures"]
    if not remove_settings:
        keeps.append(f"your settings, plot styles and calibrations ({shown}): "
                     "a later reinstall picks them up again")
    return keeps


def _settings_item(remove_settings: bool, folder: str) -> list:
    if not remove_settings:
        return []
    shown = folder.replace(os.path.expanduser("~"), "~", 1) if folder else "~/.opennmr"
    return [f"your settings, plot styles and calibrations ({shown})"]


def windows_uninstaller(exe: str) -> str:
    """The Inno Setup uninstaller beside ``exe`` (``unins000.exe``), or
    ``""`` when there is none (a portable copy)."""
    found = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(exe)), "unins*.exe")))
    return found[0] if found else ""


def plan_uninstall(kind: str | None = None, *, remove_settings: bool = False,
                   platform: str | None = None, exe: str | None = None, environ=None,
                   pid: int | None = None, scripts_dir: str | None = None,
                   python: str | None = None, log: str | None = None,
                   settle: float = 1.5, wait: float = 600.0,
                   pip_timeout: float = 1800.0) -> UninstallPlan:
    """What uninstalling this copy would do, and the detached helper that
    does it (arguments after ``remove_settings`` are for tests). Nothing
    is removed or started here: :func:`launch_uninstall` does that."""
    kind = kind or update.install_kind()
    platform = platform or update.current_platform()
    exe = exe or sys.executable
    environ = os.environ if environ is None else environ
    pid = os.getpid() if pid is None else int(pid)
    log = log or log_path()
    folder = _safe_settings_dir(settings_dir())
    remove_settings = bool(remove_settings and folder)
    plan = UninstallPlan(kind=kind, platform=platform, remove_settings=remove_settings,
                         settings_dir=folder if remove_settings else "",
                         keeps=_keeps(remove_settings, folder))

    if kind == "app":
        return _plan_app(plan, platform, exe, environ, pid, scripts_dir, log, folder)

    command = "pip uninstall opennmr"
    where = {"source": "openNMR's link to its source folder (the folder itself, and its git "
                       "history, stay where they are)",
             "git": "the openNMR package installed with pip from GitHub",
             "pip": "the openNMR package installed with pip"}.get(kind, "the openNMR package")
    plan.removes = [where] + _settings_item(remove_settings, folder)
    plan.command = command
    blocker = update_install.upgrade_blocker("pip", python)
    if blocker:
        plan.manual = True
        plan.message = f"openNMR cannot remove itself: {blocker} Run this in a terminal instead."
        return plan
    console, windowless = update_install._python_pair(python)
    work = tempfile.mkdtemp(prefix="opennmr-uninstall-", dir=scripts_dir)
    config = {"pid": pid, "pip_argv": [console, "-m", "pip", "uninstall", "-y", "opennmr"],
              "remove_settings": remove_settings, "settings_dir": plan.settings_dir,
              "settle": settle, "wait": wait, "pip_timeout": pip_timeout, "log": log}
    config_path = os.path.join(work, "config.json")
    helper_path = os.path.join(work, "uninstall_helper.py")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    with open(helper_path, "w", encoding="utf-8") as handle:
        handle.write(_PIP_HELPER)
    plan.argv = [windowless, helper_path, config_path]
    return plan


def _plan_app(plan, platform, exe, environ, pid, scripts_dir, log, folder) -> UninstallPlan:
    flag = "1" if plan.remove_settings else "0"
    extra = _settings_item(plan.remove_settings, folder)

    if platform == "windows":
        uninstaller = windows_uninstaller(exe)
        plan.removes = [f"the openNMR program ({os.path.dirname(os.path.abspath(exe))}) and its "
                        "Start-menu and desktop shortcuts"] + extra
        plan.command = "Settings > Apps > Installed apps > openNMR > Uninstall"
        if not uninstaller:
            plan.manual = True
            plan.message = ("This copy has no uninstaller beside it (a portable copy?). Delete its "
                            "folder, or use Settings > Apps if it was installed with the setup program.")
            return plan
        plan.argv = [uninstaller, "/SILENT", "/NORESTART"]
        if plan.remove_settings:
            plan.argv.append("/REMOVESETTINGS=1")
        return plan

    if platform == "darwin":
        bundle = update_install.app_bundle_path(exe)
        plan.removes = [f"the openNMR app ({bundle or 'openNMR.app'}), moved to the Trash"] + extra
        plan.command = "drag openNMR.app from Applications to the Trash"
        if not bundle:
            plan.manual = True
            plan.message = "This copy is not running from an app bundle; drag it to the Trash yourself."
            return plan
        if not os.access(os.path.dirname(bundle), os.W_OK):
            plan.manual = True
            plan.message = (f"openNMR cannot remove itself from {os.path.dirname(bundle)} "
                            "(no permission). Drag it to the Trash yourself.")
            return plan
        script = update_install._write_script(_MACOS_SCRIPT, "uninstall-macos.sh", scripts_dir)
        plan.argv = ["/bin/sh", script, str(pid), bundle, log, flag, plan.settings_dir]
        return plan

    target = environ.get("APPIMAGE")
    plan.removes = [f"the openNMR AppImage ({target or 'openNMR.AppImage'})"] + extra
    plan.command = "delete the openNMR AppImage file"
    if not target or not os.path.isfile(target):
        plan.manual = True
        plan.message = "This copy is not running from an AppImage; delete the file you started it from."
        return plan
    if not os.access(os.path.dirname(target) or ".", os.W_OK):
        plan.manual = True
        plan.message = f"openNMR cannot remove {target} (no permission); delete it yourself."
        return plan
    script = update_install._write_script(_LINUX_SCRIPT, "uninstall-linux.sh", scripts_dir)
    plan.argv = ["/bin/sh", script, str(pid), target, log, flag, plan.settings_dir]
    return plan


# ============================================================
# Running
# ============================================================

def launch_uninstall(plan: UninstallPlan, popen=subprocess.Popen):
    """Start the helper of :func:`plan_uninstall` detached, so it outlives
    this process. The caller then quits openNMR. Raises
    :class:`~opennmr.update_install.InstallError` when it cannot be
    started (nothing has happened; openNMR stays open)."""
    if plan.manual or not plan.argv:
        raise InstallError(plan.message or "openNMR has to be uninstalled by hand.")
    if sys.platform.startswith("win"):
        attempts = [{"creationflags": update_install._DETACHED | update_install._NEW_GROUP
                     | update_install._BREAKAWAY},
                    {"creationflags": update_install._DETACHED | update_install._NEW_GROUP}]
    else:
        attempts = [{"start_new_session": True}]
    failure = None
    for kwargs in attempts:
        try:
            return popen(plan.argv, env=update_install.clean_env(), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         close_fds=True, **kwargs)
        except OSError as exc:
            failure = exc
    raise InstallError(f"Could not start the uninstaller ({failure}).") from failure


def discard_plan(plan: UninstallPlan) -> None:
    """Remove the helper files of a plan that will not be run (a dry run,
    or the user said no)."""
    import shutil
    if plan.argv and len(plan.argv) > 1:
        folder = os.path.dirname(plan.argv[1])
        if os.path.basename(folder).startswith("opennmr-"):
            shutil.rmtree(folder, ignore_errors=True)


def uninstall_opennmr(remove_settings: bool = False, confirm: bool = False) -> UninstallPlan:
    """Notebook entry point. Prints what would be removed and returns the
    plan; with ``confirm=True`` it also starts the uninstall, which
    happens once this Python process (the notebook kernel) has shut down.
    Settings (``~/.opennmr``) are kept unless ``remove_settings=True``."""
    plan = plan_uninstall(remove_settings=remove_settings)
    print(plan.describe())
    if not confirm or plan.manual:
        discard_plan(plan)
        if not plan.manual:
            print("\nNothing was removed. Call uninstall_opennmr(confirm=True) to go ahead.")
        return plan
    launch_uninstall(plan)
    print(f"\nopenNMR is removed once this Python process has shut down (details: {log_path()}).")
    return plan


def main(argv: list[str] | None = None) -> int:
    """``python -m opennmr.uninstall`` -- shows the plan and asks, then
    uninstalls once this command has finished."""
    parser = argparse.ArgumentParser(
        prog="python -m opennmr.uninstall", description="Uninstall openNMR.")
    parser.add_argument("--remove-settings", action="store_true",
                        help="also delete ~/.opennmr (settings, plot styles, calibrations)")
    parser.add_argument("--dry-run", action="store_true", help="only show what would be removed")
    parser.add_argument("-y", "--yes", action="store_true", help="do not ask first")
    args = parser.parse_args(argv)

    plan = plan_uninstall(remove_settings=args.remove_settings)
    print(plan.describe())
    if args.dry_run:
        discard_plan(plan)
        return 0
    if plan.manual:
        return 1
    if not args.yes and input("\nUninstall openNMR now? (yes/no) ").strip().lower() not in ("y", "yes"):
        discard_plan(plan)
        print("Nothing was removed.")
        return 0
    try:
        launch_uninstall(plan)
    except InstallError as exc:
        print(exc)
        return 1
    print(f"\nopenNMR is removed as soon as this command ends (details: {log_path()}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
