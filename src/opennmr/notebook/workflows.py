"""
Custom workflows: a named, editable list of steps applied to any number of
spectra -- the GUI's Workflows panel and a notebook run the same code.

A workflow is an ordered list of :class:`Step` objects. A step is one thing a
user would otherwise do by hand: add line broadening, zero-fill, phase,
baseline-correct, take the *n*-th slice of a pseudo-2D, fit peaks or
solid-state sites, integrate regions, fit a curve to the integrals of a
series, or -- once every spectrum has been run -- fit the integrals or fitted
areas *across* the spectra to a relaxation, kinetic or custom model.

    from opennmr.notebook import workflows as wf

    flow = wf.Workflow("LB, zero-fill, fit")
    flow.add_step("line_broadening", lb_hz=5.0)
    flow.add_step("zero_fill", points=65536)
    flow.add_step("fit_peaks", peaks="pseudo_voigt shift=-3.2 fwhm=0.8 eta=0.5")
    flow.save_to_library()                     # ~/.opennmr/workflows/LB, zero-fill, fit.json

    batch = wf.run_many(flow, [spectrum_a, spectrum_b, spectrum_c])
    print(batch.log_text())                    # what was done to each, and how
    batch.table("peaks")                       # one table, a row per peak per spectrum
    batch.to_csv("peaks", "peaks.csv")

Editing: :meth:`Workflow.add_step`, :meth:`~Workflow.remove_step`,
:meth:`~Workflow.move_step`, :meth:`~Workflow.edit_step`,
:meth:`~Workflow.set_enabled`; deleting a saved workflow: :func:`delete_workflow`.

**How processing steps work.** Processing steps (line broadening, window,
zero-fill, truncation, phase, baseline) edit a *recipe* -- the same settings
the GUI keeps for a spectrum (``live_window``, ``live_lb``, ``live_zero_fill``,
``phase0``, ``baseline_method`` ...). The spectrum is rebuilt from its raw FID
through the vendor reader, exactly as reopening it with those settings would
(:func:`recipe_to_read_kwargs`), only when a later step needs the result. So a
workflow gives the numbers the Process tab gives, not a second implementation
of them. Baseline correction is a per-row fit on the finished spectrum, applied
as the GUI applies it. A spectrum with no raw FID (processed-only data, a
simulation) cannot have FID steps applied; the step says so and the run for
that spectrum stops there -- nothing is silently skipped.

**Slices.** ``extract_slice`` takes row *n* (1-based; negative counts from the
end) of a pseudo-2D after the recipe is applied. Baseline correction and the
other processing steps are per-row, so processing then taking a row equals
taking the row then processing it; the engine does the cheaper order.

Every step writes a plain-language line to the run's log; the whole workflow is
stored with the results so the answer can be reproduced.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import datetime as _dt
import io as _stdio
import json
import os
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.spectrum import NMRSpectrum

__all__ = [
    "Workflow", "Step", "Param", "expand_k", "StepType", "WorkflowContext", "WorkflowResult", "BatchResult",
    "WorkflowError", "StepError", "STEP_TYPES", "STEP_GROUPS", "step_type", "describe_step_types",
    "run_workflow", "run_many", "recipe_to_read_kwargs", "parse_regions", "format_regions",
    "parse_peaks", "format_peaks", "parse_numbers", "library_dir", "list_workflows", "save_workflow",
    "load_workflow", "delete_workflow", "rename_workflow", "TEMPLATES", "template_names",
    "workflow_from_template", "FORMAT_VERSION",
]

FORMAT_VERSION = 1

#: Order in which step groups are listed (menus, ``describe_step_types``).
STEP_GROUPS = ("Processing", "Slice", "Single spectrum analysis", "Pseudo-2D series analysis",
               "Across spectra")


class WorkflowError(Exception):
    """A workflow cannot be built, saved or loaded as asked."""


class StepError(WorkflowError):
    """One step could not be carried out on one spectrum (the message says why)."""


# ============================================================
# Parameters and step types
# ============================================================

_K_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?|[.,]\d+)\s*[kK]\s*$")


def expand_k(text) -> int | None:
    """``"2k"`` -> 2048, ``"16k"`` -> 16384: the power of two nearest ``number x 1000`` on a
    logarithmic scale (``3k`` gives 4096), as in the Process tab's whole-number boxes. ``None`` if
    ``text`` is not a number followed by ``k``."""
    match = _K_RE.match(str(text))
    if not match:
        return None
    thousands = float(match.group(1).replace(",", "."))
    if thousands <= 0:
        return None
    import math
    return 1 << max(0, int(round(math.log2(thousands * 1000.0))))


@dataclass
class Param:
    """One editable setting of a step. ``kind`` is what a form needs to know:
    ``float``, ``int``, ``bool``, ``choice`` (``choices`` = ``[(value, label)]``),
    ``text`` (one line), ``regions`` ("4.5-5.5; 10-12"), ``peaks`` (one peak per line)
    or ``json`` (a multi-line JSON document)."""

    name: str
    label: str
    kind: str
    default: Any = None
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""
    help: str = ""

    def coerce(self, value):
        """``value`` as this setting's type, or raise :class:`WorkflowError`."""
        try:
            if self.kind == "float":
                out = float(value)
                if not np.isfinite(out):
                    raise ValueError("not a finite number")
            elif self.kind == "int":
                shorthand = expand_k(value) if isinstance(value, str) else None
                out = shorthand if shorthand is not None else int(round(float(value)))
            elif self.kind == "bool":
                if isinstance(value, str):
                    out = value.strip().lower() in ("1", "true", "yes", "on")
                else:
                    out = bool(value)
            elif self.kind == "choice":
                keys = [c[0] for c in self.choices]
                if value not in keys:
                    raise ValueError(f"must be one of {keys}")
                out = value
            elif self.kind in ("text", "regions", "peaks", "json"):
                out = value if isinstance(value, (list, dict)) else ("" if value is None else str(value))
            else:
                out = value
        except (TypeError, ValueError) as exc:
            raise WorkflowError(f"{self.label}: {exc}") from None
        if self.kind in ("float", "int"):
            if self.minimum is not None and out < self.minimum:
                raise WorkflowError(f"{self.label}: {out:g} is below the minimum {self.minimum:g}.")
            if self.maximum is not None and out > self.maximum:
                raise WorkflowError(f"{self.label}: {out:g} is above the maximum {self.maximum:g}.")
        return out


@dataclass
class StepType:
    key: str
    label: str
    group: str
    summary: str
    params: tuple
    run: Callable
    describe: Callable
    batch: bool = False          # run once, after every spectrum (the "across spectra" group)

    def param(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise WorkflowError(f"{self.label} has no setting {name!r}; its settings are "
                            f"{[p.name for p in self.params]}.")

    def defaults(self) -> dict:
        return {p.name: copy.deepcopy(p.default) for p in self.params}


#: key -> :class:`StepType`, in registration order.
STEP_TYPES: dict[str, StepType] = {}


def step_type(key, label, group, summary, params, describe, batch=False):
    """Register a step type (decorator on its ``run(ctx, params)`` function)."""
    def decorate(func):
        STEP_TYPES[key] = StepType(key=key, label=label, group=group, summary=summary,
                                   params=tuple(params), run=func, describe=describe, batch=batch)
        return func
    return decorate


def describe_step_types() -> list[dict]:
    """Every step type as ``{"key", "label", "group", "summary", "settings": [...]}`` -- what
    a menu or a notebook ``help`` needs."""
    out = []
    for group in STEP_GROUPS:
        for t in STEP_TYPES.values():
            if t.group == group:
                out.append({"key": t.key, "label": t.label, "group": t.group, "summary": t.summary,
                            "batch": t.batch,
                            "settings": [{"name": p.name, "label": p.label, "kind": p.kind,
                                          "default": p.default, "unit": p.unit, "help": p.help}
                                         for p in t.params]})
    return out


# ============================================================
# Text forms of regions, numbers and peaks
# ============================================================

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_REGION = re.compile(rf"^\s*({_NUM})\s*(?:to|\.\.|,|:|–|—|-)\s*({_NUM})\s*$", re.IGNORECASE)


def parse_regions(value) -> list[tuple[float, float]]:
    """``"4.5-5.5; -10 to -5"`` (also newline separated, or a list of pairs) ->
    ``[(4.5, 5.5), (-10.0, -5.0)]``, each as (low, high). ``""`` -> ``[]``."""
    if value is None or value == "":
        return []
    out = []
    if isinstance(value, (list, tuple)):
        for pair in value:
            if len(pair) != 2:
                raise WorkflowError(f"A region needs two numbers, not {pair!r}.")
            lo, hi = sorted(float(v) for v in pair)
            out.append((lo, hi))
        return out
    for part in re.split(r"[;\n]+", str(value)):
        if not part.strip():
            continue
        m = _REGION.match(part)
        if not m:
            raise WorkflowError(f"Cannot read the region {part.strip()!r}; write it like "
                                "'4.5-5.5' or '-10 to -5', separating regions with ';'.")
        lo, hi = sorted((float(m.group(1)), float(m.group(2))))
        out.append((lo, hi))
    return out


def format_regions(regions) -> str:
    """The inverse of :func:`parse_regions`."""
    return "; ".join(f"{lo:g} to {hi:g}" for lo, hi in parse_regions(regions))


def parse_numbers(value) -> list[float]:
    """``"0.01, 0.1  1"`` (commas, semicolons, spaces or newlines) -> floats."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(v) for v in value]
    try:
        return [float(v) for v in re.split(r"[,;\s]+", str(value).strip()) if v]
    except ValueError as exc:
        raise WorkflowError(f"Cannot read the numbers {value!r}: {exc}") from None


_PEAK_TYPES = ("gaussian", "lorentzian", "pseudo_voigt")
_PEAK_ALIASES = {"g": "gaussian", "gauss": "gaussian", "l": "lorentzian", "lorentz": "lorentzian",
                 "pv": "pseudo_voigt", "voigt": "pseudo_voigt", "pseudovoigt": "pseudo_voigt",
                 "pseudo-voigt": "pseudo_voigt"}


def parse_peaks(value) -> list[dict]:
    """Peak definitions for :func:`opennmr.notebook.fitting.fit_spectrum` from one line per
    peak::

        pseudo_voigt shift=-3.2 fwhm=0.8 A=1.0 eta=0.5 fix=eta
        gaussian shift=10 fwhm=1.2 shift_range=9:11

    ``type`` is ``gaussian``, ``lorentzian`` or ``pseudo_voigt`` (``g``, ``l`` and ``pv``
    also work); ``A`` is the starting amplitude (otherwise read from the data); ``fix=`` lists
    parameters held fixed (``shift``, ``fwhm``, ``A``, ``eta``); ``<name>_range=lo:hi``
    bounds a parameter. A list of dicts is returned as a copy."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        defs = [dict(p) for p in value]
    else:
        defs = []
        for n, line in enumerate(str(value).splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            tokens = line.replace(",", " ").split()
            kind = tokens[0].lower()
            kind = _PEAK_ALIASES.get(kind, kind)
            if kind not in _PEAK_TYPES:
                raise WorkflowError(f"Peak line {n}: the first word must be one of {_PEAK_TYPES}, "
                                    f"not {tokens[0]!r}.")
            peak: dict = {"type": kind}
            for token in tokens[1:]:
                if "=" not in token:
                    raise WorkflowError(f"Peak line {n}: {token!r} should be name=value.")
                name, _, text = token.partition("=")
                name = name.strip()
                lname = name.lower()
                try:
                    if lname == "fix":
                        names = [f.strip() for f in re.split(r"[|+/]", text) if f.strip()]
                        peak["fixed"] = {("A" if f.lower() in ("a", "amplitude") else f): True
                                         for f in names}
                    elif lname.endswith("_range"):
                        lo, _, hi = text.partition(":")
                        base = lname[:-6]
                        base = "A" if base in ("a", "amplitude") else base
                        peak.setdefault("bounds", {})[base] = (float(lo), float(hi))
                    elif lname in ("a", "a_init", "amplitude"):
                        peak["A_init"] = float(text)
                    elif lname in ("shift", "fwhm", "eta"):
                        peak[lname] = float(text)
                    elif lname == "label":
                        peak["label"] = text
                    else:
                        raise WorkflowError(f"Peak line {n}: unknown setting {name!r} (use shift, "
                                            "fwhm, A, eta, fix, <name>_range or label).")
                except ValueError:
                    raise WorkflowError(f"Peak line {n}: cannot read the number in {token!r}.") from None
            defs.append(peak)
    for k, peak in enumerate(defs, 1):
        if peak.get("type") not in _PEAK_TYPES:
            raise WorkflowError(f"Peak {k}: type must be one of {_PEAK_TYPES}.")
        for need in ("shift", "fwhm"):
            if need not in peak:
                raise WorkflowError(f"Peak {k}: needs {need}=<number>.")
        if not peak["fwhm"] > 0:
            raise WorkflowError(f"Peak {k}: fwhm must be positive.")
    return defs


def format_peaks(peaks) -> str:
    """The inverse of :func:`parse_peaks` (for what the line form can express)."""
    lines = []
    for p in parse_peaks(peaks):
        bits = [p["type"], f"shift={p['shift']:g}", f"fwhm={p['fwhm']:g}"]
        if "A_init" in p:
            bits.append(f"A={p['A_init']:g}")
        if p["type"] == "pseudo_voigt" and "eta" in p:
            bits.append(f"eta={p['eta']:g}")
        fixed = [k for k, v in (p.get("fixed") or {}).items() if v] if isinstance(p.get("fixed"), dict) \
            else list(p.get("fixed") or [])
        if fixed:
            bits.append("fix=" + "|".join(fixed))
        for name, (lo, hi) in (p.get("bounds") or {}).items():
            bits.append(f"{name}_range={lo:g}:{hi:g}")
        if p.get("label"):
            bits.append(f"label={p['label']}")
        lines.append(" ".join(bits))
    return "\n".join(lines)


# ============================================================
# Step and workflow
# ============================================================

@dataclass
class Step:
    """One step of a workflow: a ``kind`` (a key of :data:`STEP_TYPES`), its settings, and
    whether it is on."""

    kind: str
    params: dict = field(default_factory=dict)
    enabled: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        # Settings not given take their defaults, and given ones are checked, so a step built
        # by hand is as complete as one loaded from a file.
        if self.kind in STEP_TYPES:
            self.params = _coerce_params(self.kind, dict(self.params or {}))

    @property
    def type(self) -> StepType:
        try:
            return STEP_TYPES[self.kind]
        except KeyError:
            raise WorkflowError(f"Unknown step {self.kind!r}; the steps are {list(STEP_TYPES)}.") from None

    def describe(self) -> str:
        """The step as one plain sentence (what the log and the step list show)."""
        return self.label or self.type.describe(self.params)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": copy.deepcopy(self.params), "enabled": self.enabled,
                "label": self.label}

    @classmethod
    def from_dict(cls, data: dict) -> "Step":
        kind = data.get("kind")
        if kind not in STEP_TYPES:
            raise WorkflowError(f"Unknown step {kind!r}; the steps are {list(STEP_TYPES)}.")
        st = STEP_TYPES[kind]
        params = st.defaults()
        for name, value in (data.get("params") or {}).items():
            params[name] = st.param(name).coerce(value)
        return cls(kind=kind, params=params, enabled=bool(data.get("enabled", True)),
                   label=str(data.get("label") or ""))


def _coerce_params(kind: str, given: dict, base: dict | None = None) -> dict:
    if kind not in STEP_TYPES:
        raise WorkflowError(f"Unknown step {kind!r}; the steps are {list(STEP_TYPES)}.")
    st = STEP_TYPES[kind]
    params = dict(base) if base is not None else st.defaults()
    for name, value in given.items():
        params[name] = st.param(name).coerce(value)
    return params


@dataclass
class Workflow:
    """A named list of steps. See the module docstring."""

    name: str = "Workflow"
    steps: list = field(default_factory=list)
    description: str = ""

    # ---- editing ------------------------------------------------------------

    def add_step(self, kind: str, index: int | None = None, **params) -> Step:
        """Add a step (at the end, or at ``index``) with ``params`` over its defaults."""
        step = Step(kind=kind, params=_coerce_params(kind, params))
        if index is None or index >= len(self.steps):
            self.steps.append(step)
        else:
            self.steps.insert(max(index, 0), step)
        return step

    def remove_step(self, index: int) -> Step:
        self._check(index)
        return self.steps.pop(index)

    def move_step(self, index: int, to: int) -> None:
        """Move the step at ``index`` so it ends up at position ``to``."""
        self._check(index)
        if not 0 <= to < len(self.steps):
            raise WorkflowError(f"Position {to} is outside the {len(self.steps)} steps.")
        self.steps.insert(to, self.steps.pop(index))

    def edit_step(self, index: int, **params) -> Step:
        """Change settings of the step at ``index`` (the others keep their values)."""
        self._check(index)
        step = self.steps[index]
        step.params = _coerce_params(step.kind, params, base=step.params)
        return step

    def set_enabled(self, index: int, enabled: bool) -> None:
        self._check(index)
        self.steps[index].enabled = bool(enabled)

    def duplicate_step(self, index: int) -> Step:
        self._check(index)
        copy_ = Step.from_dict(self.steps[index].to_dict())
        self.steps.insert(index + 1, copy_)
        return copy_

    def copy(self, name: str | None = None) -> "Workflow":
        out = Workflow.from_dict(self.to_dict())
        if name:
            out.name = name
        return out

    def _check(self, index: int) -> None:
        if not 0 <= index < len(self.steps):
            raise WorkflowError(f"There is no step {index + 1}: the workflow has {len(self.steps)}.")

    # ---- checks -------------------------------------------------------------

    def problems(self) -> list[str]:
        """Plain sentences naming anything in the step order that cannot work (``[]`` if fine)."""
        out = []
        state = {"extracted": False, "analysis_1d": False}
        for n, step in enumerate(self.steps, 1):
            if not step.enabled:
                continue
            kind = step.kind
            if kind == "extract_slice":
                state["extracted"] = True
            elif kind in ("integrate_series", "fit_peaks_series") and state["extracted"]:
                out.append(f"Step {n} ({step.type.label}) works on a whole series, but a slice was "
                           "already extracted before it.")
            elif kind in ("fit_curve",) and not any(
                    s.enabled and s.kind in ("integrate_series", "fit_peaks_series")
                    for s in self.steps[:n - 1]):
                out.append(f"Step {n} (Fit curve) needs 'Integrate series' or 'Fit peaks in series' "
                           "before it.")
            elif kind == "autophase" and any(
                    t.enabled and t.kind in ("line_broadening", "window", "zero_fill", "truncate", "align_echo")
                    for t in self.steps[n:]):
                out.append(f"Step {n} (Autophase) is found on the spectrum as processed so far, but a later "
                           "step changes the FID again. Put Autophase after the other processing steps.")
            elif kind == "fit_across" and not any(
                    s.enabled and s.kind in ("integrate", "fit_peaks", "fit_combined")
                    for s in self.steps[:n - 1]):
                out.append(f"Step {n} (Fit across spectra) needs 'Integrate', 'Fit peaks' or "
                           "'Fit solid-state sites' before it.")
        return out

    # ---- saving -------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"opennmr_workflow": FORMAT_VERSION, "name": self.name, "description": self.description,
                "steps": [s.to_dict() for s in self.steps]}

    @classmethod
    def from_dict(cls, data: dict) -> "Workflow":
        if not isinstance(data, dict) or "steps" not in data:
            raise WorkflowError("This is not an openNMR workflow file.")
        if int(data.get("opennmr_workflow", 1)) > FORMAT_VERSION:
            raise WorkflowError("This workflow was saved by a newer openNMR; update openNMR to open it.")
        return cls(name=str(data.get("name") or "Workflow"),
                   steps=[Step.from_dict(s) for s in data["steps"]],
                   description=str(data.get("description") or ""))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def save(self, path) -> str:
        """Write to a ``.json`` file."""
        path = os.path.expanduser(str(path))
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())
        return path

    @classmethod
    def load(cls, path) -> "Workflow":
        try:
            with open(os.path.expanduser(str(path)), encoding="utf-8") as handle:
                return cls.from_dict(json.load(handle))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"Cannot read the workflow file: {exc}") from None

    def save_to_library(self, overwrite: bool = True) -> str:
        return save_workflow(self, overwrite=overwrite)

    def describe(self) -> str:
        """The workflow as a numbered list."""
        lines = [f"Workflow: {self.name}"]
        if self.description:
            lines.append(self.description)
        for n, step in enumerate(self.steps, 1):
            lines.append(f"  {n}. {step.describe()}" + ("" if step.enabled else "   [off]"))
        return "\n".join(lines)

    # ---- running ------------------------------------------------------------

    def run(self, spectrum, **kwargs) -> "WorkflowResult":
        """:func:`run_workflow` on one spectrum."""
        return run_workflow(self, spectrum, **kwargs)

    def run_many(self, spectra, **kwargs) -> "BatchResult":
        """:func:`run_many` on several spectra."""
        return run_many(self, spectra, **kwargs)


# ============================================================
# The processing recipe
# ============================================================

#: Recipe key -> the reader keyword it becomes (the GUI's own table,
#: ``MainWindow._SAVED_TO_READER_KEYS``; a test pins the two together).
_RECIPE_TO_READER = {
    "live_zero_fill": "zero_fill",
    "live_zero_fill_f1": "zero_fill_f1",
    "live_truncate_f1": "truncate_f1",
    "live_truncate": "truncate",
    "live_fid_shift": "fid_shift",
    "live_align_echo": "align_echo",
    "live_echo_offset": "echo_offset",
    "live_linear_predict_points": "linear_predict_points",
    "live_linear_predict_order": "linear_predict_order",
    "live_linear_predict_direction": "linear_predict_direction",
    "phase0": "phase0",
    "phase1": "phase1",
}

_WINDOW_KEYS = ("live_window", "live_lb", "live_gb", "live_ssb", "live_window_f1", "live_lb_f1",
                "live_ssb_f1")

_BASELINE_KEYS = ("baseline_correct", "baseline_method", "baseline_degree", "baseline_smoothing",
                  "baseline_lam", "baseline_harmonics", "baseline_period", "baseline_points",
                  "baseline_manual_regions")

#: Every setting a workflow's processing steps read or write.
RECIPE_KEYS = (tuple(_RECIPE_TO_READER) + _WINDOW_KEYS + _BASELINE_KEYS
                + ("live_zero_fill_choice", "drift_correction"))

#: State a rebuild from the raw FID would lose and workflows do not re-create.
_NOT_REPRODUCED = {
    "phase0_f1": "an indirect-dimension phase",
    "phase1_f1": "an indirect-dimension phase",
}

#: Methods of baseline correction a workflow can apply.
BASELINE_METHODS = ("linear", "polynomial", "sinusoidal", "spline", "spline_auto", "whittaker")

#: Recipe keys that need the FID (everything but the baseline).
_FID_RECIPE_KEYS = frozenset(_RECIPE_TO_READER) | set(_WINDOW_KEYS) | {"live_zero_fill_choice"}


def recipe_to_read_kwargs(recipe: dict) -> dict:
    """Reader keyword arguments equivalent to ``recipe`` (the direct dimension; the indirect
    one too if the recipe has it) -- the translation the GUI makes when it reopens a spectrum
    with its saved processing (``MainWindow._saved_processing_read_kwargs``)."""
    saved = recipe
    kwargs: dict = {}
    for key, reader_key in _RECIPE_TO_READER.items():
        if key in saved and saved[key] is not None:
            kwargs[reader_key] = saved[key]
    key = saved.get("live_window", "__recorded__")
    if key == "none":
        kwargs["window"], kwargs["window_kwargs"] = "exponential", {"lb": 0.0}
    elif key == "exponential":
        kwargs["window"], kwargs["window_kwargs"] = "exponential", {"lb": saved.get("live_lb", 0.0)}
    elif key == "gaussian":
        kwargs["window"] = "gaussian"
        kwargs["window_kwargs"] = {"lb": saved.get("live_lb", 0.0), "gb": saved.get("live_gb", 0.0)}
    elif key in ("sine", "qsine"):
        kwargs["window"], kwargs["window_kwargs"] = key, {"ssb": saved.get("live_ssb", 0.0)}
    elif key not in (None, "__recorded__"):
        kwargs["window"], kwargs["window_kwargs"] = key, {}
    key_f1 = saved.get("live_window_f1")
    if key_f1 == "exponential":
        kwargs["window_f1"] = "exponential"
        kwargs["window_kwargs_f1"] = {"lb": saved.get("live_lb_f1", 0.0)}
    elif key_f1 == "gaussian":
        kwargs["window_f1"] = "gaussian"
        kwargs["window_kwargs_f1"] = {"lb": saved.get("live_lb_f1", 0.0), "gb": 0.0}
    elif key_f1 in ("sine", "qsine"):
        kwargs["window_f1"] = key_f1
        kwargs["window_kwargs_f1"] = {"ssb": saved.get("live_ssb_f1", 0.0)}
    elif key_f1 not in (None, "none", "__recorded__"):
        kwargs["window_f1"], kwargs["window_kwargs_f1"] = key_f1, {}
    drift = saved.get("drift_correction")
    if isinstance(drift, dict) and "start_hz" in drift:
        kwargs["drift_correction"] = {k: drift[k] for k in ("start_hz", "end_hz", "endpoint", "shifts_hz")
                                      if drift.get(k) is not None}
    if ("phase0" in kwargs or "phase1" in kwargs) and saved.get("live_align_echo"):
        kwargs["autophase"] = False
    return kwargs


def baseline_kwargs(recipe: dict) -> dict:
    """``processing.ft.compute_baseline`` arguments for ``recipe``'s baseline settings (the
    GUI's ``MainWindow._baseline_kwargs`` for the methods a workflow offers)."""
    method = recipe.get("baseline_method", "linear")
    if method not in BASELINE_METHODS:
        raise StepError(f"Baseline method {method!r} cannot be used in a workflow; use one of "
                        f"{', '.join(BASELINE_METHODS)}.")
    kwargs = {
        "method": method,
        "smoothing": recipe.get("baseline_smoothing"),
        "degree": recipe.get("baseline_degree", 2),
        "lam": recipe.get("baseline_lam"),
        "n_harmonics": recipe.get("baseline_harmonics", 1),
        "period": recipe.get("baseline_period"),
    }
    if method == "spline_auto":
        kwargs["n_points"] = recipe.get("baseline_points")
    if method in ("linear", "polynomial", "sinusoidal"):
        regions = recipe.get("baseline_manual_regions") or None
        if regions:
            kwargs["baseline_regions"] = [tuple(r) for r in regions]
    return kwargs


def base_recipe(spectrum: NMRSpectrum) -> dict:
    """The processing settings ``spectrum`` already carries (what the GUI keeps in
    ``metadata.raw``) -- the starting point every processing step edits."""
    raw = spectrum.metadata.raw or {}
    return {k: copy.deepcopy(raw[k]) for k in RECIPE_KEYS if k in raw and raw[k] is not None}


# ============================================================
# Context: what a step sees
# ============================================================

def _clone(spectrum: NMRSpectrum) -> NMRSpectrum:
    """A copy whose arrays and ``metadata.raw`` can be changed without touching ``spectrum``."""
    return dataclasses.replace(
        spectrum, data=np.array(spectrum.data, copy=True),
        data_imag=None if spectrum.data_imag is None else np.array(spectrum.data_imag, copy=True),
        axes=[dataclasses.replace(a) for a in spectrum.axes],
        metadata=dataclasses.replace(spectrum.metadata, raw=dict(spectrum.metadata.raw or {})))


class WorkflowContext:
    """The state of one workflow run on one spectrum.

    ``recipe`` is the processing settings in force (starting from what the spectrum already
    carries); ``tables`` collects named result tables (a list of row dicts each); ``fits`` holds
    the full fit results; ``log`` is the plain-language record. A step calls :meth:`current` to
    get the spectrum with every earlier processing step applied.
    """

    def __init__(self, spectrum, label="", load_kwargs=None, materialiser=None):
        self.original = spectrum
        self.label = label or _label_of(spectrum)
        self.load_kwargs = load_kwargs
        self.materialiser = materialiser
        self.recipe: dict = base_recipe(spectrum)
        self.changed: set[str] = set()       # recipe keys a step has set
        self.slice_spec: dict | None = None  # {"index": n, "axis": "f1"}
        self.post_ops: list = []             # (description, f(spectrum) -> spectrum), after the baseline
        self.source_replaced = False         # a step (CPMG) continued with a different spectrum
        self.slice_phases: dict | None = _slice_phase_table(spectrum)   # per-slice phase, re-applied on a rebuild
        self.tables: dict[str, list] = {}
        self.fits: dict[str, Any] = {}
        self.values: dict[str, Any] = {}
        self.log: list[str] = []
        self.warnings: list[str] = []
        self._spectrum: NMRSpectrum | None = None
        self._stale = True
        self.step_number = 0

    # ---- recording ----------------------------------------------------------

    def note(self, text: str) -> None:
        self.log.append(text)

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        self.log.append("  Warning: " + text)

    def set_recipe(self, **updates) -> None:
        """Change processing settings; the spectrum is rebuilt the next time a step needs it."""
        for key, value in updates.items():
            if value is None:
                self.recipe.pop(key, None)
            else:
                self.recipe[key] = value
            self.changed.add(key)
        self._stale = True

    def add_post_op(self, description: str, func) -> None:
        """Apply ``func(spectrum)`` to the finished 1D spectrum from now on (VOCS, ...)."""
        self.post_ops.append((description, func))
        self._stale = True

    def replace_source(self, spectrum: NMRSpectrum, label: str | None = None) -> None:
        """Continue with a different spectrum made from this one (a CPMG co-addition): the
        recipe and slice start again from what that spectrum carries."""
        self.original = spectrum
        self.source_replaced = True
        self.slice_phases = _slice_phase_table(spectrum)
        self.recipe = base_recipe(spectrum)
        self.changed = set()
        self.slice_spec = None
        self.post_ops = []
        self.load_kwargs = None
        self.materialiser = None
        if label:
            self.label = label
        self._stale = True

    def set_slice(self, index: int, axis: str = "f1") -> None:
        self.slice_spec = {"index": int(index), "axis": axis}
        self._stale = True

    def add_rows(self, table: str, rows: list) -> None:
        self.tables.setdefault(table, []).extend(rows)

    # ---- the spectrum -------------------------------------------------------

    def current(self) -> NMRSpectrum:
        """The spectrum with the recipe applied (and the chosen slice taken)."""
        if self._stale or self._spectrum is None:
            self._spectrum = _materialise(self)
            self._stale = False
        return self._spectrum

    def current_1d(self, what: str) -> NMRSpectrum:
        spec = self.current()
        if spec.ndim != 1:
            raise StepError(f"{what} needs one spectrum, but this is a {spec.ndim}D dataset"
                            + (" (a pseudo-2D series)" if spec.metadata.pseudo_2d else "")
                            + ". Add an 'Extract slice' step before it, or use the series version.")
        return spec

    def current_series(self, what: str) -> NMRSpectrum:
        spec = self.current()
        if spec.ndim != 2:
            raise StepError(f"{what} needs a pseudo-2D series, but this is a 1D spectrum.")
        return spec


def _label_of(spectrum) -> str:
    raw = spectrum.metadata.raw or {}
    label = raw.get("dataset_label") or raw.get("display_label")
    if label:
        return str(label)
    path = spectrum.metadata.source_path
    if path:
        norm = os.path.normpath(str(path))
        tail = os.path.basename(norm)
        parent = os.path.basename(os.path.dirname(norm))
        return f"{parent}/{tail}" if parent and tail.isdigit() else (tail or norm)
    return "spectrum"


def _default_load_kwargs(spectrum: NMRSpectrum) -> dict:
    """How the spectrum was (most likely) opened: its proc number and pseudo-2D choice."""
    meta = spectrum.metadata
    kwargs: dict = {}
    if meta.vendor == "bruker":
        if meta.procno is not None:
            kwargs["procno"] = int(meta.procno)
        if (spectrum.metadata.raw or {}).get("magnitude_override") is not None:
            kwargs["magnitude"] = bool(spectrum.metadata.raw["magnitude_override"])
    if spectrum.ndim == 2:
        kwargs["pseudo_2d"] = bool(meta.pseudo_2d)
    return kwargs


def _needs_rebuild(ctx: WorkflowContext) -> bool:
    return bool(ctx.changed & _FID_RECIPE_KEYS)


def _reread(ctx: WorkflowContext) -> NMRSpectrum:
    """The spectrum rebuilt from its raw FID with ``ctx.recipe`` (through the vendor reader)."""
    from .. import io as _io
    src = ctx.original
    meta = src.metadata
    raw = src.metadata.raw or {}
    path = meta.source_path
    if not path or not os.path.exists(str(path)):
        raise StepError(f"{ctx.label} has no data on disk to re-process (a simulation or a derived "
                        "spectrum); processing steps that change the FID cannot be applied to it.")
    if raw.get("fid_raw") is None and raw.get("fid") is None:
        raise StepError(f"{ctx.label} was opened as processed data, so it has no raw FID to apply "
                        "line broadening, zero-filling, truncation or phase to.")
    lost = sorted({text for key, text in _NOT_REPRODUCED.items() if raw.get(key)})
    if lost:
        raise StepError(f"{ctx.label} has {', '.join(lost)} applied, which a workflow cannot re-create "
                        "when it rebuilds the spectrum from its FID. Remove it first, or run the "
                        "workflow without FID processing steps.")
    kwargs = dict(ctx.load_kwargs) if ctx.load_kwargs is not None else _default_load_kwargs(src)
    kwargs.update(recipe_to_read_kwargs(ctx.recipe))
    try:
        spec = _io.load(str(path), vendor=meta.vendor, **kwargs)
    except TypeError as exc:
        raise StepError(f"The {meta.vendor} reader does not accept one of the processing settings "
                        f"({exc}).") from None
    spec.metadata = dataclasses.replace(spec.metadata, nucleus=meta.nucleus,
                                        nucleus_indirect=meta.nucleus_indirect, mass=meta.mass)
    _restore_recorded_phase(spec, raw)
    # Referencing the user set is re-applied on top of the fresh axis, as the GUI does.
    sr = raw.get("sr_shift_hz")
    if sr is not None:
        recorded = float(spec.metadata.raw.get("sr_recorded_hz") or 0.0)
        offset = float(sr) - recorded
        axis = spec.axes[-1]
        if offset and axis.kind == "frequency":
            if axis.hz is not None:
                axis.hz = axis.hz + offset
            if axis.ppm is not None and spec.metadata.sfo1:
                axis.ppm = axis.ppm + offset / spec.metadata.sfo1
        spec.metadata.raw["sr_shift_hz"] = float(sr)
    return spec


def _restore_recorded_phase(spec: NMRSpectrum, raw: dict) -> None:
    """Give a rebuilt spectrum the recorded phase the open one has.

    The reader applies TopSpin's own PHC0/PHC1 from the file. If the user changed that on purpose
    (Process > Phase > Zero Phase 0/1, Reset) the open spectrum carries their values instead, so the
    difference is applied here. Phases add, so applying (wanted - file's) after the reader's own
    leaves exactly the wanted phase, and the user's own phase (``phase0``/``phase1``), which the
    reader applied on top, is unaffected.
    """
    if not raw.get("recorded_phase_user_set") or spec.metadata.vendor != "bruker":
        return
    if (spec.metadata.raw or {}).get("recorded_phase_dropped"):
        return          # echo alignment: the reader derived its own phase instead of TopSpin's
    from ..io import bruker as _bruker
    wanted = _bruker.recorded_phase(raw)
    have = _bruker.recorded_phase(spec.metadata.raw or {})
    delta = (wanted[0] - have[0], wanted[1] - have[1])
    if delta[0] or delta[1]:
        if spec.data_imag is None:
            raise StepError("The recorded phase you changed cannot be re-applied: the spectrum has no "
                            "imaginary part.")
        complex_data = spec.data + 1j * spec.data_imag
        complex_data = _bruker.apply_recorded_phase(complex_data, delta[0], delta[1], axis=-1)
        spec.data, spec.data_imag = np.real(complex_data), np.imag(complex_data)
    spec.metadata.raw["recorded_phase0"], spec.metadata.raw["recorded_phase1"] = wanted
    spec.metadata.raw["recorded_phase_user_set"] = True


def _slice_phase_table(spectrum: NMRSpectrum) -> dict | None:
    """The per-slice phases (degrees) a pseudo-2D carries, ``{"slice_phase0": [...], "slice_phase1": [...]}``,
    or None if no slice has one."""
    raw = spectrum.metadata.raw or {}
    table = {k: [float(v or 0.0) for v in (raw.get(k) or ())] for k in ("slice_phase0", "slice_phase1")}
    return table if any(any(v) for v in table.values()) else None


def _apply_slice_phases(spec: NMRSpectrum, table: dict | None) -> NMRSpectrum:
    """Phase each row of a rebuilt pseudo-2D by its own recorded phase, as the Process tab does
    after the shared phase (same pivot: the centre of the axis)."""
    if not table or spec.ndim != 2:
        return spec
    if spec.data_imag is None:
        raise StepError("Per-slice phasing cannot be re-applied: the spectrum has no imaginary part.")
    from ..processing import ft
    ppm = spec.axes[-1].ppm
    spec = _clone(spec)
    p0, p1 = table.get("slice_phase0") or [], table.get("slice_phase1") or []
    for r in range(spec.data.shape[0]):
        a = p0[r] if r < len(p0) else 0.0
        b = p1[r] if r < len(p1) else 0.0
        if a or b:
            row = ft.apply_phase(spec.data[r] + 1j * spec.data_imag[r], ppm, a, b, pivot_frac=0.5)
            spec.data[r], spec.data_imag[r] = np.real(row), np.imag(row)
    spec.metadata.raw["slice_phase0"] = list(p0)
    spec.metadata.raw["slice_phase1"] = list(p1)
    return spec


def _extract(spec: NMRSpectrum, slice_spec: dict, label: str) -> NMRSpectrum:
    from ..processing.slicing import get_trace
    if spec.ndim != 2:
        return spec
    n_rows = spec.data.shape[0] if slice_spec["axis"] == "f1" else spec.data.shape[1]
    index = slice_spec["index"]
    if index < 0:
        index = n_rows + 1 + index
    if not 1 <= index <= n_rows:
        raise StepError(f"{label} has {n_rows} slices; slice {slice_spec['index']} does not exist.")
    return get_trace(spec, axis=slice_spec["axis"], index=index)


def _baseline_apply(spec: NMRSpectrum, recipe: dict) -> NMRSpectrum:
    """Subtract the baseline of every row of ``spec`` (in a copy), as the GUI does."""
    from ..processing import ft
    kwargs = baseline_kwargs(recipe)
    spec = _clone(spec)
    ppm = spec.axes[-1].ppm
    if ppm is None:
        raise StepError("Baseline correction needs a chemical-shift (ppm) axis.")

    def one(row_real, row_imag):
        data = row_real + 1j * row_imag if row_imag is not None else row_real.astype(complex)
        corrected = data - ft.compute_baseline(ppm, data, **kwargs)
        return np.real(corrected), (np.imag(corrected) if row_imag is not None else None)

    if spec.data.ndim == 1:
        spec.data, imag = one(spec.data, spec.data_imag)
        if spec.data_imag is not None:
            spec.data_imag = imag
    else:
        for r in range(spec.data.shape[0]):
            real, imag = one(spec.data[r], None if spec.data_imag is None else spec.data_imag[r])
            spec.data[r] = real
            if spec.data_imag is not None:
                spec.data_imag[r] = imag
    spec.metadata.raw["baseline_correct"] = True
    for key in _BASELINE_KEYS:
        if key in recipe:
            spec.metadata.raw[key] = recipe[key]
    return spec


def _materialise(ctx: WorkflowContext) -> NMRSpectrum:
    """The spectrum ``ctx`` currently describes."""
    if ctx.materialiser is not None:
        spec = ctx.materialiser(ctx)
        if ctx.slice_spec is not None:
            spec = _extract(spec, ctx.slice_spec, ctx.label)
    else:
        rebuilt = _needs_rebuild(ctx)
        spec = _reread(ctx) if rebuilt else _clone(ctx.original)
        if rebuilt:
            spec = _apply_slice_phases(spec, ctx.slice_phases)
        if ctx.slice_spec is not None:
            spec = _extract(spec, ctx.slice_spec, ctx.label)
        wants_baseline = bool(ctx.recipe.get("baseline_correct"))
        had_baseline = bool((ctx.original.metadata.raw or {}).get("baseline_correct"))
        # A baseline the spectrum already carries is in its data unless it was rebuilt from the FID.
        if wants_baseline and (_needs_rebuild(ctx) or not had_baseline or _baseline_changed(ctx)):
            spec = _baseline_apply(spec, ctx.recipe)
    for _description, func in ctx.post_ops:
        spec = func(spec)
    return spec


def _baseline_changed(ctx: WorkflowContext) -> bool:
    return bool(ctx.changed & set(_BASELINE_KEYS))


# ============================================================
# Processing steps
# ============================================================

def _p(name, label, kind, default=None, **kw):
    return Param(name=name, label=label, kind=kind, default=default, **kw)


_WINDOW_CHOICES = (("exponential", "Exponential (line broadening)"), ("gaussian", "Gaussian"),
                   ("sine", "Sine bell"), ("qsine", "Squared sine bell"), ("hann", "Hann"),
                   ("none", "None"), ("__recorded__", "As recorded by the spectrometer"))


@step_type("line_broadening", "Line broadening", "Processing",
           "Multiply the FID by an exponential window of the given line broadening (Hz).",
           [_p("lb_hz", "Line broadening", "float", 5.0, unit="Hz", minimum=0.0,
               help="Exponential apodisation, as Process > Window > Exponential.")],
           describe=lambda p: f"Line broadening: exponential window, {p['lb_hz']:g} Hz")
def _step_line_broadening(ctx, p):
    ctx.set_recipe(live_window="exponential", live_lb=float(p["lb_hz"]))
    ctx.note(f"Line broadening: exponential window, {p['lb_hz']:g} Hz (applied to the FID).")


@step_type("window", "Apodisation window", "Processing",
           "Choose the window function and its parameters.",
           [_p("window", "Window", "choice", "exponential", choices=_WINDOW_CHOICES),
            _p("lb_hz", "Line broadening", "float", 0.0, unit="Hz", help="Exponential and Gaussian."),
            _p("gb", "Gaussian broadening", "float", 0.0, help="Gaussian window only."),
            _p("ssb", "Sine-bell shift", "float", 2.0, help="Sine and squared-sine windows.")],
           describe=lambda p: "Window: " + dict(_WINDOW_CHOICES)[p["window"]].lower()
           + (f", LB {p['lb_hz']:g} Hz" if p["window"] in ("exponential", "gaussian") else "")
           + (f", GB {p['gb']:g}" if p["window"] == "gaussian" else "")
           + (f", SSB {p['ssb']:g}" if p["window"] in ("sine", "qsine") else ""))
def _step_window(ctx, p):
    ctx.set_recipe(live_window=p["window"], live_lb=float(p["lb_hz"]), live_gb=float(p["gb"]),
                   live_ssb=float(p["ssb"]))
    ctx.note(f"Window: {dict(_WINDOW_CHOICES)[p['window']].lower()}"
             + (f", LB {p['lb_hz']:g} Hz" if p["window"] in ("exponential", "gaussian") else "")
             + (f", GB {p['gb']:g}" if p["window"] == "gaussian" else "")
             + (f", SSB {p['ssb']:g}" if p["window"] in ("sine", "qsine") else "") + ".")


@step_type("zero_fill", "Zero-fill", "Processing",
           "Zero-fill the FID to a number of points before the Fourier transform (0 = none).",
           [_p("points", "Points", "int", 32768, minimum=0, maximum=2 ** 26,
               help="The size of the transform, e.g. 32768 or 65536. Smaller than the FID truncates it.")],
           describe=lambda p: f"Zero-fill to {p['points']:,} points" if p["points"] else "No zero-filling")
def _step_zero_fill(ctx, p):
    n = int(p["points"])
    ctx.set_recipe(live_zero_fill=n, live_zero_fill_choice=n)
    ctx.note(f"Zero-fill to {n:,} points." if n else "No zero-filling.")


@step_type("truncate", "Truncate the FID", "Processing",
           "Use only the first points of the FID (0 = every acquired point).",
           [_p("points", "Points", "int", 0, minimum=0, maximum=2 ** 26)],
           describe=lambda p: f"Truncate the FID to {p['points']:,} points" if p["points"]
           else "Use every acquired point")
def _step_truncate(ctx, p):
    n = int(p["points"])
    ctx.set_recipe(live_truncate=n if n else None)
    ctx.note(f"Truncate the FID to {n:,} points." if n else "Use every acquired point of the FID.")


@step_type("phase", "Phase", "Processing",
           "Set the phase correction (added to the phase the spectrometer recorded).",
           [_p("phase0", "Zero order", "float", 0.0, unit="deg"),
            _p("phase1", "First order", "float", 0.0, unit="deg")],
           describe=lambda p: f"Phase: zero order {p['phase0']:g}°, first order {p['phase1']:g}°")
def _step_phase(ctx, p):
    ctx.set_recipe(phase0=float(p["phase0"]), phase1=float(p["phase1"]))
    ctx.note(f"Phase: zero order {p['phase0']:g}°, first order {p['phase1']:g}° "
             "(on top of the recorded phase).")


_SCORE_CHOICES = (("magnitude", "Magnitude (default)"), ("negarea", "Negative area"),
                  ("entropy", "Entropy"), ("acme", "ACME"))


@step_type("autophase", "Autophase", "Processing",
           "Find the phase automatically (Process > Phase > Autophase) and apply it. For a pseudo-2D series: "
           "one shared phase from the strongest slice, or each slice on its own. Put it after the other "
           "processing steps, since it is found on the spectrum as processed so far.",
           [_p("mode", "Phase", "choice", "zero",
               choices=(("zero", "Zero-order only"), ("joint", "Zero- and first-order"))),
            _p("score", "Scored by", "choice", "magnitude", choices=_SCORE_CHOICES,
               help="The criterion the phase is judged by."),
            _p("region", "Judge on these regions (ppm)", "regions", "",
               help="Empty: the whole spectrum. The phase is still applied everywhere."),
            _p("series", "Pseudo-2D series", "choice", "shared",
               choices=(("shared", "One phase for every slice (from the strongest)"),
                        ("each", "Each slice on its own"))),
            _p("keep_sign", "Keep the sign of each slice (inversion recovery)", "bool", False,
               help="Only for 'Each slice on its own': negative slices stay negative.")],
           describe=lambda p: "Autophase: " + ("zero- and first-order" if p["mode"] == "joint" else "zero-order")
           + f", {p['score']} score" + (f", on {format_regions(p['region'])} ppm" if p["region"] else "")
           + (", each slice on its own" if p["series"] == "each" else ""))
def _step_autophase(ctx, p):
    from ..processing import ft
    from .slice_phase import autophase_slices
    region = parse_regions(p["region"]) or None
    scoring = {"penalty": p["score"], **({"region": region} if region else {})}
    joint = p["mode"] == "joint"
    if p["series"] == "each":
        # per-slice phases are measured against the series as it stands, with none of its own yet
        ctx.slice_phases = None
        ctx.changed.add("phase0")
        ctx.set_recipe()
        series = ctx.current()
        if series.ndim == 2 and series.metadata.pseudo_2d:
            work = _clone(series)
            work.metadata.raw.pop("slice_phase0", None)
            work.metadata.raw.pop("slice_phase1", None)
            try:
                found = autophase_slices(work, joint=joint, window=90.0 if p["keep_sign"] else None, **scoring)
            except ValueError as exc:
                raise StepError(str(exc)) from None
            ctx.slice_phases = _slice_phase_table(work)
            ctx.changed.add("phase0")
            ctx._stale = True
            weak = sum(found["inherited"])
            ctx.note(f"Autophased {len(found['phase0'])} slices, each on its own"
                     + (", keeping each slice's sign" if p["keep_sign"] else "")
                     + f" (phase set from slice {found['reference'] + 1}"
                     + (f"; {weak} too noisy to phase alone took their neighbours' phase" if weak else "") + ").")
            return
    # one phase for the spectrum (or for every slice): found from zero phase, as the Phase panel does
    ctx.slice_phases = None
    ctx.set_recipe(phase0=0.0, phase1=0.0)
    spec = ctx.current()
    if spec.data_imag is None:
        raise StepError("Autophase needs the imaginary part of the spectrum, which this one does not have.")
    ppm = spec.axes[-1].ppm
    if ppm is None:
        raise StepError("Autophase needs a chemical-shift (ppm) axis.")
    data = spec.complex_data
    if data.ndim == 2:
        if not spec.metadata.pseudo_2d:
            raise StepError("Autophase here is for 1D spectra and pseudo-2D series, not a 2D spectrum.")
        row = int(np.argmax(np.sum(np.abs(data), axis=1)))
        data, where = data[row], f" (found on slice {row + 1}, the strongest)"
    else:
        where = ""
    if joint:
        phase0, phase1 = ft.autophase01(data, ppm, pivot_frac=0.5, **scoring)
    else:
        phase0, phase1 = ft.apc0(data, ppm, **scoring), 0.0
    ctx.set_recipe(phase0=float(phase0), phase1=float(phase1))
    ctx.values["autophase"] = {"phase0": float(phase0), "phase1": float(phase1)}
    ctx.note(f"Autophase: phase 0 = {phase0:.2f}°, phase 1 = {phase1:.2f}°{where}.")


@step_type("align_echo", "Align echo", "Processing",
           "Roll a full echo so its top sits at t = 0 before windowing (Process > Align Echo), with the "
           "echo position nudge. The reader then derives the phase itself instead of using TopSpin's, so "
           "follow it with Autophase if the spectrum is not absorptive.",
           [_p("enabled", "Align the echo", "bool", True, help="Untick to switch alignment off."),
            _p("offset", "Echo position", "float", 0.0, unit="pts", minimum=-10000.0, maximum=10000.0,
               help="Points added to the automatically found echo top; fractions are interpolated.")],
           describe=lambda p: ("Align the echo" + (f" (position {p['offset']:+g} pts)" if p["offset"] else ""))
           if p["enabled"] else "Do not align the echo")
def _step_align_echo(ctx, p):
    ctx.set_recipe(live_align_echo=bool(p["enabled"]), live_echo_offset=float(p["offset"]))
    ctx.note(("Echo aligned to t = 0" + (f", position {p['offset']:+g} pts" if p["offset"] else "")
              + " (applied to the FID).") if p["enabled"] else "Echo alignment off.")


@step_type("baseline", "Baseline correction", "Processing",
           "Subtract a fitted baseline from every row.",
           [_p("method", "Method", "choice", "linear",
               choices=(("linear", "Linear"), ("polynomial", "Polynomial"), ("sinusoidal", "Sinusoidal"),
                        ("spline", "Spline"), ("spline_auto", "Cubic spline (automatic points)"),
                        ("whittaker", "Whittaker"))),
            _p("degree", "Polynomial degree", "int", 2, minimum=1, maximum=12),
            _p("regions", "Baseline regions (ppm)", "regions", "",
               help="Signal-free regions the baseline is fitted to, e.g. '-40 to -30; 80 to 100'. "
                    "Empty: the outer edges of the spectrum.")],
           describe=lambda p: f"Baseline correction: {p['method']}"
           + (f", degree {p['degree']}" if p["method"] == "polynomial" else "")
           + (f", regions {format_regions(p['regions'])} ppm" if p["regions"] else ""))
def _step_baseline(ctx, p):
    regions = parse_regions(p["regions"])
    ctx.set_recipe(baseline_correct=True, baseline_method=p["method"], baseline_degree=int(p["degree"]),
                   baseline_manual_regions=[list(r) for r in regions] or None)
    ctx.note(f"Baseline correction: {p['method']}"
             + (f", degree {p['degree']}" if p["method"] == "polynomial" else "")
             + (f", fitted to {format_regions(regions)} ppm" if regions else ", fitted to the spectrum's edges")
             + ".")
    ctx.current()      # fail here, at the baseline step, not at a later one


@step_type("extract_slice", "Extract slice", "Slice",
           "Take one slice (row) of a pseudo-2D series; later steps work on it as a 1D spectrum.",
           [_p("slice", "Slice number", "int", 1, minimum=-100000, maximum=100000,
               help="1 is the first slice; -1 is the last, -2 the one before it."),
            _p("axis", "Take it along", "choice", "f1", choices=(("f1", "F1 (a row)"), ("f2", "F2 (a column)")))],
           describe=lambda p: ("Extract the last slice" if p["slice"] == -1 else
                               f"Extract slice {p['slice']}") + (" (column)" if p["axis"] == "f2" else ""))
def _step_extract_slice(ctx, p):
    if p["slice"] == 0:
        raise StepError("Slice numbers start at 1 (use -1 for the last slice).")
    src = ctx.original
    if src.ndim == 1:
        ctx.warn("This is already a 1D spectrum, so 'Extract slice' did nothing.")
        return
    ctx.set_slice(p["slice"], p["axis"])
    spec = ctx.current()
    idx = (spec.metadata.raw or {}).get("slice", {}).get("index", p["slice"])
    ctx.note(f"Extract slice {idx} of {src.data.shape[0 if p['axis'] == 'f1' else 1]}.")


# ============================================================
# Advanced processing: VOCS and CPMG
# ============================================================

@step_type("vocs", "VOCS correction", "Processing",
           "Weight the spectrum by its own finite-pulse excitation profile (Advanced Processing > VOCS).",
           [_p("pulse", "Pulse", "text", "P1",
               help="The acquisition parameter holding the pulse length (P1, P2 ...), or a length in µs."),
            _p("window_filter", "Apply the |x| < 1.73 bandwidth filter", "bool", True)],
           describe=lambda p: f"VOCS correction: pulse {p['pulse']}, bandwidth filter "
           + ("on" if p["window_filter"] else "off"))
def _step_vocs(ctx, p):
    from ..processing import vocs as _vocs
    pulse = str(p["pulse"]).strip() or "P1"
    window_filter = bool(p["window_filter"])
    spec = ctx.current_1d("VOCS")
    try:
        length = _vocs.pulse_length_us(spec, pulse)
        _vocs.apply_vocs(spec, pulse=pulse, window_filter=window_filter)      # fail now, not later
    except ValueError as exc:
        raise StepError(str(exc)) from None
    ctx.add_post_op(f"VOCS {pulse}", lambda s: _vocs.apply_vocs(s, pulse=pulse, window_filter=window_filter))
    ctx.note(f"VOCS correction: pulse {pulse} = {length:g} µs, ν1 = {_vocs.pulse_to_w1(length) / 1e3:.3g} kHz, "
             f"bandwidth filter {'on' if window_filter else 'off'}.")


@step_type("cpmg", "CPMG echo co-addition", "Processing",
           "Split the raw echo train, co-add the echoes, apodise, zero-fill and transform "
           "(Advanced Processing > CPMG). Put it before other processing steps.",
           [_p("cutout", "Echoes left out at the start", "int", 0, minimum=0),
            _p("num_echoes_added", "Echoes to add (0 = all)", "int", 0, minimum=0),
            _p("apodize", "Apodise the co-added echo", "bool", True),
            _p("apod_shape", "Apodisation shape", "float", 2.0, minimum=0.0),
            _p("apod_alpha", "Apodisation alpha", "float", 0.54, minimum=0.0, maximum=1.0),
            _p("zero_fill", "Zero-fill (0 = automatic)", "int", 0, minimum=0, maximum=2 ** 26),
            _p("magnitude_mode", "Magnitude mode", "bool", True),
            _p("phase0", "Zero-order phase", "float", 0.0, unit="deg"),
            _p("phase1", "First-order phase", "float", 0.0, unit="deg")],
           describe=lambda p: "CPMG co-addition: " + (f"{p['num_echoes_added']} echoes" if p["num_echoes_added"]
                                                      else "every echo")
           + (f", first {p['cutout']} left out" if p["cutout"] else "")
           + (", apodised" if p["apodize"] else "") + (", magnitude" if p["magnitude_mode"] else ""))
def _step_cpmg(ctx, p):
    from . import one_d
    src = ctx.original
    path = src.metadata.source_path
    if src.metadata.vendor != "bruker" or not path or not os.path.isfile(os.path.join(str(path), "fid")):
        raise StepError(f"{ctx.label} is not a Bruker experiment with a raw fid, so its echo train "
                        "cannot be co-added.")
    kwargs = dict(cutout=int(p["cutout"]), num_echoes_added=int(p["num_echoes_added"]) or None,
                  apodize=bool(p["apodize"]), apod_shape=float(p["apod_shape"]),
                  apod_alpha=float(p["apod_alpha"]), zero_fill=int(p["zero_fill"]) or "auto",
                  magnitude_mode=bool(p["magnitude_mode"]), phase0=float(p["phase0"]),
                  phase1=float(p["phase1"]))
    procno = int(src.metadata.procno or 1)
    try:
        results = one_d.CPMGprocess(str(path), procno=procno, **kwargs)
        spec = one_d.cpmg_to_spectrum(results, procno=procno)
    except (ValueError, OSError) as exc:
        raise StepError(f"CPMG processing failed: {exc}") from None
    ctx.replace_source(spec)
    ctx.note(f"CPMG co-addition: {results['num_echoes_used']} of {results['num_echoes']} echoes added"
             + (", apodised" if p["apodize"] else "") + (", magnitude mode" if p["magnitude_mode"] else "")
             + ".")


# ============================================================
# Analysis helpers
# ============================================================

def _trace_dict(spec: NMRSpectrum, index: int = 1) -> dict:
    """A 1D spectrum in the trace-dict form the notebook's slice fitting and integrating take."""
    meta = spec.metadata
    ppm = spec.axes[-1].ppm
    if ppm is None:
        raise StepError("This step needs a chemical-shift (ppm) axis.")
    return {"x": np.asarray(ppm, dtype=float), "y": np.asarray(spec.data, dtype=float),
            "index": index, "shift": index, "nuclide": meta.nucleus or "unknown",
            "SFO1": meta.sfo1 or 0, "datapath": meta.source_path, "slice_type": "row"}


def _series_traces(spec: NMRSpectrum, slices=None) -> dict:
    from .two_d import NMR2D_get_slices
    n = spec.data.shape[0]
    rows = list(range(1, n + 1)) if not slices else [int(r) for r in slices]
    bad = [r for r in rows if not 1 <= r <= n]
    if bad:
        raise StepError(f"Slice {bad[0]} does not exist: the series has {n} slices.")
    return NMR2D_get_slices(spec, rows=rows)


def _parse_slices(text) -> list[int] | None:
    """``"1-8, 10"`` -> [1..8, 10]; empty -> None (every slice)."""
    if text in (None, ""):
        return None
    out: list[int] = []
    for part in re.split(r"[,;\s]+", str(text).strip()):
        if not part:
            continue
        m = re.match(r"^(\d+)\s*(?:-|to|\.\.)\s*(\d+)$", part)
        try:
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                out.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
            else:
                out.append(int(part))
        except ValueError:
            raise WorkflowError(f"Cannot read the slice list {text!r}; write it like '1-8, 10'.") from None
    return out


def _parse_fixed(text) -> dict:
    """``"C=2, T1=0.5"`` -> ``{"C": 2.0, "T1": 0.5}``."""
    out = {}
    for part in re.split(r"[,;\n]+", str(text or "")):
        if not part.strip():
            continue
        name, eq, value = part.partition("=")
        try:
            if not eq:
                raise ValueError
            out[name.strip()] = float(value)
        except ValueError:
            raise WorkflowError(f"Cannot read {part.strip()!r}; write fixed values like 'C=2, T1=0.5'.") from None
    return out


def _model_choices() -> tuple:
    from ..processing import relaxation as pr
    from . import kinetic_models as km
    choices = [(key, key.replace("_", " ")) for key in pr.RELAXATION_MODELS]
    choices += [("kinetic:" + key, "Kinetics: " + entry["label"]) for key, entry in km.KINETIC_MODELS.items()]
    choices.append(("custom", "Custom equation (below)"))
    return tuple(choices)


def _fit_curve(x, y, yerr, p, label):
    """One curve fitted as the Relaxation/Diffusion fit tab would: ``(fit dict, table row)``."""
    from ..processing import relaxation as pr
    from . import kinetic_models as km
    model = p["model"]
    fixed = _parse_fixed(p.get("fixed")) or None
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if yerr is not None:
        yerr = np.asarray(yerr, dtype=float)
        ok &= np.isfinite(yerr) & (yerr > 0)
        if p.get("use_errors", True) and ok.sum() < 3:
            yerr = None
    if not p.get("use_errors", True):
        yerr = None
    ok_pts = np.isfinite(x) & np.isfinite(y)
    use_err = yerr is not None and bool(np.all(np.isfinite(yerr[ok_pts])) and np.all(yerr[ok_pts] > 0))
    xs, ys = x[ok_pts], y[ok_pts]
    es = yerr[ok_pts] if use_err else None
    if len(xs) < 3:
        raise StepError(f"{label}: only {len(xs)} usable points, too few for a curve fit.")
    try:
        if model == "custom":
            equation = str(p.get("equation") or "").strip()
            if not equation:
                raise StepError("Type the equation to fit (for example 'A*exp(-x/T1)+C').")
            fit = pr.fit_relaxation(xs, ys, model="custom", custom_model=pr.build_custom_model(equation),
                                    y_err=es, fixed=fixed)
        elif model.startswith("kinetic:"):
            fit = pr.fit_relaxation(xs, ys, model=model, custom_model=km.kinetic_model_spec(model[8:]),
                                    y_err=es, fixed=fixed)
        else:
            fit = pr.fit_relaxation(xs, ys, model=model, y_err=es, fixed=fixed)
    except StepError:
        raise
    except Exception as exc:  # noqa: BLE001 -- reported as the step's failure, with its cause
        raise StepError(f"{label}: the curve fit failed ({exc}).") from None
    row = {"series": label, "model": model, "n_points": int(len(xs))}
    for name, value in fit["params"].items():
        row[name] = float(value)
        err = (fit.get("errors") or {}).get(name)
        row[name + "_err"] = None if err is None or not np.isfinite(err) else float(err)
    quality = fit.get("fit_quality") or {}
    row["rmse"] = float(quality["rmse"]) if "rmse" in quality else None
    row["reduced_chi2"] = float(quality["reduced_chi2"]) if "reduced_chi2" in quality else None
    return fit, row


def _curve_params(first: bool):
    """The model settings both curve-fitting steps share."""
    return [
        _p("model", "Model", "choice", "inversion_recovery", choices=_model_choices(),
           help="A relaxation model, a kinetic or transport equation, or your own equation."),
        _p("equation", "Custom equation", "text", "",
           help="Used when the model is 'Custom equation': y as a function of x, e.g. A*exp(-x/T1)+C."),
        _p("fixed", "Fixed values", "text", "", help="Parameters held fixed, e.g. 'C=2'."),
        _p("use_errors", "Weight by the measurement errors", "bool", True),
    ]


# ============================================================
# Single-spectrum analysis
# ============================================================

@step_type("integrate", "Integrate regions", "Single spectrum analysis",
           "Integrate regions of the spectrum (baseline-subtracted trapezoid or Simpson rule, with errors).",
           [_p("regions", "Regions (ppm)", "regions", "", help="e.g. '4.5-5.5; -2 to 2'. At least one."),
            _p("subtract_baseline", "Subtract a fitted baseline first", "bool", True),
            _p("baseline_regions", "Baseline regions (ppm)", "regions", ""),
            _p("noise_region", "Noise region (ppm)", "regions", "",
               help="Used for the integral errors. Empty: the outer edges."),
            _p("method", "Rule", "choice", "trapezoid",
               choices=(("trapezoid", "Trapezoid"), ("simpson", "Simpson")))],
           describe=lambda p: f"Integrate {format_regions(p['regions']) or '(no regions yet)'} ppm"
           + ("" if p["subtract_baseline"] else " without a baseline")
           + f" ({p['method']})")
def _step_integrate(ctx, p):
    from .relaxation import NMR2D_integrate_slices
    regions = parse_regions(p["regions"])
    if not regions:
        raise StepError("Give at least one region to integrate.")
    spec = ctx.current_1d("Integrating")
    noise = parse_regions(p["noise_region"]) or None
    try:
        out = NMR2D_integrate_slices(
            {"rows": [_trace_dict(spec)], "columns": []}, regions, subtract_baseline=bool(p["subtract_baseline"]),
            baseline_regions=parse_regions(p["baseline_regions"]) or None,
            noise_region=noise, method=p["method"])
    except ValueError as exc:
        raise StepError(str(exc)) from None
    res = out["rows"][0]
    rows = []
    for k, ((lo, hi), value, error) in enumerate(zip(regions, res["integrals"], res["integral_errors"]), 1):
        rows.append({"region": k, "from_ppm": lo, "to_ppm": hi, "integral": float(value),
                     "integral_err": float(error)})
    ctx.add_rows("integrals", rows)
    ctx.fits["integrals"] = {"x": res["x"], "y": res["y"], "regions": regions}
    for r in rows:
        ctx.note(f"  Region {r['region']} ({r['from_ppm']:g} to {r['to_ppm']:g} ppm): integral "
                 f"{r['integral']:.6g} ± {r['integral_err']:.2g}")
    ctx.note(f"Integrated {len(regions)} region(s), {p['method']} rule"
             + (", baseline subtracted first." if p["subtract_baseline"] else "."))


def _peak_rows(popt, pcov, peak_defs, is_free, integrals, integral_errors, integrals_norm):
    from .fitting import extract_params_and_errors
    per_peak = extract_params_and_errors(popt, pcov, peak_defs, is_free)
    rows = []
    for k, (peak, entry) in enumerate(zip(peak_defs, per_peak), 1):
        row = {"peak": k, "label": peak.get("label") or f"peak {k}", "type": peak["type"]}
        for name, value, error, fixed in zip(entry["names"], entry["params"], entry["errors"], entry["fixed"]):
            row[name] = float(value)
            row[name + "_err"] = None if fixed or not np.isfinite(error) else float(error)
        row["integral"] = float(integrals[k - 1])
        row["integral_err"] = None if not np.isfinite(integral_errors[k - 1]) else float(integral_errors[k - 1])
        row["integral_pct"] = None if not np.isfinite(integrals_norm[k - 1]) else float(integrals_norm[k - 1])
        rows.append(row)
    return rows


_PEAK_PARAMS = [
    _p("peaks", "Peaks", "peaks", "pseudo_voigt shift=0 fwhm=1",
       help="One peak per line: 'pseudo_voigt shift=-3.2 fwhm=0.8 eta=0.5 fix=eta'. Types: gaussian, "
            "lorentzian, pseudo_voigt. Add A=<start>, fix=<names, joined by |>, shift_range=lo:hi."),
    _p("fit_regions", "Fit regions (ppm)", "regions", "", help="Empty: the whole spectrum."),
    _p("baseline_regions", "Baseline regions (ppm)", "regions", ""),
    _p("positive_only", "Keep peak amplitudes positive", "bool", True),
    _p("baseline", "Baseline under the peaks", "choice", "fit",
       choices=(("fit", "Fitted with the peaks"), ("fixed", "Fixed at the estimate"), ("none", "None")),
       help="The straight line under the peaks. 'Fitted' includes its uncertainty in every error."),
]


def _fit_peaks_on(spec_row_trace, peak_defs, p, noise_region=None, sn_threshold=0.0):
    """Fit ``peak_defs`` to one trace the way ``NMR2D_fit_slices`` does one slice."""
    from .fitting import NMR2D_fit_slices
    slices = {"rows": [spec_row_trace], "columns": []}
    try:
        fitted = NMR2D_fit_slices(
            slices, peak_defs, mode="rows", fit_regions=parse_regions(p["fit_regions"]) or None,
            baseline_regions=parse_regions(p["baseline_regions"]) or None, normalise=False,
            show_components=True, positive_intensity=bool(p["positive_only"]),
            allow_negative_intensity=not bool(p["positive_only"]),
            noise_region=noise_region, sn_threshold=sn_threshold, show_report=False, show_warnings=False,
            baseline=p.get("baseline", "fit"))
    except StepError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StepError(f"The peak fit failed: {exc}") from None
    return fitted["rows"][0]


@step_type("fit_peaks", "Fit peaks", "Single spectrum analysis",
           "Fit one or more Gaussian, Lorentzian or pseudo-Voigt peaks (Fit > Peaks).",
           _PEAK_PARAMS,
           describe=lambda p: f"Fit {len(parse_peaks(p['peaks']))} peak(s)"
           + (f" in {format_regions(p['fit_regions'])} ppm" if p["fit_regions"] else ""))
def _step_fit_peaks(ctx, p):
    peak_defs = parse_peaks(p["peaks"])
    if not peak_defs:
        raise StepError("Give at least one peak to fit.")
    spec = ctx.current_1d("Fitting peaks")
    fit = _fit_peaks_on(_trace_dict(spec), peak_defs, p)
    rows = _peak_rows(fit["popt"], fit["pcov"], fit["peak_defs"], fit["is_free"], fit["integrals"],
                      fit["integral_errors"], fit["integrals_norm"])
    ctx.add_rows("peaks", rows)
    ctx.fits["peaks"] = fit
    q = fit["fit_quality"]
    for r in rows:
        ctx.note(f"  Peak {r['peak']} ({r['type']}): shift {r['shift']:.4f} ppm, FWHM {r['fwhm']:.4f} ppm, "
                 f"integral {r['integral']:.6g}")
    ctx.note(f"Fitted {len(rows)} peak(s); RMSE {q['rmse']:.4g}, reduced χ² {q['reduced_chi2']:.4g}.")
    for text in fit.get("warnings") or []:
        ctx.warn(str(text))


def _sites_of(value) -> list:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise WorkflowError(f"The sites are not valid JSON: {exc}") from None
    if isinstance(value, dict):
        value = [value]
    return list(value or [])


@step_type("fit_combined", "Fit solid-state sites", "Single spectrum analysis",
           "Fit sites with any mix of CSA, quadrupolar and J interactions, static or MAS "
           "(Fit > Solid-state NMR).",
           [_p("sites", "Sites (JSON)", "json", "[]",
               help="A list of sites as saved by Site.to_dict(), e.g. "
                    '[{"nucleus": "27Al", "delta_iso": 10, "label": "Al1", "interactions": [...]}]. '
                    "In a notebook, pass Site objects' to_dict() results."),
            _p("mas_Hz", "MAS rate", "float", 0.0, unit="Hz", minimum=0.0, help="0 for a static sample."),
            _p("transitions", "Transitions", "choice", "ct", choices=(("ct", "Central only"), ("all", "All"))),
            _p("order", "Quadrupolar order", "choice", "second",
               choices=(("first", "First"), ("second", "Second"))),
            _p("fit_regions", "Fit regions (ppm)", "regions", ""),
            _p("baseline_regions", "Baseline regions (ppm)", "regions", ""),
            _p("fit_baseline", "Fit the baseline too", "bool", False)],
           describe=lambda p: f"Fit {len(_sites_of(p['sites']))} solid-state site(s)"
           + (f", MAS {p['mas_Hz']:g} Hz" if p["mas_Hz"] else ", static"))
def _step_fit_combined(ctx, p):
    from .bridge import results_from_spectrum
    from .combined_fitting import fit_combined
    sites = _sites_of(p["sites"])
    if not sites:
        raise StepError("Give at least one site to fit.")
    spec = ctx.current_1d("Fitting sites")
    try:
        fit = fit_combined(results_from_spectrum(spec), sites, mas_Hz=float(p["mas_Hz"]),
                           transitions=p["transitions"], order=p["order"],
                           fit_regions=parse_regions(p["fit_regions"]) or None,
                           baseline_regions=parse_regions(p["baseline_regions"]) or None,
                           fit_baseline=bool(p["fit_baseline"]))
    except Exception as exc:  # noqa: BLE001
        raise StepError(f"The solid-state fit failed: {exc}") from None
    rows = []
    for r in fit["parameters"]:
        rows.append({"site": r.get("site"), "parameter": r.get("name"), "value": float(r["value"]),
                     "error": None if r.get("error") is None or not np.isfinite(r["error"]) else float(r["error"]),
                     "free": bool(r.get("free", True))})
    ctx.add_rows("sites", rows)
    ctx.fits["sites"] = fit
    quality = fit.get("quality") or {}
    ctx.note(f"Fitted {len(sites)} site(s)"
             + (f", MAS {p['mas_Hz']:g} Hz" if p["mas_Hz"] else ", static")
             + (f"; R² {quality['R2']:.4f}" if "R2" in quality else "") + ".")
    for text in fit.get("warnings") or []:
        ctx.warn(str(text))



# ============================================================
# Pseudo-2D series analysis
# ============================================================

_SLICES_PARAM = _p("slices", "Slices", "text", "", help="Which slices, e.g. '1-8, 10'. Empty: every slice.")


@step_type("integrate_series", "Integrate series", "Pseudo-2D series analysis",
           "Integrate regions in every slice of a pseudo-2D series (the numbers for a relaxation or "
           "kinetics curve).",
           [_p("regions", "Regions (ppm)", "regions", "", help="e.g. '4.5-5.5; -2 to 2'."), _SLICES_PARAM,
            _p("subtract_baseline", "Subtract a fitted baseline from each slice first", "bool", True),
            _p("baseline_regions", "Baseline regions (ppm)", "regions", ""),
            _p("noise_region", "Noise region (ppm)", "regions", ""),
            _p("method", "Rule", "choice", "trapezoid",
               choices=(("trapezoid", "Trapezoid"), ("simpson", "Simpson")))],
           describe=lambda p: f"Integrate {format_regions(p['regions']) or '(no regions yet)'} ppm in "
           + (f"slices {p['slices']}" if p["slices"] else "every slice"))
def _step_integrate_series(ctx, p):
    from .relaxation import NMR2D_integrate_slices
    regions = parse_regions(p["regions"])
    if not regions:
        raise StepError("Give at least one region to integrate.")
    spec = ctx.current_series("Integrating a series")
    slices = _series_traces(spec, _parse_slices(p["slices"]))
    try:
        out = NMR2D_integrate_slices(
            slices, regions, subtract_baseline=bool(p["subtract_baseline"]),
            baseline_regions=parse_regions(p["baseline_regions"]) or None,
            noise_region=parse_regions(p["noise_region"]) or None, method=p["method"])
    except ValueError as exc:
        raise StepError(str(exc)) from None
    rows = []
    for res in out["rows"]:
        for k, ((lo, hi), value, error) in enumerate(zip(regions, res["integrals"], res["integral_errors"]), 1):
            rows.append({"slice": int(res["index"]), "region": k, "from_ppm": lo, "to_ppm": hi,
                         "integral": float(value), "integral_err": float(error)})
    ctx.add_rows("integral_series", rows)
    ctx.note(f"Integrated {len(regions)} region(s) in {len(out['rows'])} slice(s), {p['method']} rule"
             + (", baseline subtracted from each slice first." if p["subtract_baseline"] else "."))


@step_type("fit_peaks_series", "Fit peaks in series", "Pseudo-2D series analysis",
           "Fit the same peaks to every slice of a pseudo-2D series (Fit > Peaks, every slice).",
           _PEAK_PARAMS + [
               _SLICES_PARAM,
               _p("noise_region", "Noise region (ppm)", "regions", "",
                  help="With a threshold below, peaks weaker than this in a slice are held at zero there."),
               _p("sn_threshold", "Hold a peak at zero below S/N", "float", 0.0, minimum=0.0)],
           describe=lambda p: f"Fit {len(parse_peaks(p['peaks']))} peak(s) in "
           + (f"slices {p['slices']}" if p["slices"] else "every slice"))
def _step_fit_peaks_series(ctx, p):
    peak_defs = parse_peaks(p["peaks"])
    if not peak_defs:
        raise StepError("Give at least one peak to fit.")
    spec = ctx.current_series("Fitting a series")
    slices = _series_traces(spec, _parse_slices(p["slices"]))
    noise = parse_regions(p["noise_region"]) or None
    if p["sn_threshold"] and noise is None:
        raise StepError("A S/N threshold needs a noise region.")
    rows, fits = [], []
    for trace in slices["rows"]:
        fit = _fit_peaks_on(trace, peak_defs, p, noise_region=noise,
                            sn_threshold=float(p["sn_threshold"]) or 3)
        fits.append(fit)
        for r in _peak_rows(fit["popt"], fit["pcov"], fit["peak_defs"], fit["is_free"], fit["integrals"],
                            fit["integral_errors"], fit["integrals_norm"]):
            rows.append({"slice": int(fit["index"]), **r})
        for text in fit.get("warnings") or []:
            ctx.warn(f"slice {fit['index']}: {text}")
    ctx.add_rows("peak_series", rows)
    ctx.fits["peak_series"] = fits
    ctx.note(f"Fitted {len(peak_defs)} peak(s) in each of {len(fits)} slice(s).")


def _series_x(ctx, slice_numbers, p):
    """x values (and what they are) for the slices of a series."""
    source = p["x_source"]
    n = len(slice_numbers)
    if source == "list":
        values = parse_numbers(p["x_values"])
        if len(values) != n:
            raise StepError(f"{len(values)} x values were given for {n} slices.")
        return np.array(values), "given values"
    if source == "auto":
        path = ctx.original.metadata.source_path
        if path:
            from .utils import read_vdlist
            try:
                seconds = np.asarray(read_vdlist(str(path))["seconds"], dtype=float)
                if seconds.size >= max(slice_numbers):
                    return seconds[np.array(slice_numbers) - 1], "delays from the vdlist (s)"
            except (FileNotFoundError, OSError, KeyError, ValueError):
                pass
        ctx.warn("No vdlist was found, so the slice number is used as x.")
    return np.array(slice_numbers, dtype=float), "slice number"


_X_CHOICES_SERIES = (("auto", "Delays from the vdlist (else slice number)"), ("index", "Slice number"),
                     ("list", "Values I give"))


@step_type("fit_curve", "Fit curve to a series", "Pseudo-2D series analysis",
           "Fit a relaxation, kinetic or custom model to the integrals (or fitted peak areas) of a series, "
           "for each region or peak.",
           [_p("table", "Fit the", "choice", "integral_series",
               choices=(("integral_series", "Integrals of 'Integrate series'"),
                        ("peak_series", "Peak areas of 'Fit peaks in series'"))),
            _p("x_source", "x values", "choice", "auto", choices=_X_CHOICES_SERIES),
            _p("x_values", "Given x values", "text", "", help="One per slice, e.g. '0.01, 0.1, 1, 10'.")]
           + _curve_params(True),
           describe=lambda p: f"Fit {p['model'].replace('kinetic:', '').replace('_', ' ')} to the "
           + ("integrals" if p["table"] == "integral_series" else "peak areas") + " of the series")
def _step_fit_curve(ctx, p):
    rows = ctx.tables.get(p["table"])
    if not rows:
        raise StepError("There is nothing to fit yet: the step before must be 'Integrate series' or "
                        "'Fit peaks in series'.")
    key = "region" if p["table"] == "integral_series" else "peak"
    err_key = "integral_err"
    out_rows = []
    for number in sorted({r[key] for r in rows}):
        sel = sorted((r for r in rows if r[key] == number), key=lambda r: r["slice"])
        x, x_what = _series_x(ctx, [r["slice"] for r in sel], p)
        y = [r["integral"] for r in sel]
        err = [np.nan if r.get(err_key) is None else r[err_key] for r in sel]
        label = f"{'region' if key == 'region' else 'peak'} {number}"
        fit, row = _fit_curve(x, y, err, p, label)
        row["x"] = x_what
        out_rows.append(row)
        ctx.fits[f"curve {label}"] = fit
        values = ", ".join(f"{n} = {v:.5g}" + (f" ± {row[n + '_err']:.2g}" if row.get(n + "_err") else "")
                           for n, v in fit["params"].items())
        ctx.note(f"  {label}: {values}")
    ctx.add_rows("curve_fit", out_rows)
    ctx.note(f"Fitted {p['model'].replace('kinetic:', '')} to {len(out_rows)} series (x: {out_rows[0]['x']}).")


# ============================================================
# Across spectra (run once, after every spectrum)
# ============================================================

class BatchContext:
    """What an 'across spectra' step sees: every spectrum's result, and where to put its own."""

    def __init__(self, results):
        self.results = list(results)          # successful WorkflowResults, in order
        self.tables: dict[str, list] = {}
        self.fits: dict[str, Any] = {}
        self.spectra: dict[str, NMRSpectrum] = {}
        self.log: list[str] = []
        self.warnings: list[str] = []

    def note(self, text):
        self.log.append(text)

    def warn(self, text):
        self.warnings.append(text)
        self.log.append("  Warning: " + text)


_ACROSS_TABLES = (("integrals", "Integrals ('Integrate regions')"),
                  ("peaks", "Peak areas ('Fit peaks')"))


@step_type("fit_across", "Fit across spectra", "Across spectra",
           "After every spectrum has been run, fit a model to an integral or fitted peak area against "
           "something that varies from spectrum to spectrum (order, temperature, time...).",
           [_p("table", "Take the", "choice", "integrals", choices=_ACROSS_TABLES),
            _p("row", "Region or peak number (0 = each)", "int", 1, minimum=0),
            _p("x_source", "x values", "choice", "order",
               choices=(("order", "Order of the spectra (1, 2, 3 ...)"), ("list", "Values I give"),
                        ("temperature", "Temperature from each experiment (K)"))),
            _p("x_values", "Given x values", "text", "", help="One per spectrum that ran, in order.")]
           + _curve_params(False),
           describe=lambda p: f"Fit {p['model'].replace('kinetic:', '').replace('_', ' ')} to "
           + ("integral" if p["table"] == "integrals" else "peak area")
           + (f" {p['row']}" if p["row"] else "s") + " across the spectra",
           batch=True)
def _step_fit_across(bctx, p):
    results = bctx.results
    if len(results) < 3:
        raise StepError(f"Fitting across spectra needs at least 3 spectra that ran; {len(results)} did.")
    key = "region" if p["table"] == "integrals" else "peak"
    numbers = sorted({r[key] for res in results for r in res.tables.get(p["table"], [])})
    if p["row"]:
        numbers = [n for n in numbers if n == p["row"]]
    if not numbers:
        raise StepError("None of the spectra produced that table (check the steps before this one).")
    if p["x_source"] == "list":
        given = parse_numbers(p["x_values"])
        if len(given) != len(results):
            raise StepError(f"{len(given)} x values were given for {len(results)} spectra.")
        xs, what = np.array(given), "given values"
    elif p["x_source"] == "temperature":
        from .batch_relaxation import read_temperature_and_field
        temps = [read_temperature_and_field(res.source_path)[0] if res.source_path else None for res in results]
        if any(t is None for t in temps):
            missing = [res.label for res, t in zip(results, temps) if t is None]
            raise StepError("No temperature could be read for: " + ", ".join(missing) + ".")
        xs, what = np.array(temps, dtype=float), "temperature (K)"
    else:
        xs, what = np.arange(1, len(results) + 1, dtype=float), "spectrum order"
    out = []
    for number in numbers:
        x, y, e = [], [], []
        for xv, res in zip(xs, results):
            row = next((r for r in res.tables.get(p["table"], []) if r[key] == number), None)
            if row is None:
                continue
            x.append(xv)
            y.append(row["integral"])
            e.append(np.nan if row.get("integral_err") is None else row["integral_err"])
        label = f"{key} {number}"
        fit, row = _fit_curve(x, y, e, p, label)
        row["x"] = what
        out.append(row)
        bctx.fits[f"across {label}"] = fit
        values = ", ".join(f"{n} = {v:.5g}" for n, v in fit["params"].items())
        bctx.note(f"  {label}: {values}")
    bctx.tables.setdefault("across_fit", []).extend(out)
    bctx.note(f"Fitted {p['model'].replace('kinetic:', '')} across {len(results)} spectra (x: {what}).")


@step_type("vocs_sum", "VOCS sum", "Across spectra",
           "Combine the (VOCS-corrected) offset spectra into one composite spectrum.",
           [_p("pulse", "Pulse", "text", "P1"), _p("npoints", "Points in the result", "int", 16384, minimum=64),
            _p("average", "Average rather than sum", "bool", False),
            _p("window_filter", "Apply the |x| < 1.73 bandwidth filter", "bool", True)],
           describe=lambda p: f"VOCS {'average' if p['average'] else 'sum'} of the spectra (pulse {p['pulse']})",
           batch=True)
def _step_vocs_sum(bctx, p):
    from ..processing import vocs as _vocs
    spectra = [res.spectrum for res in bctx.results if res.spectrum is not None and res.spectrum.ndim == 1]
    if len(spectra) < 2:
        raise StepError("A VOCS sum needs at least two 1D spectra.")
    try:
        out = _vocs.vocs_sum(spectra, pulse=str(p["pulse"]).strip() or "P1", npoints=int(p["npoints"]),
                             average=bool(p["average"]), window_filter=bool(p["window_filter"]))
    except ValueError as exc:
        raise StepError(str(exc)) from None
    spec = out.get("spectrum") if isinstance(out, dict) else out
    if spec is None:
        raise StepError("The VOCS sum returned no spectrum.")
    bctx.spectra["VOCS sum"] = spec
    bctx.note(f"VOCS {'average' if p['average'] else 'sum'} of {len(spectra)} spectra on {int(p['npoints'])} points.")


# ============================================================
# Running
# ============================================================

@dataclass
class WorkflowResult:
    """What one run of a workflow on one spectrum produced."""

    label: str
    workflow: dict
    spectrum: NMRSpectrum | None = None
    source_path: str | None = None
    tables: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    recipe_changes: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    error: str | None = None
    failed_step: int | None = None
    error_detail: str = ""
    seconds: float = 0.0
    #: True if the steps changed the spectrum itself (processing, a slice, VOCS ...), so
    #: :attr:`spectrum` differs from the one passed in; False for analysis-only workflows.
    processed: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    def table(self, name: str) -> list:
        return self.tables.get(name, [])

    def log_text(self) -> str:
        head = f"{self.label}: " + ("done" if self.ok else f"stopped at step {self.failed_step}")
        lines = [head] + ["  " + l if l[:1].isdigit() else l for l in self.log]
        if self.error:
            lines.append(f"  Stopped: {self.error}")
        return "\n".join(lines)


@dataclass
class BatchResult:
    """The results of a workflow run on several spectra, and of its 'across spectra' steps."""

    workflow: Workflow
    results: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)       # tables made across spectra
    fits: dict = field(default_factory=dict)
    spectra: dict = field(default_factory=dict)      # spectra made across spectra
    log: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)       # across-spectra step failures
    started: str = ""

    @property
    def succeeded(self) -> list:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list:
        return [r for r in self.results if not r.ok]

    def table_names(self) -> list:
        names = []
        for r in self.results:
            for n in r.tables:
                if n not in names:
                    names.append(n)
        return names + [n for n in self.tables if n not in names]

    def table(self, name: str) -> list:
        """Rows of table ``name`` -- one per spectrum's row, each with a leading ``spectrum`` --
        or the across-spectra table of that name."""
        if name in self.tables:
            return [dict(r) for r in self.tables[name]]
        rows = []
        for r in self.results:
            for row in r.tables.get(name, []):
                rows.append({"spectrum": r.label, **row})
        return rows

    def to_csv(self, name: str, path=None) -> str:
        """Table ``name`` as CSV text; also written to ``path`` if given."""
        rows = self.table(name)
        if not rows:
            raise WorkflowError(f"No table called {name!r}; the tables are {self.table_names()}.")
        columns: list[str] = []
        for row in rows:
            for k in row:
                if k not in columns:
                    columns.append(k)
        buffer = _stdio.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
        text = buffer.getvalue()
        if path:
            with open(os.path.expanduser(str(path)), "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
        return text

    def log_text(self) -> str:
        """The whole record: the workflow, then what happened to each spectrum, then the
        across-spectra steps -- enough to repeat the analysis."""
        lines = [f"openNMR workflow run, {self.started}", self.workflow.describe(), ""]
        for r in self.results:
            lines += [r.log_text(), ""]
        if self.log or self.errors:
            lines.append("Across the spectra:")
            lines += ["  " + l if l[:1].isdigit() else l for l in self.log]
            lines += [f"  Stopped: {e}" for e in self.errors]
        return "\n".join(lines).rstrip() + "\n"


def run_workflow(workflow: Workflow, spectrum: NMRSpectrum, *, label: str | None = None, load_kwargs=None,
                 materialiser=None, include_batch: bool = False, stop=None) -> WorkflowResult:
    """Run ``workflow`` on one spectrum (steps that work across spectra are skipped unless
    ``include_batch``, which runs them on this one spectrum alone).

    ``load_kwargs`` : how the spectrum was opened (the GUI passes its session's); default: its proc
    number and pseudo-2D choice. ``materialiser`` : the GUI's hook, ``f(ctx) -> spectrum``, that
    applies ``ctx.recipe`` itself instead of re-reading. ``stop`` : a callable returning True to stop
    before the next step.
    """
    started = time.time()
    ctx = WorkflowContext(spectrum, label=label or "", load_kwargs=load_kwargs, materialiser=materialiser)
    result = WorkflowResult(label=ctx.label, workflow=workflow.to_dict(), source_path=spectrum.metadata.source_path)
    enabled = [(n, s) for n, s in enumerate(workflow.steps, 1) if s.enabled]
    for n, step in enabled:
        if step.type.batch and not include_batch:
            continue
        if stop is not None and stop():
            result.error, result.failed_step = "stopped by the user", n
            break
        ctx.step_number = n
        ctx.log.append(f"{n}. {step.describe()}")
        mark = len(ctx.log)
        try:
            if step.type.batch:
                bctx = BatchContext([_as_result(ctx, result)])
                step.type.run(bctx, step.params)
                for name, rows in bctx.tables.items():
                    ctx.add_rows(name, rows)
                ctx.fits.update(bctx.fits)
                ctx.log.extend(bctx.log)
            else:
                step.type.run(ctx, step.params)
        except StepError as exc:
            result.error, result.failed_step = str(exc), n
        except WorkflowError as exc:
            result.error, result.failed_step = str(exc), n
        except Exception as exc:  # noqa: BLE001 -- one spectrum failing must not hide the others
            result.error, result.failed_step = f"{type(exc).__name__}: {exc}", n
            result.error_detail = traceback.format_exc()
        ctx.log[mark:] = ["  " + l for l in ctx.log[mark:]]
        if result.error:
            result.error = f"step {n} ({step.describe()}): {result.error}"
            break
    if not result.error:
        # Steps that only change the processing build nothing until the end: do it now, so a
        # spectrum that cannot be re-processed is reported rather than silently left as it was.
        last = enabled[-1][0] if enabled else 0
        try:
            result.spectrum = ctx.current()
        except WorkflowError as exc:
            result.error, result.failed_step = f"step {last} ({workflow.steps[last - 1].describe()}): {exc}", last
        except Exception as exc:  # noqa: BLE001
            result.error, result.failed_step = f"step {last}: {type(exc).__name__}: {exc}", last
            result.error_detail = traceback.format_exc()
    else:
        result.spectrum = ctx._spectrum
    result.tables, result.fits = ctx.tables, ctx.fits
    result.recipe = dict(ctx.recipe)
    result.processed = bool(ctx.changed or ctx.slice_spec or ctx.post_ops or ctx.source_replaced)
    result.recipe_changes = {k: copy.deepcopy(ctx.recipe.get(k)) for k in ctx.changed}
    result.log, result.warnings = ctx.log, ctx.warnings
    result.seconds = time.time() - started
    return result


def _as_result(ctx, result) -> "WorkflowResult":
    result.tables, result.fits = ctx.tables, ctx.fits
    try:
        result.spectrum = ctx.current()
    except Exception:  # noqa: BLE001
        result.spectrum = None
    return result


def run_many(workflow: Workflow, spectra, *, labels=None, load_kwargs=None, materialiser=None,
             progress=None, stop=None) -> BatchResult:
    """Run ``workflow`` on every spectrum, then its 'across spectra' steps on the ones that ran.

    ``spectra`` : NMRSpectrum objects or ``(label, spectrum)`` pairs. ``progress`` : ``f(done, total,
    label)`` called before each spectrum. ``load_kwargs`` / ``materialiser`` : a list (one per spectrum)
    or a function of the spectrum's position, or None.
    """
    items = [s if isinstance(s, tuple) else (None, s) for s in spectra]
    if labels:
        items = [(labels[i], s) for i, (_l, s) in enumerate(items)]
    batch = BatchResult(workflow=workflow, started=_dt.datetime.now().strftime("%d %b %Y %H:%M:%S"))

    def per(value, i):
        if value is None:
            return None
        return value(i) if callable(value) and not isinstance(value, dict) else \
            (value[i] if isinstance(value, (list, tuple)) else value)

    for i, (label, spec) in enumerate(items):
        if stop is not None and stop():
            break
        if progress:
            progress(i, len(items), label or _label_of(spec))
        res = run_workflow(workflow, spec, label=label, load_kwargs=per(load_kwargs, i),
                           materialiser=materialiser(i) if callable(materialiser) else None, stop=stop)
        batch.results.append(res)
    if progress:
        progress(len(items), len(items), "")
    bctx = BatchContext(batch.succeeded)
    for n, step in enumerate(workflow.steps, 1):
        if not (step.enabled and step.type.batch):
            continue
        bctx.log.append(f"{n}. {step.describe()}")
        mark = len(bctx.log)
        try:
            step.type.run(bctx, step.params)
            bctx.log[mark:] = ["  " + l for l in bctx.log[mark:]]
        except WorkflowError as exc:
            batch.errors.append(f"step {n} ({step.describe()}): {exc}")
        except Exception as exc:  # noqa: BLE001
            batch.errors.append(f"step {n} ({step.describe()}): {type(exc).__name__}: {exc}")
    batch.tables, batch.fits, batch.spectra = bctx.tables, bctx.fits, bctx.spectra
    batch.log, batch.warnings = bctx.log, bctx.warnings
    return batch


# ============================================================
# The library of saved workflows
# ============================================================

def library_dir() -> str:
    """Where saved workflows live: ``~/.opennmr/workflows`` (or ``$OPENNMR_WORKFLOW_DIR``)."""
    path = os.environ.get("OPENNMR_WORKFLOW_DIR") or os.path.join(os.path.expanduser("~"), ".opennmr", "workflows")
    return path


def _library_file(name: str) -> str:
    from ..io.history import safe_folder_name
    return os.path.join(library_dir(), safe_folder_name(name) + ".json")


def list_workflows() -> list:
    """Names of the saved workflows, alphabetically."""
    folder = library_dir()
    if not os.path.isdir(folder):
        return []
    names = []
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, fn), encoding="utf-8") as handle:
                names.append(str(json.load(handle).get("name") or fn[:-5]))
        except (OSError, ValueError):
            continue
    return sorted(set(names), key=str.lower)


def save_workflow(workflow: Workflow, name: str | None = None) -> str:
    """Save ``workflow`` to the library (replacing one of the same name); returns the file path."""
    if name:
        workflow.name = name
    if not workflow.name.strip():
        raise WorkflowError("Give the workflow a name before saving it.")
    os.makedirs(library_dir(), exist_ok=True)
    path = _library_file(workflow.name)
    workflow.save(path)
    return path


def load_workflow(name: str) -> Workflow:
    """A saved workflow, by name."""
    path = _library_file(name)
    if not os.path.isfile(path):
        raise WorkflowError(f"There is no saved workflow called {name!r}. Saved: {list_workflows()}.")
    return Workflow.load(path)


def delete_workflow(name: str) -> None:
    """Delete a saved workflow (the file only; nothing else is touched)."""
    path = _library_file(name)
    if not os.path.isfile(path):
        raise WorkflowError(f"There is no saved workflow called {name!r}.")
    os.remove(path)


def rename_workflow(old: str, new: str) -> Workflow:
    """Rename a saved workflow."""
    if not new.strip():
        raise WorkflowError("The new name is empty.")
    if new.strip() != old.strip() and new in list_workflows():
        raise WorkflowError(f"A workflow called {new!r} already exists.")
    wf = load_workflow(old)
    delete_workflow(old)
    wf.name = new.strip()
    save_workflow(wf)
    return wf


# ============================================================
# Starting points
# ============================================================

def _tpl_broaden_fit() -> Workflow:
    return Workflow("Line-broaden, zero-fill and fit", [
        Step("line_broadening", {"lb_hz": 10.0}),
        Step("zero_fill", {"points": 65536}),
        Step("fit_peaks", {"peaks": "pseudo_voigt shift=0 fwhm=1", "fit_regions": "", "baseline_regions": "",
                           "positive_only": True}),
    ], description="Add line broadening, zero-fill, then fit one peak. Edit the peaks to suit your spectrum.")


def _tpl_slice_integrate_fit() -> Workflow:
    return Workflow("Slice, baseline, integrate, fit across spectra", [
        Step("extract_slice", {"slice": 1, "axis": "f1"}),
        Step("baseline", {"method": "polynomial", "degree": 2, "regions": ""}),
        Step("integrate", {"regions": "-5 to 5", "subtract_baseline": False, "baseline_regions": "",
                           "noise_region": "", "method": "trapezoid"}),
        Step("fit_across", {"table": "integrals", "row": 1, "x_source": "order", "model": "inversion_recovery"}),
    ], description="Take one slice of each spectrum, baseline-correct it, integrate it, then fit the "
                   "integrals against spectrum order. Set the regions and model.")


def _tpl_t1_series() -> Workflow:
    return Workflow("Pseudo-2D T1", [
        Step("integrate_series", {"regions": "-5 to 5", "subtract_baseline": True}),
        Step("fit_curve", {"table": "integral_series", "x_source": "auto", "model": "inversion_recovery"}),
    ], description="Integrate every slice of an inversion-recovery series and fit the build-up.")


TEMPLATES = {
    "Line-broaden, zero-fill and fit": _tpl_broaden_fit,
    "Slice, baseline, integrate, fit across spectra": _tpl_slice_integrate_fit,
    "Pseudo-2D T1": _tpl_t1_series,
}


def template_names() -> list:
    return list(TEMPLATES)


def workflow_from_template(name: str) -> Workflow:
    """A fresh copy of a starting-point workflow."""
    try:
        return TEMPLATES[name]()
    except KeyError:
        raise WorkflowError(f"No template called {name!r}; the templates are {template_names()}.") from None
