"""
The order of an analysis, and the one question that opens every fit:
*is there already a fit here, and if not, what do I start from?*

**Order.** :data:`STEPS` is the order the work goes in. The last step is
always rendering the figure with the settings and styling asked for, so
nothing done after the figure is drawn is missing from it, and a figure is
never drawn from a stale intermediate. :func:`order_problems` says which
earlier steps are missing or out of date for a step you are about to do;
:func:`render_is_current` says whether a drawn figure still reflects the
latest processing and fit.

**Fit start.** Every fit (peaks, integrals, a lineshape panel, a curve) opens
with the same three options, whatever the experiment, in the same words:

* *Use the fit already made on this dataset* -- present only if there is one;
* *New fit* -- start from the panel's own automatic starting values;
* *New fit, starting from another dataset's fit* -- present only if some other
  open dataset has one.

:func:`fit_start_options` returns exactly those options for a spectrum, and
:func:`describe_fit` the one-line summary shown beside them.

Notebook::

    from opennmr.notebook import fit_workflow as fw
    fw.fit_start_options(spectrum, others=[(label, other), ...], kind="peaks")
    fw.order_problems(done={"load", "process"}, about_to="fit")
"""

from __future__ import annotations

__all__ = ["STEPS", "STEP_LABELS", "order_problems", "next_step", "render_is_current",
           "has_fit", "describe_fit", "fit_start_options", "FIT_KINDS"]

#: The order of an analysis. ``render`` is last, always.
STEPS = ("load", "process", "regions", "fit", "export", "render")

STEP_LABELS = {
    "load": "Load the data",
    "process": "Process it (phase, baseline, reference)",
    "regions": "Choose the regions or peaks",
    "fit": "Fit or integrate",
    "export": "Export the fitted values or integrals",
    "render": "Render the figure with the chosen style",
}

#: ``kind`` -> where a fit of that kind is kept in ``metadata.raw``.
FIT_KINDS = ("peaks", "integrals", "curve", "csa", "quadrupolar", "jcoupling", "czjzek",
             "combined", "pnmr", "simpson")


def next_step(done) -> str | None:
    """The first step of :data:`STEPS` not in ``done`` (``None`` when all are)."""
    done = set(done or ())
    return next((s for s in STEPS if s not in done), None)


def order_problems(done, about_to: str, *, needs_regions: bool = True) -> list[str]:
    """Plain sentences naming the steps before ``about_to`` that are not in
    ``done`` (``[]`` when it is fine to go on). ``regions`` is only required
    when ``needs_regions``; ``export`` is never required before ``render``
    (a figure does not need its numbers saved first)."""
    if about_to not in STEPS:
        raise ValueError(f"Unknown step {about_to!r}; the steps are {', '.join(STEPS)}.")
    done = set(done or ())
    problems = []
    for step in STEPS[: STEPS.index(about_to)]:
        if step in done or step == "export":
            continue
        if step == "regions" and not needs_regions:
            continue
        problems.append(f"{STEP_LABELS[step]} first.")
    return problems


def render_is_current(rendered_at, *, processed_at=None, fitted_at=None, style_at=None) -> bool:
    """Whether a figure drawn at ``rendered_at`` (any comparable stamp: a
    counter or a time) reflects the latest processing, fit and style change.
    A figure never drawn is never current."""
    if rendered_at is None:
        return False
    return all(stamp is None or stamp <= rendered_at for stamp in (processed_at, fitted_at, style_at))


def _fits(spectrum) -> dict:
    raw = getattr(getattr(spectrum, "metadata", None), "raw", None) or {}
    return raw.get("fits") if isinstance(raw.get("fits"), dict) else {}


def has_fit(spectrum, kind: str) -> bool:
    """Whether ``spectrum`` already carries a fit of ``kind``."""
    raw = getattr(getattr(spectrum, "metadata", None), "raw", None) or {}
    if kind in ("peaks", "integrals"):
        results = raw.get("slice_fit_results")
        if not results or not isinstance(results[0], dict):
            return False
        first = results[0]
        if kind == "peaks":
            return "popt" in first or "r_squared" in first
        return "regions" in first
    if kind == "curve":
        return bool(raw.get("relaxation_fit_results"))
    return kind in _fits(spectrum)


def describe_fit(spectrum, kind: str) -> str:
    """A one-line summary of ``spectrum``'s ``kind`` fit (``""`` if none):
    what it is and how many slices/peaks it covers."""
    if not has_fit(spectrum, kind):
        return ""
    raw = spectrum.metadata.raw
    if kind in ("peaks", "integrals"):
        results = raw["slice_fit_results"]
        noun = "peak fit" if kind == "peaks" else "integrals"
        return f"{noun} of {len(results)} slice(s)" if len(results) != 1 else f"{noun} of 1 slice"
    if kind == "curve":
        results = raw["relaxation_fit_results"]
        return f"curve fit of {len(results)} peak(s)"
    return f"{kind} fit"


def fit_start_options(spectrum, others=(), kind: str = "peaks") -> list[dict]:
    """The options that open a fit of ``kind`` on ``spectrum``.

    ``others`` : ``[(label, spectrum), ...]`` the other open datasets.
    Returns dicts ``{"key", "label", "source"}`` in the order shown, ``key``
    one of ``"existing"``, ``"new"``, ``"from"``; ``source`` is the index in
    ``others`` for ``"from"`` (else ``None``). ``"new"`` is always present
    and is the default when nothing else is."""
    options = []
    if spectrum is not None and has_fit(spectrum, kind):
        options.append({"key": "existing", "source": None,
                        "label": f"Use the fit already made on this dataset ({describe_fit(spectrum, kind)})"})
    options.append({"key": "new", "source": None, "label": "New fit"})
    for i, (label, other) in enumerate(others):
        if other is spectrum or not has_fit(other, kind):
            continue
        options.append({"key": "from", "source": i,
                        "label": f"New fit, starting from {label} ({describe_fit(other, kind)})"})
    return options
