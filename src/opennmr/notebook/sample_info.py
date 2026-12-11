"""
Sample information -- any facts about a sample that are not in the data:
composition, synthesis temperature, annealing time, concentration, solvent...

Each experiment carries a small table of ``name`` / ``value`` rows the user
fills in (a name and a value, any text -- put the unit in the name, e.g.
``Synthesis temperature (°C)``). It is shown beside the title, can be copied
from one experiment to another (and edited afterwards), and is shown beside
each spectrum in Compare, in that spectrum's colour.

Where it is kept (the same places as the title/notes, never in the vendor's
own files except a sidecar next to them):

* an experiment on disk: the ``sample_info`` entry of its
  ``opennmr_metadata.json``;
* a spectrum with nothing on disk (simulation, derived): ``metadata.raw``
  for the session.

Notebook::

    from opennmr import notebook as nb
    nb.set_sample_info(spectrum, [("Composition", "Na2MnFe(CN)6"),
                                  ("Synthesis temperature (°C)", "80")])
    nb.get_sample_info(spectrum)              # [("Composition", "Na2Mn..."), ...]
    nb.copy_sample_info(source, target)       # then edit the copy
    nb.sample_info_text(spectrum)             # "Composition: Na2Mn...\\nSynthesis..."
    nb.sample_info_table([spec1, spec2])      # a comparison table, one row each
"""

from __future__ import annotations

import os

from ..io import persistence as io_persistence

__all__ = ["SUGGESTED_PARAMETERS", "sample_info", "set_sample_info", "sample_info_location",
           "copy_sample_info", "sample_info_text", "sample_info_table", "clean_rows",
           "add_parameter", "known_parameter_names"]

#: Offered in the GUI's "Add parameter" list. Not a restriction: any name works.
SUGGESTED_PARAMETERS = (
    "Composition", "Synthesis temperature (°C)", "Time (h)", "Concentration (M)",
    "Processing temperature (°C)", "Annealing time (h)", "Atmosphere", "Solvent", "pH",
    "Pressure (bar)", "Mass (mg)", "Batch", "Date", "State of charge (%)", "Cycle number",
)

_KEY = "sample_info"


def clean_rows(rows) -> list[tuple[str, str]]:
    """``rows`` (pairs or ``{"name", "value"}`` dicts) as a list of
    ``(name, value)`` string pairs: whitespace trimmed, rows with no name and
    no value dropped, and a repeated name keeps its first row (later ones are
    ignored -- one value per parameter)."""
    out, seen = [], set()
    for row in rows or ():
        if isinstance(row, dict):
            name, value = row.get("name", ""), row.get("value", "")
        else:
            try:
                name, value = row
            except (TypeError, ValueError):
                continue
        name = " ".join(str(name if name is not None else "").split())
        value = str(value if value is not None else "").strip()
        if not name and not value:
            continue
        key = name.casefold()
        if name and key in seen:
            continue
        if name:
            seen.add(key)
        out.append((name, value))
    return out


def _on_disk(meta) -> bool:
    return bool(meta.source_path) and meta.vendor != "derived" and os.path.exists(meta.source_path)


def sample_info(spectrum) -> list[tuple[str, str]]:
    """The ``(name, value)`` rows of ``spectrum``'s sample information
    (``[]`` if none). Read from disk each call so an edit made elsewhere
    (another session, a script) shows."""
    meta = spectrum.metadata
    if _on_disk(meta):
        saved = io_persistence.load_sample_info_sidecar(meta.source_path)
        if saved is not None:
            return clean_rows(saved)
    return clean_rows((meta.raw or {}).get(_KEY))


def sample_info_location(spectrum) -> str:
    """Where :func:`set_sample_info` keeps ``spectrum``'s sample
    information, in words."""
    meta = spectrum.metadata
    if _on_disk(meta):
        return io_persistence.metadata_sidecar_path(meta.source_path)
    return "this session only (nothing on disk)"


def set_sample_info(spectrum, rows) -> str:
    """Replace ``spectrum``'s sample information with ``rows`` and return
    where it went. Also mirrored in ``metadata.raw`` so a session without
    write access (a read-only data folder) still shows it. Raises
    ``OSError`` if the sidecar cannot be written (the session copy is kept)."""
    cleaned = clean_rows(rows)
    meta = spectrum.metadata
    meta.raw[_KEY] = [{"name": n, "value": v} for n, v in cleaned]
    if _on_disk(meta):
        io_persistence.save_sample_info_sidecar(meta.source_path, meta.raw[_KEY])
    return sample_info_location(spectrum)


def add_parameter(spectrum, name: str, value: str = "") -> list[tuple[str, str]]:
    """Add (or, if ``name`` is already there, set) one parameter; returns the new rows."""
    rows = [(n, v) for n, v in sample_info(spectrum)]
    key = " ".join(str(name).split()).casefold()
    for i, (n, _v) in enumerate(rows):
        if n.casefold() == key:
            rows[i] = (n, str(value).strip())
            break
    else:
        rows.append((name, value))
    set_sample_info(spectrum, rows)
    return sample_info(spectrum)


def copy_sample_info(source, target, *, names=None, overwrite: bool = False) -> list[tuple[str, str]]:
    """Copy ``source``'s sample information onto ``target`` (which can then
    be edited freely -- it is a copy, not a link).

    ``names`` : copy only these parameters (default: all). ``overwrite`` :
    replace the value of a parameter ``target`` already has; by default the
    target's own value is kept and only missing parameters are added.
    Returns ``target``'s rows afterwards."""
    wanted = None if names is None else {" ".join(str(n).split()).casefold() for n in names}
    rows = sample_info(target)
    index = {n.casefold(): i for i, (n, _v) in enumerate(rows)}
    for name, value in sample_info(source):
        if wanted is not None and name.casefold() not in wanted:
            continue
        if name.casefold() in index:
            if overwrite:
                rows[index[name.casefold()]] = (rows[index[name.casefold()]][0], value)
        else:
            index[name.casefold()] = len(rows)
            rows.append((name, value))
    set_sample_info(target, rows)
    return sample_info(target)


def sample_info_text(spectrum, separator: str = ": ") -> str:
    """The rows as ``name: value`` lines (``""`` if none)."""
    return "\n".join(f"{n}{separator}{v}" if n else v for n, v in sample_info(spectrum))


def known_parameter_names(spectra=()) -> list[str]:
    """Every parameter name already used on ``spectra``, in first-seen order,
    then the suggestions not yet used -- what an "Add parameter" list shows."""
    seen, out = set(), []
    for spectrum in spectra:
        for name, _value in sample_info(spectrum):
            if name and name.casefold() not in seen:
                seen.add(name.casefold()); out.append(name)
    for name in SUGGESTED_PARAMETERS:
        if name.casefold() not in seen:
            seen.add(name.casefold()); out.append(name)
    return out


def sample_info_table(spectra, labels=None) -> dict:
    """A comparison across ``spectra``: ``{"labels", "parameters", "rows"}``
    with ``rows[i][j]`` the value of ``parameters[j]`` for spectrum ``i``
    (``""`` where it has none). Parameters in first-seen order; a parameter
    that is the same in every spectrum is flagged in ``"constant"`` (a set
    of names) so a display can dim what does not distinguish them."""
    infos = [dict((n.casefold(), (n, v)) for n, v in sample_info(s) if n) for s in spectra]
    parameters, keys = [], []
    for info in infos:
        for key, (name, _v) in info.items():
            if key not in keys:
                keys.append(key); parameters.append(name)
    rows = [[info.get(key, ("", ""))[1] for key in keys] for info in infos]
    constant = {parameters[j] for j in range(len(keys))
                if len(rows) > 1 and len({row[j] for row in rows}) == 1 and rows[0][j] != ""}
    if labels is None:
        labels = [f"Spectrum {i + 1}" for i in range(len(rows))]
    return {"labels": list(labels), "parameters": parameters, "rows": rows, "constant": constant}
