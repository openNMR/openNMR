"""
Axis-unit conversions -- ppm, Hz, kHz and (for imaging data) mm -- in one
place, so the canvas, the measurement tools and a notebook all convert the
same way and none of them can raise or divide by zero on an awkward axis.

Rules every function here follows:

* **Never raises** for a missing or degenerate input; it returns ``None``
  ("this cannot be expressed in that unit") and the caller falls back or
  greys the option out. A freeze or a wrong number is worse than a refusal.
* **Only finite, non-zero scale factors** are used. A NaN, an infinity, a
  zero or a missing gradient / gyromagnetic ratio gives ``None``.
* **Position scale is always positive.** Gyromagnetic ratios of 15N, 29Si,
  17O, 89Y, 109Ag, 3He, 9Be... are negative; ``hz_per_mm`` takes the
  magnitude, so the mm axis runs the same way as the Hz axis for every
  nucleus (the sign of gamma decides the sense of the frequency offset, not
  the length of the sample).

Hz per ppm is taken from the axis's own ppm and Hz arrays when it has both
(this is the field *after* any referencing), else from the spectrometer
frequency ``sfo1`` (MHz) -- a simulated axis carries ppm only.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["UNITS", "hz_per_ppm", "hz_per_mm", "axis_values", "convert", "delta_in_all_units"]

#: The display units, in menu order.
UNITS = ("ppm", "hz", "khz", "mm")

#: 1 G = 1e-4 T and 1 cm = 1e-2 m, so 1 G/cm = 1e-2 T/m.
_T_PER_M_PER_G_PER_CM = 1.0e-2


def _good(value) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v != 0.0


def hz_per_ppm(axis=None, sfo1: float | None = None) -> float | None:
    """Hz per ppm: from ``axis``'s own ppm/Hz arrays if it has both and they
    span a range, else ``sfo1`` (MHz). ``None`` if neither is usable."""
    if axis is not None and getattr(axis, "ppm", None) is not None and getattr(axis, "hz", None) is not None:
        ppm = np.asarray(axis.ppm, dtype=float)
        hz = np.asarray(axis.hz, dtype=float)
        if ppm.size >= 2 and hz.size == ppm.size:
            # End-to-end, using the finite ends only (a NaN padded edge must
            # not poison the scale).
            ok = np.isfinite(ppm) & np.isfinite(hz)
            if np.count_nonzero(ok) >= 2:
                p, h = ppm[ok], hz[ok]
                span_ppm, span_hz = float(p[-1] - p[0]), float(h[-1] - h[0])
                if _good(span_ppm) and _good(span_hz):
                    return abs(span_hz / span_ppm)
    return abs(float(sfo1)) if _good(sfo1) else None


def hz_per_mm(gamma_hz_per_t: float | None, gradient_g_per_cm: float | None) -> float | None:
    """Hz per mm for an imaging gradient: ``|gamma| * G``.

    ``gamma_hz_per_t`` is gamma/2π in Hz/T (42.577e6 for 1H), the unit
    :func:`opennmr.core.registry.find_gamma` returns; ``gradient_g_per_cm``
    the applied gradient in G/cm. Spelled in separate steps so the
    conversion can be checked at a glance: G/cm -> T/m -> Hz/m -> Hz/mm."""
    if not (_good(gamma_hz_per_t) and _good(gradient_g_per_cm)):
        return None
    t_per_m = abs(float(gradient_g_per_cm)) * _T_PER_M_PER_G_PER_CM
    hz_per_m = abs(float(gamma_hz_per_t)) * t_per_m
    hz_per_mm_value = hz_per_m * 1.0e-3
    return hz_per_mm_value if _good(hz_per_mm_value) else None


def axis_values(axis, unit: str, sfo1: float | None = None,
                mm_scale: float | None = None):
    """``axis``'s values in ``unit`` as a float array, or ``None`` if they
    cannot be expressed that way (an index/time axis; ``"mm"`` without a
    usable ``mm_scale``; Hz/kHz with neither Hz values nor a field).

    ``mm_scale`` is Hz per mm (see :func:`hz_per_mm`)."""
    unit = str(unit).lower()
    if unit not in UNITS or axis is None or getattr(axis, "kind", None) != "frequency":
        return None
    ppm = None if axis.ppm is None else np.asarray(axis.ppm, dtype=float)
    hz = None if axis.hz is None else np.asarray(axis.hz, dtype=float)
    scale = hz_per_ppm(axis, sfo1)
    if unit == "ppm":
        if ppm is not None:
            return ppm
        return hz / scale if (hz is not None and scale) else None
    if hz is None:
        if ppm is None or not scale:
            return None
        hz = ppm * scale
    if unit == "hz":
        return hz
    if unit == "khz":
        return hz / 1000.0
    return hz / mm_scale if _good(mm_scale) else None


def convert(value, source: str, target: str, *, hz_per_ppm_value: float | None = None,
            mm_scale: float | None = None):
    """Convert a position or width ``value`` between ``UNITS``. ``None`` if
    the needed scale is missing -- never a silent wrong number."""
    source, target = str(source).lower(), str(target).lower()
    if source not in UNITS or target not in UNITS:
        return None
    to_hz = {"hz": 1.0, "khz": 1000.0, "ppm": hz_per_ppm_value, "mm": mm_scale}[source]
    from_hz = {"hz": 1.0, "khz": 1000.0, "ppm": hz_per_ppm_value, "mm": mm_scale}[target]
    if not (_good(to_hz) and _good(from_hz)):
        return None
    return np.asarray(value, dtype=float) * float(to_hz) / float(from_hz) \
        if not np.isscalar(value) else float(value) * float(to_hz) / float(from_hz)


def delta_in_all_units(delta: float, unit: str, hz_per_ppm_value: float | None,
                       mm_scale: float | None) -> dict:
    """A separation ``delta`` (in display ``unit``) as every unit that can
    be stated, as non-negative numbers. Empty if ``delta`` or the scale of
    ``unit`` is unusable."""
    if not math.isfinite(float(delta)):
        return {}
    hz = convert(abs(float(delta)), unit, "hz", hz_per_ppm_value=hz_per_ppm_value, mm_scale=mm_scale)
    if hz is None:
        # Only ppm/Hz relationships with no field: report the unit itself.
        if unit == "ppm":
            return {"ppm": abs(float(delta))}
        return {}
    out = {"hz": hz, "khz": hz / 1000.0}
    if _good(hz_per_ppm_value):
        out["ppm"] = hz / float(hz_per_ppm_value)
    if _good(mm_scale):
        out["mm"] = hz / float(mm_scale)
    return out
