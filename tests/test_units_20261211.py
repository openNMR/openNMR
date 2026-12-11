"""ppm / Hz / kHz / mm conversions (opennmr.core.units) never raise and never
give a wrong number: a missing or degenerate scale is None."""
import math

import numpy as np
import pytest

from opennmr.core import units
from opennmr.core.spectrum import NMRAxis


def _axis(n=101, sfo1=400.0, with_hz=True, with_ppm=True):
    ppm = np.linspace(10.0, -10.0, n)
    return NMRAxis(kind="frequency", ppm=ppm if with_ppm else None,
                   hz=ppm * sfo1 if with_hz else None)


def test_hz_per_ppm_from_axis_arrays_beats_sfo1():
    # referencing has moved the axis: the arrays, not sfo1, define the scale
    assert units.hz_per_ppm(_axis(sfo1=500.0), sfo1=400.0) == pytest.approx(500.0)


def test_hz_per_ppm_falls_back_to_sfo1_for_ppm_only_axis():
    assert units.hz_per_ppm(_axis(with_hz=False), sfo1=400.0) == pytest.approx(400.0)
    assert units.hz_per_ppm(_axis(with_hz=False), sfo1=None) is None


def test_hz_per_ppm_ignores_nan_edges():
    ax = _axis()
    ax.hz = ax.hz.copy(); ax.hz[0] = np.nan
    assert units.hz_per_ppm(ax) == pytest.approx(400.0)


def test_hz_per_ppm_degenerate_axis_is_none_not_nan():
    ax = NMRAxis(kind="frequency", ppm=np.zeros(5), hz=np.zeros(5))
    assert units.hz_per_ppm(ax) is None


def test_hz_per_mm_one_h():
    # 1H, 42.577 MHz/T, 10 G/cm = 0.1 T/m -> 4.2577 MHz/m = 4257.7 Hz/mm
    assert units.hz_per_mm(42.577e6, 10.0) == pytest.approx(4257.7, rel=1e-4)


@pytest.mark.parametrize("gamma", [-4.31726881729937e6, -8.46545e6])  # 15N, 29Si
def test_hz_per_mm_negative_gamma_is_positive(gamma):
    assert units.hz_per_mm(gamma, 10.0) > 0


@pytest.mark.parametrize("gamma,grad", [(None, 10), (42e6, None), (0, 10), (42e6, 0),
                                         (float("nan"), 10), (42e6, float("inf"))])
def test_hz_per_mm_unusable_inputs_are_none(gamma, grad):
    assert units.hz_per_mm(gamma, grad) is None


def test_axis_values_ppm_only_axis_gives_hz_via_sfo1():
    ax = _axis(with_hz=False)
    hz = units.axis_values(ax, "hz", sfo1=400.0)
    assert hz is not None and hz[0] == pytest.approx(4000.0)
    assert units.axis_values(ax, "hz", sfo1=None) is None      # no field: refuse, don't raise


def test_axis_values_hz_only_axis_gives_ppm():
    ax = _axis(with_ppm=False)
    ppm = units.axis_values(ax, "ppm", sfo1=400.0)
    assert ppm[0] == pytest.approx(10.0)


def test_axis_values_mm_needs_scale_and_follows_hz_direction():
    ax = _axis()
    assert units.axis_values(ax, "mm") is None
    scale = units.hz_per_mm(-4.3e6, 10.0)          # a negative-gamma nucleus
    mm = units.axis_values(ax, "mm", mm_scale=scale)
    hz = units.axis_values(ax, "hz")
    assert np.all(np.sign(mm[1:] - mm[:-1]) == np.sign(hz[1:] - hz[:-1]))


def test_index_axis_is_none():
    assert units.axis_values(NMRAxis(kind="index", index=np.arange(4)), "hz", sfo1=400.0) is None


def test_convert_roundtrip_and_missing_scale():
    assert units.convert(2.0, "ppm", "hz", hz_per_ppm_value=400.0) == pytest.approx(800.0)
    assert units.convert(800.0, "hz", "ppm", hz_per_ppm_value=400.0) == pytest.approx(2.0)
    assert units.convert(1.0, "khz", "hz") == pytest.approx(1000.0)
    assert units.convert(1.0, "ppm", "hz") is None
    assert units.convert(1.0, "mm", "hz") is None
    assert units.convert(1.0, "furlong", "hz") is None


def test_delta_in_all_units():
    out = units.delta_in_all_units(-0.5, "ppm", 400.0, 4000.0)
    assert out["hz"] == pytest.approx(200.0) and out["mm"] == pytest.approx(0.05)
    assert "mm" not in units.delta_in_all_units(1.0, "hz", 400.0, None)
    assert units.delta_in_all_units(float("nan"), "ppm", 400.0, None) == {}
    assert units.delta_in_all_units(1.0, "ppm", None, None) == {"ppm": 1.0}
