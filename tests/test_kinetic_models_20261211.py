"""The kinetic equation library, the forgiving equation parser and the
name-based start values (opennmr.notebook.kinetic_models /
opennmr.processing.relaxation)."""
import numpy as np
import pytest

from opennmr.notebook import kinetic_models as km
from opennmr.processing import relaxation as pr

#: key -> (true parameters, x values). Chosen so the curve is well determined.
_TRUTH = {
    "zero_order": ({"C0": 10.0, "k": 0.5}, np.linspace(0, 15, 30)),
    "first_order": ({"C0": 8.0, "k": 0.3}, np.linspace(0, 12, 30)),
    "first_order_offset": ({"Cinf": 1.0, "C0": 6.0, "k": 0.4}, np.linspace(0, 12, 30)),
    "first_order_growth": ({"Pinf": 5.0, "k": 0.25}, np.linspace(0, 20, 30)),
    "second_order": ({"C0": 2.0, "k": 0.4}, np.linspace(0, 20, 30)),
    "nth_order": ({"C0": 2.0, "n": 2.0, "k": 0.3}, np.linspace(0, 12, 30)),
    "consecutive_intermediate": ({"A0": 5.0, "k1": 0.8, "k2": 0.2}, np.linspace(0, 20, 40)),
    "consecutive_product": ({"A0": 5.0, "k1": 0.8, "k2": 0.2}, np.linspace(0, 25, 40)),
    "reversible": ({"Atot": 4.0, "kf": 0.6, "kr": 0.2}, np.linspace(0, 12, 30)),
    "parallel_first_order": ({"A1": 3.0, "k1": 1.5, "A2": 2.0, "k2": 0.1}, np.linspace(0, 30, 50)),
    "autocatalytic": ({"k1": 0.01, "k2": 0.5, "A0": 1.0}, np.linspace(0, 20, 40)),
    "avrami": ({"Xinf": 1.0, "k": 0.1, "n": 2.0}, np.linspace(0.5, 30, 40)),
    "avrami_lag": ({"Xinf": 1.0, "k": 0.1, "t0": 3.0, "n": 2.0}, np.linspace(0.5, 35, 50)),
    "logistic": ({"A": 3.0, "k": 0.8, "xc": 8.0}, np.linspace(0, 20, 40)),
    "gompertz": ({"A": 3.0, "k": 0.7, "xc": 6.0}, np.linspace(0, 20, 40)),
    "contracting_area": ({"k": 0.05}, np.linspace(0, 25, 30)),
    "contracting_sphere": ({"k": 0.05}, np.linspace(0, 25, 30)),
    "jander": ({"k": 0.02}, np.linspace(0, 45, 30)),
    "parabolic": ({"k": 0.1}, np.linspace(0, 10, 30)),
    "pseudo_second_order": ({"k": 0.05, "qe": 4.0}, np.linspace(0, 40, 30)),
    "higuchi": ({"k": 1.5}, np.linspace(0, 16, 30)),
    "peppas": ({"k": 0.8, "n": 0.6}, np.linspace(0.5, 16, 30)),
    "michaelis_menten": ({"Vmax": 5.0, "Km": 2.0}, np.linspace(0.2, 20, 30)),
    "hill": ({"Vmax": 5.0, "K": 3.0, "h": 2.0}, np.linspace(0.3, 12, 30)),
    "langmuir": ({"qmax": 4.0, "K": 0.5}, np.linspace(0.1, 12, 30)),
    "arrhenius": ({"k298": 3.0e-3, "Ea": 6.0e4}, np.linspace(280, 360, 25)),
    "eyring": ({"dH": 6.0e4, "dS": -40.0}, np.linspace(280, 360, 25)),
    "vant_hoff": ({"dH": -4.0e4, "dS": -80.0}, np.linspace(280, 360, 25)),
    "vft": ({"A": 0.5, "B": 800.0, "T0": 150.0}, np.linspace(220, 340, 30)),
    "power_law": ({"a": 2.0, "n": 1.5}, np.linspace(0.5, 10, 25)),
    "linear": ({"m": 2.0, "c": 1.0}, np.linspace(0, 10, 25)),
    "stretched_exponential": ({"A": 5.0, "tau": 3.0, "b": 0.7}, np.linspace(0.1, 15, 30)),
}


def _curve(key, truth, x):
    spec = km.kinetic_model_spec(key)
    return spec, spec["func"](np.asarray(x, float), *[truth[n] for n in spec["params"]])


def test_every_model_has_truth_in_this_test():
    assert set(_TRUTH) == set(km.KINETIC_MODELS)


@pytest.mark.parametrize("key", sorted(_TRUTH))
def test_model_curve_is_finite_and_parameters_are_named(key):
    truth, x = _TRUTH[key]
    spec, y = _curve(key, truth, x)
    assert sorted(spec["params"]) == sorted(truth), "the test's parameter names match the model"
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("key", sorted(_TRUTH))
def test_default_start_values_are_inside_the_bounds(key):
    truth, x = _TRUTH[key]
    spec, y = _curve(key, truth, x)
    p0 = spec["p0"](x, y)
    lo, hi = spec["bounds"](x, y)
    assert len(p0) == len(spec["params"]) == len(lo) == len(hi)
    assert all(l <= v <= h for v, l, h in zip(p0, lo, hi))


#: Fits that must recover the truth from *name-based* starts alone, no user
#: guess. (The multi-step models whose parameters are interchangeable, or
#: that need a real guess, are covered below with a stated start.)
_AUTOMATIC = ["zero_order", "first_order", "first_order_offset", "first_order_growth",
              "second_order", "reversible", "parallel_first_order", "avrami", "logistic",
              "gompertz", "contracting_sphere", "parabolic", "pseudo_second_order", "higuchi",
              "peppas", "michaelis_menten", "langmuir", "power_law", "linear",
              "stretched_exponential", "arrhenius"]


@pytest.mark.parametrize("key", _AUTOMATIC)
def test_fit_recovers_truth_from_default_starts(key):
    truth, x = _TRUTH[key]
    spec, y = _curve(key, truth, x)
    fit = pr.fit_relaxation(x, y, custom_model=spec, show_report=False) \
        if "show_report" in pr.fit_relaxation.__code__.co_varnames else pr.fit_relaxation(x, y, custom_model=spec)
    for name, value in truth.items():
        assert fit["params"][name] == pytest.approx(value, rel=5e-2, abs=1e-6), (key, name)


@pytest.mark.parametrize("key", ["eyring", "vant_hoff", "vft", "hill", "nth_order",
                                 "autocatalytic", "consecutive_intermediate", "consecutive_product",
                                 "avrami_lag", "contracting_area", "jander"])
def test_fit_recovers_truth_from_a_reasonable_guess(key):
    truth, x = _TRUTH[key]
    spec, y = _curve(key, truth, x)
    guess = [truth[n] * f for n, f in zip(spec["params"], [1.3, 0.8, 1.2, 0.9][: len(spec["params"])] * 2)]
    spec = km.kinetic_model_spec(key, p0_overrides=guess)
    fit = pr.fit_relaxation(x, y, custom_model=spec)
    for name, value in truth.items():
        if key == "vft" and name in ("B", "T0"):
            continue   # B and T0 are strongly correlated over a short T range
        assert fit["params"][name] == pytest.approx(value, rel=5e-2), (key, name)


def test_constants_hold_a_parameter_fixed():
    truth, x = _TRUTH["avrami"]
    spec = km.kinetic_model_spec("avrami", constants={"n": 2.0})
    assert "n" not in spec["params"] and spec["constants"] == {"n": 2.0}


def test_unknown_model_names_the_options():
    with pytest.raises(ValueError, match="avrami"):
        km.kinetic_model_spec("nope")


def test_listing_is_complete_and_grouped():
    models = km.list_kinetic_models()
    assert len(models) == len(km.KINETIC_MODELS) >= 30
    assert {m["category"] for m in models} == set(km.CATEGORIES)
    assert all(m["params"] and m["description"] for m in models)
    assert all(m["key"] for m in km.list_kinetic_models("Temperature dependence"))
    assert "k" in km.describe("first_order")


def test_spec_can_be_rebuilt_from_its_equation():
    # fit_results saves a curve fit as {"kind": "equation", ...} and rebuilds it
    spec = km.kinetic_model_spec("avrami")
    again = pr.build_custom_model(spec["rebuild"]["equation"])
    assert again["params"] == spec["params"]


# --- the forgiving parser ------------------------------------------------
@pytest.mark.parametrize("text,params", [
    ("A*exp(-x/T1)+C", ["A", "T1", "C"]),
    ("A*exp(-x/T1)^2 + C", ["A", "T1", "C"]),        # ^ is a power
    ("2x*k", ["k"]),                                   # implicit multiplication
    ("y = A*exp(-k*x)", ["A", "k"]),                   # a leading "y ="
    ("A*exp(−k*x)", ["A", "k"]),                       # a pasted unicode minus
    ("M0*exp(-(x/tau)^beta)", ["M0", "tau", "beta"]),  # beta is a parameter, not the Beta function
    ("A*x^gamma + N", ["A", "gamma", "N"]),
])
def test_parser_is_forgiving(text, params):
    assert pr.build_custom_model(text)["params"] == params


def test_parser_power_means_power():
    spec = pr.build_custom_model("A*x^2")
    assert spec["func"](np.array([3.0]), 2.0)[0] == pytest.approx(18.0)


def test_unbalanced_brackets_still_rejected():
    with pytest.raises(ValueError):
        pr.build_custom_model("A*exp(-x/T1")


def test_check_equation_never_raises_and_explains():
    ok = km.check_equation("A*exp(-k*x)+C")
    assert ok["ok"] and ok["params"] == ["A", "k", "C"] and not ok["error"]
    assert not km.check_equation("")["ok"]
    assert "no 'x'" in km.check_equation("A + B")["error"]
    assert "already known" in km.check_equation("x + 3")["error"]
    assert not km.check_equation("A*exp(-x/T1")["ok"]
    assert km.check_equation("A*e^(-k*x)")["warnings"]          # 'e' is a parameter
    assert km.check_equation("A*x*k", constants={"A": 2.0})["used_constants"] == {"A": 2.0}


# --- name-based starts ---------------------------------------------------
def test_name_kinds():
    assert pr.name_kind("k1") == "rate" and pr.name_kind("T2") == "scale"
    assert pr.name_kind("Ea") == "activation_energy" and pr.name_kind("zzz") == "unknown"


def test_custom_equation_starts_from_the_data_not_ones():
    x = np.linspace(0.01, 50, 40)
    y = 7.0 * np.exp(-0.05 * x) + 1.0
    spec = pr.build_custom_model("A*exp(-k*x)+c")
    a, k, c = spec["p0"](x, y)
    assert a == pytest.approx(np.max(np.abs(y)), rel=1e-6) and k < 1.0 and c == pytest.approx(np.min(y))
    fit = pr.fit_relaxation(x, y, custom_model=spec)
    assert fit["params"]["k"] == pytest.approx(0.05, rel=1e-2)


def test_typed_start_values_still_win():
    spec = pr.build_custom_model("A*exp(-k*x)+c", p0_overrides=[3.0])
    x = np.linspace(0, 5, 10)
    p0 = spec["p0"](x, np.exp(-x))
    assert p0[0] == 3.0 and p0[1] != 1.0
    assert spec["p0"](None, None) == [3.0, 1.0, 1.0]       # no data: defaults, as before
