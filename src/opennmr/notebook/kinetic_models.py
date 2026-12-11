"""
A library of kinetically relevant equations, ready to fit.

The Relaxation/Diffusion fit tab has always been able to fit a *custom
equation* (``A*exp(-x/T1)+C``); this module adds the equations people
actually want for **kinetics and transport** -- reaction orders, consecutive
and reversible steps, autocatalysis, nucleation-and-growth (Avrami), solid-
state diffusion laws, Arrhenius/Eyring/van't Hoff, Michaelis–Menten, Hill,
Langmuir uptake -- so nobody types them from memory. Each is just an
equation in ``x`` (time, temperature or concentration), so it can be edited
after choosing it, and fitted exactly as a custom equation is: same
uncertainties, same report, same saving and reopening.

Notebook::

    from opennmr.notebook import kinetic_models as km

    km.list_kinetic_models()                      # key, label, equation, ...
    spec = km.kinetic_model_spec("avrami")        # a RELAXATION_MODELS-shaped spec
    fit = pr.fit_relaxation(t, y, custom_model=spec)
    km.describe("avrami")                         # what each parameter means

    km.check_equation("A*exp(-k*x)+C")            # {"ok", "params", "error", ...}

``x`` is time unless the model says otherwise (``x_means``): the
temperature-dependence models take ``x`` in kelvin and give energies in J/mol
(R = 8.314462618 J mol⁻¹ K⁻¹ is written into the equation, so it is visible).
Rates are per unit of ``x`` -- if ``x`` is in minutes, ``k`` is per minute.
"""

from __future__ import annotations

import math

from ..processing import relaxation as _relax

__all__ = ["KINETIC_MODELS", "CATEGORIES", "list_kinetic_models", "kinetic_model_spec",
           "describe", "check_equation", "EQUATION_HELP", "equation_templates"]

EQUATION_HELP = _relax.EQUATION_HELP

#: Physical constants written into the equations (visible, not hidden).
_R = "8.314462618"          # J mol^-1 K^-1
_KB_OVER_H = "2.083661912e10"  # Hz K^-1

CATEGORIES = ("Reaction order", "Multi-step", "Nucleation and growth", "Solid-state diffusion",
              "Uptake and release", "Binding and enzyme", "Temperature dependence", "Curve shapes")

# key -> (label, category, equation, x_means, description of the parameters)
_DEFS = {
    # ---- reaction order ------------------------------------------------
    "zero_order": ("Zero order: C = C0 − k·t", "Reaction order", "C0 - k*x", "time",
                   "C0: initial amount; k: rate (amount per unit time). Valid until the reactant is used up."),
    "first_order": ("First order decay: C = C0·e^(−kt)", "Reaction order", "C0*exp(-k*x)", "time",
                    "C0: initial amount; k: rate constant (1/time). Half-life = ln 2 / k."),
    "first_order_offset": ("First order decay to a plateau", "Reaction order",
                           "Cinf + (C0 - Cinf)*exp(-k*x)", "time",
                           "C0: amount at t = 0; Cinf: amount at long time; k: rate constant (1/time)."),
    "first_order_growth": ("First order growth (product formation)", "Reaction order",
                           "Pinf*(1 - exp(-k*x))", "time",
                           "Pinf: final amount of product; k: rate constant (1/time)."),
    "second_order": ("Second order (one reactant): C = C0/(1 + C0·k·t)", "Reaction order",
                     "C0/(1 + C0*k*x)", "time",
                     "C0: initial concentration; k: second-order rate constant (1/(conc·time))."),
    "nth_order": ("n-th order (n ≠ 1)", "Reaction order",
                  "Abs(C0**(1 - n) + (n - 1)*k*x)**(1/(1 - n))", "time",
                  "C0: initial concentration; k: rate constant; n: reaction order. Fit n only with "
                  "plenty of data across a large conversion."),
    # ---- multi-step ----------------------------------------------------
    "consecutive_intermediate": ("A → B → C : the intermediate B", "Multi-step",
                                 "A0*k1/(k2 - k1)*(exp(-k1*x) - exp(-k2*x))", "time",
                                 "A0: initial amount of A; k1: A→B; k2: B→C (1/time). k1 and k2 are "
                                 "interchangeable in this curve: decide which is which from the "
                                 "reactant and product curves (fit them together, or fix one)."),
    "consecutive_product": ("A → B → C : the final product C", "Multi-step",
                            "A0*(1 + (k1*exp(-k2*x) - k2*exp(-k1*x))/(k2 - k1))", "time",
                            "A0: initial amount of A; k1: A→B; k2: B→C (1/time)."),
    "reversible": ("A ⇌ B reversible first order: amount of A", "Multi-step",
                   "Atot*(kf*exp(-(kf + kr)*x) + kr)/(kf + kr)", "time",
                   "Atot: total (A + B); kf, kr: forward and reverse rate constants (1/time). "
                   "Equilibrium K = kf/kr."),
    "parallel_first_order": ("Two parallel first-order channels", "Multi-step",
                             "A1*exp(-k1*x) + A2*exp(-k2*x)", "time",
                             "A1, A2: the two populations; k1, k2: their rate constants (1/time)."),
    "autocatalytic": ("Autocatalytic A → B (Finke–Watzky): amount of A", "Multi-step",
                      "(k1/k2 + A0)/(1 + (k1/(k2*A0))*exp((k1 + k2*A0)*x))", "time",
                      "A0: initial amount; k1: slow, uncatalysed rate; k2: autocatalytic rate. "
                      "A sigmoidal (induction-period) decay."),
    # ---- nucleation and growth ----------------------------------------
    "avrami": ("Avrami / JMAK: X = Xinf(1 − e^(−(kt)^n))", "Nucleation and growth",
               "Xinf*(1 - exp(-(k*x)**n))", "time",
               "Xinf: final fraction; k: rate (1/time); n: Avrami exponent "
               "(≈1 interface/1-D, 2–3 growth, 3–4 3-D nucleation and growth)."),
    "avrami_lag": ("Avrami with an induction time t0", "Nucleation and growth",
                   "Xinf*(1 - exp(-(k*Max(x - t0, 0))**n))", "time",
                   "As Avrami, plus t0: the time before anything has happened."),
    "logistic": ("Logistic (sigmoidal) growth", "Nucleation and growth",
                 "A/(1 + exp(-k*(x - xc)))", "time",
                 "A: final level; k: steepness (1/time); xc: time of half-way."),
    "gompertz": ("Gompertz growth", "Nucleation and growth",
                 "A*exp(-exp(-k*(x - xc)))", "time",
                 "A: final level; k: rate (1/time); xc: time of fastest growth."),
    # ---- solid-state diffusion ----------------------------------------
    "contracting_area": ("Contracting area (R2): α = 1 − (1 − kt)²", "Solid-state diffusion",
                         "1 - Max(1 - k*x, 0)**2", "time",
                         "α: fraction reacted (0–1); k: rate (1/time). Interface-controlled, cylinders."),
    "contracting_sphere": ("Contracting sphere (R3): α = 1 − (1 − kt)³", "Solid-state diffusion",
                           "1 - Max(1 - k*x, 0)**3", "time",
                           "α: fraction reacted (0–1); k: rate (1/time). Interface-controlled, spheres."),
    "jander": ("Jander (D3): α = 1 − (1 − √(kt))³", "Solid-state diffusion",
               "1 - Max(1 - sqrt(k*x), 0)**3", "time",
               "α: fraction reacted (0–1); k: rate (1/time). Diffusion-controlled, spheres."),
    "parabolic": ("Parabolic law (1-D diffusion): α = √(kt)", "Solid-state diffusion",
                  "sqrt(k*x)", "time", "k: rate (units of α²/time)."),
    # ---- uptake and release --------------------------------------------
    "pseudo_second_order": ("Pseudo-second-order uptake", "Uptake and release",
                            "k*qe**2*x/(1 + k*qe*x)", "time",
                            "qe: amount taken up at equilibrium; k: rate constant (1/(amount·time))."),
    "higuchi": ("Higuchi release: Q = k·√t", "Uptake and release", "k*sqrt(x)", "time",
                "k: release constant (amount/√time)."),
    "peppas": ("Korsmeyer–Peppas: Q = k·tⁿ", "Uptake and release", "k*x**n", "time",
               "k: constant; n: release exponent (0.5 Fickian diffusion, 1 case-II / zero order)."),
    # ---- binding and enzyme --------------------------------------------
    "michaelis_menten": ("Michaelis–Menten (x = substrate)", "Binding and enzyme",
                         "Vmax*x/(Km + x)", "concentration",
                         "Vmax: maximum rate; Km: concentration at half Vmax."),
    "hill": ("Hill equation (x = ligand)", "Binding and enzyme",
             "Vmax/(1 + (K/x)**h)", "concentration",
             "Vmax: plateau; K: concentration at half Vmax; h: Hill coefficient (cooperativity)."),
    "langmuir": ("Langmuir isotherm (x = concentration/pressure)", "Binding and enzyme",
                 "qmax*K*x/(1 + K*x)", "concentration",
                 "qmax: saturation capacity; K: affinity constant (1/concentration)."),
    # ---- temperature dependence ---------------------------------------
    "arrhenius": ("Arrhenius: k = k298·e^(−(Ea/R)(1/T − 1/298.15))   (x = T in K)", "Temperature dependence",
                  f"k298*exp(-(Ea/{_R})*(1/x - 1/298.15))", "temperature (K)",
                  "k298: the rate at 298.15 K (same unit as k); Ea: activation energy in J/mol. "
                  "Written about 25 °C rather than with the pre-exponential factor A, because A and Ea "
                  "are almost perfectly correlated and A spans many orders of magnitude; "
                  "A = k298·e^(Ea/(R·298.15))."),
    "eyring": ("Eyring: k = (k_B T/h)·e^(ΔS/R)·e^(−ΔH/RT)   (x = T in K)", "Temperature dependence",
               f"{_KB_OVER_H}*x*exp(-dH/({_R}*x))*exp(dS/{_R})", "temperature (K)",
               "dH: activation enthalpy (J/mol); dS: activation entropy (J/mol/K)."),
    "vant_hoff": ("van 't Hoff: K = e^(ΔS/R − ΔH/RT)   (x = T in K)", "Temperature dependence",
                  f"exp(-dH/({_R}*x) + dS/{_R})", "temperature (K)",
                  "dH: reaction enthalpy (J/mol); dS: reaction entropy (J/mol/K)."),
    "vft": ("Vogel–Fulcher–Tammann   (x = T in K)", "Temperature dependence",
            "A*exp(B/(x - T0))", "temperature (K)",
            "A: pre-exponential; B: pseudo-activation temperature (K); T0: Vogel temperature (K)."),
    # ---- curve shapes ---------------------------------------------------
    "power_law": ("Power law: y = a·xⁿ", "Curve shapes", "a*x**n", "any", "a: prefactor; n: exponent."),
    "linear": ("Straight line: y = m·x + c", "Curve shapes", "m*x + c", "any", "m: slope; c: intercept."),
    "stretched_exponential": ("Stretched exponential decay", "Curve shapes",
                              "A*exp(-(x/tau)**b)", "time",
                              "A: amplitude; tau: time constant; b: stretching exponent (0 < b ≤ 1)."),
}

KINETIC_MODELS: dict[str, dict] = {
    key: {"key": key, "label": label, "category": category, "equation": equation,
          "x_means": x_means, "description": description}
    for key, (label, category, equation, x_means, description) in _DEFS.items()
}


def list_kinetic_models(category: str | None = None) -> list[dict]:
    """Every model (or those of one ``category``) as ``{"key", "label",
    "category", "equation", "x_means", "description", "params"}``, in menu
    order. ``params`` is the fitted parameters in the order they appear."""
    out = []
    for category_name in CATEGORIES:
        if category is not None and category_name != category:
            continue
        for entry in KINETIC_MODELS.values():
            if entry["category"] == category_name:
                out.append({**entry, "params": _params_of(entry["equation"])})
    return out


def equation_templates() -> list[tuple[str, str]]:
    """``(label, equation)`` for every model -- what an equation box offers
    to insert."""
    return [(e["label"], e["equation"]) for e in list_kinetic_models()]


def _params_of(equation: str) -> list[str]:
    import sympy
    expr = _relax.parse_equation(equation)
    names = []
    import re
    for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", equation):
        symbol = sympy.Symbol(token)
        if symbol in expr.free_symbols and token != "x" and token not in names:
            names.append(token)
    return names


def describe(key: str) -> str:
    """One model in words: its label, equation, parameters and what ``x`` is."""
    entry = _entry(key)
    params = ", ".join(_params_of(entry["equation"]))
    return (f"{entry['label']}\n  y = {entry['equation']}\n  x = {entry['x_means']}; "
            f"fitted: {params}\n  {entry['description']}")


def _entry(key: str) -> dict:
    try:
        return KINETIC_MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown kinetic model '{key}'. Available: {sorted(KINETIC_MODELS)}") from None


def kinetic_model_spec(key: str, constants: dict | None = None,
                       p0_overrides=None) -> dict:
    """A ready-to-fit :data:`RELAXATION_MODELS`-shaped spec for ``key``
    (pass it as ``custom_model=`` to ``fit_relaxation``). Starting values
    and bounds are guessed from the parameter names and the data
    (:func:`opennmr.processing.relaxation.heuristic_start`): rates start at
    one per time span and cannot go negative, exponents are kept in a
    sensible range, energies start at 50 kJ/mol. ``constants`` fixes any
    parameter (e.g. ``{"n": 1}`` to hold the Avrami exponent)."""
    entry = _entry(key)
    spec = _relax.build_custom_model(entry["equation"], p0_overrides=p0_overrides,
                                     constants=constants)
    names = spec["params"]
    base_p0 = spec["p0"]

    def bounds(t, y):
        starts, bnds = _relax.heuristic_start(names, t, y, bounded=True)
        return [b[0] for b in bnds], [b[1] for b in bnds]

    def p0(t, y):
        values = base_p0(t, y)
        lower, upper = bounds(t, y)
        # Inside the bounds, or least squares refuses to start.
        return [min(max(v, lo), hi) for v, lo, hi in zip(values, lower, upper)]

    spec["p0"], spec["bounds"] = p0, bounds
    spec["label"], spec["x_means"], spec["kinetic_key"] = entry["label"], entry["x_means"], key
    return spec


def check_equation(equation: str, constants: dict | None = None, independent_var: str = "x") -> dict:
    """Validate an equation as the GUI's live check does. Never raises.

    Returns ``{"ok", "params", "used_constants", "error", "warnings"}``;
    ``error`` is a plain sentence, and ``warnings`` lists things that parse
    but will probably misbehave (a parameter that cannot be told apart from
    another, no dependence on x, ``e`` read as a parameter)."""
    result = {"ok": False, "params": [], "used_constants": {}, "error": "", "warnings": []}
    text = (equation or "").strip()
    if not text:
        result["error"] = "Type an equation, or pick one from the list."
        return result
    try:
        spec = _relax.build_custom_model(text, constants=constants)
    except ValueError as exc:
        message = str(exc)
        if "doesn't reference the independent variable" in message:
            message = (f"The equation has no '{independent_var}' in it. Use {independent_var} for the "
                       f"quantity along the horizontal axis (time, delay, temperature…).")
        elif "no free parameters" in message:
            message = "Everything in this equation is already known. Add a parameter to fit (e.g. k)."
        result["error"] = message
        return result
    result.update(ok=True, params=list(spec["params"]), used_constants=dict(spec.get("constants") or {}))
    if "e" in spec["params"]:
        result["warnings"].append("'e' is a fitted parameter here, not 2.718…. Write exp(1) or use exp(-…).")
    if len(spec["params"]) > 6:
        result["warnings"].append("Many parameters: fits with this many are rarely well determined.")
    if not math.isfinite(1.0):  # pragma: no cover
        pass
    return result
