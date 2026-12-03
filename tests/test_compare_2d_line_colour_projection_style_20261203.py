"""Compare with several 2Ds (overlay and side by side): contour line width and
colour changes in Plot Style reach the plot, "Lines on this plot" restyles
the contours, and the projections keep their style (user report, 2026-12-03).

Before: a contour width / colour edit only rebuilt a single 2D or DOSY plot,
so a Compare overlay or panel set kept the old look; Lines only knew ``Line2D``
artists (contours are not); an overlay redraw dropped its projections; and
projection styling existed only for one 2D."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.contour import ContourSet  # noqa: E402

from opennmr.gui.widgets.canvas import MplCanvas  # noqa: E402
from opennmr.plotting import lines as pl, twod  # noqa: E402

from test_compare_2d import _spectrum  # noqa: E402
from test_gui import qapp  # noqa: F401,E402 -- fixture


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _widths(ax):
    return [float(c.get_linewidth()[0]) for c in ax.collections if isinstance(c, ContourSet)]


def _spectra():
    return [_spectrum(0.0), _spectrum(0.3)]


# --- plotting layer -------------------------------------------------------
def test_overlay_contours_follow_their_labelled_line_in_apply_line_styles():
    fig, ax = twod.overlay_plot(_spectra(), labels=["a", "b"], contour_linewidth=0.8)
    assert _widths(ax) == [pytest.approx(0.8)] * 2
    names = {info["name"] for info in pl.data_lines(fig)}
    assert {"a", "b"} <= names
    pl.apply_line_styles(fig, scale=2.0)
    assert _widths(ax) == [pytest.approx(1.6)] * 2
    pl.apply_line_styles(fig, overrides={"label:a": {"linewidth": 3.0}})
    a_width, b_width = _widths(ax)
    assert a_width == pytest.approx(3.0) and b_width == pytest.approx(0.8)
    pl.apply_line_styles(fig)                       # no overrides: exactly undone
    assert _widths(ax) == [pytest.approx(0.8)] * 2


def test_overlay_contour_linestyle_override_and_undo():
    fig, ax = twod.overlay_plot(_spectra(), labels=["a", "b"])
    sets = [c for c in ax.collections if isinstance(c, ContourSet)]
    before = sets[0].get_linestyle()
    pl.apply_line_styles(fig, overrides={"label:a": {"linestyle": ":"}})
    assert sets[0].get_linestyle() != before
    assert sets[1].get_linestyle() == before
    pl.apply_line_styles(fig)
    assert sets[0].get_linestyle() == before


def test_overlay_projection_style_per_strip():
    style = {"f2": {"linewidth": 2.5, "linestyle": "--"}, "f1": {"visible": False}}
    fig, ax = twod.overlay_plot(_spectra(), show_projections=True, colours=["tab:red", "tab:blue"],
                                projection_style=style)
    strips = ax.opennmr_projection_axes
    assert strips["f1"] is None and strips["f2"] is not None
    lines = strips["f2"].lines
    assert [l.get_linewidth() for l in lines] == [2.5, 2.5]
    assert all(l.get_linestyle() == "--" for l in lines)
    assert [l.get_color() for l in lines] == ["tab:red", "tab:blue"]      # contour colours kept


def test_overlay_projection_style_colour_and_size():
    fig, ax = twod.overlay_plot(_spectra(), show_projections=True,
                                projection_style={"f1": {"color": "green", "size": 1.0}})
    assert {l.get_color() for l in ax.opennmr_projection_axes["f1"].lines} == {"green"}
    with pytest.raises(ValueError, match="Unknown projection_style"):
        twod.overlay_plot(_spectra(), show_projections=True, projection_style={"f1": {"colour": "g"}})


def test_multi_plot_panels_expose_projection_axes_and_style_and_lines():
    fig = plt.figure()
    _fig, axes = twod.multi_plot(_spectra(), fig=fig, titles=["a", "b"], show_projections=True,
                                 contour_linewidth=0.9,
                                 projection_style={"f2": {"color": "crimson", "linewidth": 2.0}})
    for ax in axes:
        strips = ax.opennmr_projection_axes
        assert strips["f2"] is not None and strips["f2"].lines[0].get_color() == "crimson"
    pl.apply_line_styles(fig, overrides={"label:b": {"linewidth": 2.2}})
    assert _widths(axes[0]) == [pytest.approx(0.9)] * len(_widths(axes[0]))
    assert all(w == pytest.approx(2.2) for w in _widths(axes[1]))


def test_notebook_overlay_has_linewidth_and_projections():
    from opennmr.notebook import two_d as td
    assert "show_projections" in td.NMR2D_overlay_plot.__code__.co_varnames
    assert "contour_linewidth" in td.NMR2D_overlay_plot.__code__.co_varnames
    assert "projection_style" in td.NMR2D_overlay_plot.__code__.co_varnames


# --- canvas (what Plot Style drives) ---------------------------------------
def test_contour_linewidth_change_rebuilds_an_overlay_and_keeps_zoom_and_projections(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_overlay(_spectra(), labels=["a", "b"], projections=True)
    canvas.ax.set_xlim(7, 3)
    canvas.set_style(contour_linewidth=2.0)
    assert _widths(canvas.ax) == [pytest.approx(2.0)] * 2
    assert canvas.ax.get_xlim() == pytest.approx((7, 3))
    assert canvas._proj_axes["f1"] is not None and canvas._proj_axes["f2"] is not None
    # strips follow the contour width and keep each spectrum's colour
    colours = [l.get_color() for l in canvas._proj_axes["f2"].lines]
    assert len(set(colours)) == 2
    assert all(l.get_linewidth() == pytest.approx(2.0) for l in canvas._proj_axes["f2"].lines)


def test_contour_linewidth_change_rebuilds_panels(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_panels(_spectra(), labels=["a", "b"], layout="row", projections=True)
    canvas.set_style(contour_linewidth=1.7)
    assert len(canvas._panel_axes) == 2
    for ax in canvas._panel_axes:
        assert all(w == pytest.approx(1.7) for w in _widths(ax))
        assert ax.opennmr_projection_axes["f2"] is not None


def test_contour_colour_change_rebuilds_panels(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_panels(_spectra(), labels=["a", "b"], layout="row")
    canvas.set_style(contour_colour="crimson")
    import matplotlib.colors as mc
    for ax in canvas._panel_axes:
        sets = [c for c in ax.collections if isinstance(c, ContourSet)]
        assert sets and all(tuple(s.get_edgecolor()[0][:3]) == pytest.approx(mc.to_rgb("crimson"))
                            for s in sets[:1])


def test_series_colour_change_reaches_overlay_contours_legend_and_projections(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_overlay(_spectra(), labels=["a", "b"], projections=True)
    canvas.set_series_style("0", colour="#ff0000")
    import matplotlib.colors as mc
    first = [c for c in canvas.ax.collections if isinstance(c, ContourSet)][0]
    assert tuple(first.get_edgecolor()[0][:3]) == pytest.approx(mc.to_rgb("#ff0000"))
    assert canvas._proj_axes["f2"].lines[0].get_color() == "#ff0000"
    assert mc.to_hex(canvas.ax.get_legend().get_lines()[0].get_color()) == "#ff0000"


def test_trace_colour_does_not_repaint_overlay_legend_or_projections(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_overlay(_spectra(), labels=["a", "b"], projections=True)
    before = [l.get_color() for l in canvas._proj_axes["f2"].lines]
    canvas.set_style(trace_color="#00aa00")
    assert [l.get_color() for l in canvas._proj_axes["f2"].lines] == before


def test_projection_style_on_an_overlay_and_on_panels_redraws_keeping_zoom(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_overlay(_spectra(), labels=["a", "b"], projections=True)
    canvas.ax.set_xlim(8, 2)
    canvas.set_projection_style("f2", linewidth=3.0, linestyle="--")
    assert all(l.get_linewidth() == 3.0 and l.get_linestyle() == "--"
               for l in canvas._proj_axes["f2"].lines)
    assert canvas.ax.get_xlim() == pytest.approx((8, 2))
    canvas.set_projection_style("f1", visible=False)
    assert canvas._proj_axes["f1"] is None
    canvas.reset_projection_style()
    assert canvas._proj_axes["f1"] is not None

    canvas.show_2d_panels(_spectra(), labels=["a", "b"], layout="row", projections=True)
    canvas.set_projection_style("f2", color="purple")
    assert all(ax.opennmr_projection_axes["f2"].lines[0].get_color() == "purple"
               for ax in canvas._panel_axes)
    assert canvas._projection_dimension_of(canvas._panel_axes[1].opennmr_projection_axes["f2"]) == "f2"


def test_lines_scale_and_override_reach_overlay_contours_in_the_canvas(qapp):  # noqa: F811
    canvas = MplCanvas()
    canvas.show_2d_overlay(_spectra(), labels=["a", "b"])
    canvas.set_style(line_width_scale=2.0)
    canvas.canvas.draw()                      # Lines are applied as the figure draws
    assert _widths(canvas.ax) == [pytest.approx(1.6)] * 2
    canvas.set_style(line_width_scale=1.0, line_overrides={"label:a": {"linewidth": 2.4}})
    canvas.canvas.draw()
    a_width, b_width = _widths(canvas.ax)
    assert a_width == pytest.approx(2.4) and b_width == pytest.approx(0.8)
    # a later contour-width change keeps the typed width on "a"
    canvas.set_style(contour_linewidth=1.2)
    canvas.canvas.draw()
    a_width, b_width = _widths(canvas.ax)
    assert a_width == pytest.approx(2.4) and b_width == pytest.approx(1.2)
