# services/side_channel_core/tests/unit/test_graph_models_from.py
"""A graph job overlays another project's runs (models_from), reads a run at its own epoch (array_epoch.per_model),
and heads its legend, with an entry of two lines for two bit-identical runs (owner 2026-10-31)."""

from pathlib import Path

import pytest

from services.graph_manager.graph_job_validator import (
    GraphJobValidationError,
    array_epoch_of,
    validate_graph_job,
)


def _job(**extra):
    job = {"id": 5, "name": "j", "type": "model_overlay", "enabled": True, "metric": "mean_attack_rank_curve",
           "source": "cross_validation", "models": ["mine", "theirs"], "processes": ["validation"],
           "output_file_name": "j"}
    job.update(extra)
    return job


def test_models_from_names_runs_of_the_job():
    job = validate_graph_job(_job(models_from={"Other": ["theirs"]}))
    assert job["models_from"] == {"Other": ["theirs"]}
    assert validate_graph_job(_job())["models_from"] == {}
    with pytest.raises(GraphJobValidationError, match="not in the job's models"):
        validate_graph_job(_job(models_from={"Other": ["nobody"]}))
    with pytest.raises(GraphJobValidationError, match="under two projects"):
        validate_graph_job(_job(models_from={"A": ["theirs"], "B": ["theirs"]}))


def test_bind_models_reads_each_run_from_its_own_project(tmp_path, monkeypatch):
    from services.graph_manager import graph_manager as gm

    own, other = tmp_path / "own", tmp_path / "other"
    registries = {own: {"aa": {"model_name": "mine", "status": "DONE", "env": "dev"}},
                  other: {"bb": {"model_name": "theirs", "status": "DONE", "env": "dev"}}}
    monkeypatch.setattr(gm, "get_project_config", lambda name, validate_data=False: {"project": {"root": str(other)}})
    monkeypatch.setattr(gm, "load_registry", lambda root, heal=False: registries[Path(root)])
    monkeypatch.setattr(gm, "_load_mapping", lambda root: {h: e["model_name"] for h, e in registries[Path(root)].items()})
    manager = gm.GraphManager.__new__(gm.GraphManager)
    manager.cfg = {"project": {"root": str(own)}, "env": "dev"}
    monkeypatch.setenv("ENV", "dev")

    job = manager.bind_models(validate_graph_job(_job(models_from={"Other": ["theirs"]})))

    assert job["models"] == ["mine", "theirs"]
    assert [run.get("project") for run in manager._bound] == [None, "Other"]
    assert manager.model_root("mine") == own / "artifacts/dev/generated_models/mine"
    assert manager.model_root("theirs") == other / "artifacts/dev/generated_models/theirs"


def test_per_model_reads_that_run_at_its_epoch_and_the_others_at_the_job_s():
    job = validate_graph_job(_job(array_epoch={"mode": "latest", "per_model": {"theirs": 75}}))
    assert array_epoch_of(job, "theirs")["mode"] == "selected" and array_epoch_of(job, "theirs")["epoch"] == "75"
    assert array_epoch_of(job, "mine")["mode"] == "latest"
    with pytest.raises(GraphJobValidationError, match="is an epoch"):
        validate_graph_job(_job(array_epoch={"mode": "latest", "per_model": {"theirs": 0}}))
    with pytest.raises(GraphJobValidationError, match="per_model goes with"):
        validate_graph_job(_job(array_epoch={"mode": "overlay", "epochs": ["1"], "per_model": {"theirs": 75}}))


def test_legend_title_frame_and_an_entry_of_two_lines(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from services.graph_manager.plotters import _finalize_axes

    pair = {"label": "both", "color": "#74C476", "linestyle": "-", "width": 3.0,
            "pair": {"color": "#00441B", "dashes": [1.6, 0.9], "width": 3.0}}
    job = validate_graph_job(_job(legend={"enabled": True, "position": "top-left", "anchor": [-1.0, 1.0], "frame": False,
                                          "title": "Legend", "handle_length": 2.4, "mode": "custom",
                                          "entries": [pair, {"label": "note", "color": "none"}]}))
    assert job["legend"]["entries"][0]["pair"]["dashes"] == [1.6, 0.9]
    fig, ax = plt.subplots()
    _finalize_axes(ax, job=job, context={}, default_title="", default_x_label="", default_y_label="")
    legend = ax.get_legend()
    assert legend.get_title().get_text() == "Legend" and not legend.get_frame_on()
    assert [t.get_text() for t in legend.get_texts()] == ["both", "note"]
    fig.canvas.draw()
    handle_lines = [a for a in legend.findobj(matplotlib.lines.Line2D) if a.get_xydata().size]
    colours = {a.get_color() for a in handle_lines}
    assert {"#74C476", "#00441B", "black"} <= colours          # the two lines and the slash between them
    fig.savefig(tmp_path / "legend.svg")
    plt.close(fig)

    with pytest.raises(GraphJobValidationError, match="pair is"):
        validate_graph_job(_job(legend={"entries": [{"label": "x", "pair": {"hatch": "//"}}]}))


def _facet(**legend):
    return {"id": 3, "name": "f", "panels": [{"file_id": 1, "address": "jobs/job_001_a/a.svg"},
                                             {"file_id": 2, "address": "jobs/job_002_b/b.svg"},
                                             {"file_id": 3, "address": "jobs/job_003_c/c.svg", "orientation": "portrait"}],
            "arrangement": {"mode": "horizontal", "order": [1, 2, 3]}, "panel_height": 5.0,
            "legend": {"enabled": True, "mode": "custom", "position": "bottom", "columns": 3, **legend},
            "text_rules": [{"target": "legend_text", "bold": True, "font": {"family": "Latin Modern Roman", "size": 15}}]}


def test_a_facet_legend_lies_over_the_panels_named_and_draws_a_job_legend_s_entries():
    import matplotlib

    matplotlib.use("Agg")
    from services.graph_manager.faceting import FacetValidationError, _figure, build_layout, place_panels, validate_facet

    entries = [{"label": "solid", "color": "#6BAED6", "linestyle": "-", "width": 3.0},
               {"label": "dashed", "color": "#08306B", "dashes": [2.2, 1.2], "width": 3.0},
               {"label": "both", "color": "#74C476", "linestyle": "-", "width": 3.0,
                "pair": {"color": "#00441B", "dashes": [1.6, 0.9], "width": 3.0}},
               {"label": "hatched", "color": "0.55", "hatch": "////"}, {"label": "note", "color": "none"}]
    facet = validate_facet(_facet(over=[1, 2], entries=entries, handle_length=2.6))
    panels = place_panels(facet)
    for panel, aspect in zip(panels, (1.3, 1.3, 0.5)):
        panel.aspect, panel.orientation = aspect, ("landscape" if aspect > 1 else "portrait")
    layout = build_layout(facet, panels)
    a, b = layout.boxes[0], layout.boxes[1]
    assert layout.legend["anchor"][0] == pytest.approx((a[0] + b[0] + b[2]) / 2.0)
    assert min(box[1] for box in layout.boxes) > layout.legend["anchor"][1]          # under the panels
    figure = _figure(layout)
    figure.canvas.draw()
    drawn = figure.legends[0]
    assert [t.get_text() for t in drawn.get_texts()] == ["solid", "dashed", "both", "hatched", "note"]
    colours = {line.get_color() for line in drawn.findobj(matplotlib.lines.Line2D) if line.get_xydata().size}
    assert {"#74C476", "#00441B", "black"} <= colours
    matplotlib.pyplot.close(figure)

    with pytest.raises(FacetValidationError, match="names a file_id not drawn"):
        validate_facet(_facet(over=[9], entries=entries))


def test_a_facet_s_frame_lies_inside_its_margin_and_the_legend_aligns_to_the_edge_of_its_panels():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.patches import Rectangle

    from services.graph_manager.faceting import FacetValidationError, _figure, build_layout, place_panels, validate_facet

    raw = _facet(over=[1, 2], align="left", entries=[{"label": "solid", "color": "red", "linestyle": "-"}])
    raw["frame"] = {"width": 0.8, "color": "0.3"}
    raw["export"] = {"margin": 0.1}
    facet = validate_facet(raw)
    panels = place_panels(facet)
    for panel, aspect in zip(panels, (1.3, 1.3, 0.5)):
        panel.aspect, panel.orientation = aspect, ("landscape" if aspect > 1 else "portrait")
    layout = build_layout(facet, panels)
    assert layout.legend["anchor"][0] == pytest.approx(layout.boxes[0][0])
    figure = _figure(layout)
    frames = [a for a in figure.artists if isinstance(a, Rectangle)]
    assert len(frames) == 1 and frames[0].get_linewidth() == 0.8
    x0, y0 = frames[0].get_xy()
    assert x0 * layout.width == pytest.approx(0.05) and y0 * layout.height == pytest.approx(0.05)
    matplotlib.pyplot.close(figure)

    raw["frame"] = {"thickness": 1}
    with pytest.raises(FacetValidationError, match="frame is"):
        validate_facet(raw)
    raw.pop("frame")
    raw["legend"]["align"] = "middle"
    with pytest.raises(FacetValidationError, match="align"):
        validate_facet(raw)


def test_a_heat_map_s_group_names_take_their_own_size():
    job = validate_graph_job(_job(plot_type="heatmap", metric="stable_rank1_trace", source="key_recovery",
                                  style={"heatmap": {"row_groups": True, "group_size": 10.5}}))
    assert job["style"]["heatmap"]["group_size"] == 10.5
    assert validate_graph_job(_job(plot_type="heatmap", metric="stable_rank1_trace", source="key_recovery",
                                   style={"heatmap": {}}))["style"]["heatmap"]["group_size"] == 0.0


def test_a_facet_key_takes_its_line_spacing_and_a_tick_at_every_step():
    from services.graph_manager.faceting import validate_facet

    facet = validate_facet(_facet(line_spacing=1.4, entries=[{"label": "x", "color": "0.85"}],
                                  colormap={"name": "turbo", "limits": [0, 5000], "step": 1000}))
    assert facet["legend"]["line_spacing"] == 1.4 and facet["legend"]["colormap"]["step"] == 1000.0


def test_x_zero_plain_prints_the_origin_as_0_and_keeps_the_step_s_decimals():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from services.graph_manager.plot_style import apply_axes_style

    job = validate_graph_job(_job(style={"axes": {"x_limits": [0, 0.01], "x_step": 0.005, "x_zero_plain": True}}))
    fig, ax = plt.subplots()
    apply_axes_style(ax, job)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels() if 0 <= t.get_position()[0] <= 0.01]
    assert labels == ["0", "0.005", "0.010"]
    plt.close(fig)
