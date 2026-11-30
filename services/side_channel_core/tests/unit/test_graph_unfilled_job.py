# services/side_channel_core/tests/unit/test_graph_unfilled_job.py
"""A new project's graph_config.yaml holds the blueprint's empty job 0: drawing another job must not fail on it,
and asking for the empty job itself says it is not filled in."""

import pytest
import yaml

from services.graph_manager.graph_job_validator import (
    GraphJobValidationError,
    get_graph_job_by_id,
    validate_graph_jobs,
)

BLUEPRINT = "services/side_channel_core/config/blueprint/graph_config.yaml"
FILLED = {"id": 1, "name": "one_run", "type": "model_overlay", "mode": "auto", "enabled": True,
          "source": "attack_metrics", "metric": "mean_attack_rank_curve", "plot_type": "line",
          "models": ["some_run"], "processes": ["test"], "array_epoch": {"mode": "latest"},
          "output_file_name": "one_run", "export": {"formats": ["svg"]}}


def _blueprint_job0():
    jobs = yaml.safe_load(open(BLUEPRINT, encoding="utf-8"))["jobs"]
    return next(j for j in jobs if j["id"] == 0)


def test_another_job_is_drawn_while_job_0_is_the_blueprints_template():
    job = get_graph_job_by_id([_blueprint_job0(), FILLED], 1)
    assert job["id"] == 1 and job["models"] == ["some_run"]


def test_asking_for_the_template_job_says_it_is_not_filled_in():
    with pytest.raises(GraphJobValidationError, match="not filled in yet"):
        get_graph_job_by_id([_blueprint_job0(), FILLED], 0)


def test_a_filled_job_with_an_error_is_still_refused():
    broken = {**FILLED, "id": 2, "processes": []}
    with pytest.raises(GraphJobValidationError):
        validate_graph_jobs([_blueprint_job0(), FILLED, broken], target_id=1)
