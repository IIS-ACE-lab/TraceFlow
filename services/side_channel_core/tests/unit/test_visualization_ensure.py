# services/side_channel_core/tests/unit/test_visualization_ensure.py
"""_ensure_visualization_cfg takes a project's visualization block from master.yaml; without a project name,
the project is master.yaml's default_project (never a hard-coded name)."""

import yaml

from services.visualization.utils.ensure import _ensure_visualization_cfg


def _master(tmp_path, monkeypatch):
    master = {
        "project": [
            {"name": "PROJECT_A", "visualization": {"clearml": {"enabled": False, "scope": "global"}}},
            {"name": "PROJECT_B", "visualization": {"clearml": {"enabled": True, "scope": "local"}}},
        ],
        "default_project": "PROJECT_B",
    }
    path = tmp_path / "master.yaml"
    path.write_text(yaml.safe_dump(master))
    monkeypatch.setenv("SCC_MASTER_YAML", str(path))


def test_a_named_project_gets_its_own_visualization_block(tmp_path, monkeypatch):
    _master(tmp_path, monkeypatch)
    cfg = _ensure_visualization_cfg({"visualization": {"stale": True}}, "PROJECT_A")
    assert cfg["visualization"] == {"clearml": {"enabled": False, "scope": "global"}}


def test_without_a_project_name_the_default_project_is_used(tmp_path, monkeypatch):
    _master(tmp_path, monkeypatch)
    for missing in (None, "", "  "):
        cfg = _ensure_visualization_cfg({"visualization": {"stale": True}}, missing)
        assert cfg["visualization"] == {"clearml": {"enabled": True, "scope": "local"}}


def test_an_unknown_project_keeps_the_run_config_as_it_is(tmp_path, monkeypatch):
    _master(tmp_path, monkeypatch)
    cfg = _ensure_visualization_cfg({"visualization": {"kept": True}}, "NO_SUCH_PROJECT")
    assert cfg["visualization"] == {"kept": True}
