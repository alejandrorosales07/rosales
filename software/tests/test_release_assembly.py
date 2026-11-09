"""Reject mixed-version release files before touching the desktop payload."""

from pathlib import Path
import importlib.util
import pytest

ROOT = Path(__file__).resolve().parents[2]


def packager():
    spec = importlib.util.spec_from_file_location(
        "rosales_packager_probe", ROOT / "scripts/package_desktop.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("inventory", [(), ("old",), ("current", "old")])
def test_mixed_or_missing_wheel_refused_before_desktop_mutation(tmp_path, inventory):
    module = packager()
    module.ROOT = tmp_path
    dist = tmp_path / "software/dist"
    dist.mkdir(parents=True)
    names = {
        "current": "auto_uniform_tissue_workbench-"
        + module.VERSION
        + "-py3-none-any.whl",
        "old": "auto_uniform_tissue_workbench-0.24.2-py3-none-any.whl",
    }
    for name in inventory:
        (dist / names[name]).touch()
    with pytest.raises(ValueError, match="do not mix release versions"):
        module.prepare()
    assert not (tmp_path / "SlicerAutoUniform").exists()


def test_one_matching_wheel_is_selected(tmp_path):
    module = packager()
    expected = tmp_path / (
        "auto_uniform_tissue_workbench-" + module.VERSION + "-py3-none-any.whl"
    )
    expected.touch()
    assert module.release_wheel(tmp_path) == expected
