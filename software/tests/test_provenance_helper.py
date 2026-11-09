import importlib.util, json
from pathlib import Path
import pytest


def module():
    path = Path(__file__).resolve().parents[2] / "make_field_provenance.py"
    spec = importlib.util.spec_from_file_location("provenance_helper", path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_receipt_pair_uses_actual_file_hashes_and_rejects_different_recipe(tmp_path):
    helper = module()
    files = {}
    for key in ["mri", "montage", "electrode-geometry", "boundary-conditions"]:
        p = tmp_path / key
        p.write_bytes(key.encode())
        files[key] = p
    common = sum((["--" + k, str(p)] for k, p in files.items()), []) + [
        "--solver",
        "Analytical_test",
        "--solver-version",
        "1",
        "--components",
        "magnitude",
    ]
    left = tmp_path / "nonlesion.json"
    right = tmp_path / "lesion.json"
    out = tmp_path / "pair.json"
    helper.main(["receipt", *common, "--role", "nonlesion", "--output", str(left)])
    helper.main(["receipt", *common, "--role", "lesion", "--output", str(right)])
    helper.main(
        [
            "pair",
            "--nonlesion",
            str(left),
            "--lesion",
            str(right),
            "--assumption",
            "lesion_model_only",
            "--output",
            str(out),
        ]
    )
    data = json.loads(out.read_text())
    assert data["nonlesion"]["MRI_sha256"] == helper.digest(files["mri"])
    assert data["nonlesion"] == data["lesion"] and data["units"] == "A/m^2"
    other = json.loads(right.read_text())
    other["montage_sha256"] = "0" * 64
    right.write_text(json.dumps(other))
    out.unlink()
    with pytest.raises(SystemExit):
        helper.main(
            [
                "pair",
                "--nonlesion",
                str(left),
                "--lesion",
                str(right),
                "--assumption",
                "lesion_model_only",
                "--output",
                str(out),
            ]
        )
    assert not out.exists()


def test_metadata_helper_never_overwrites_an_existing_file(tmp_path):
    helper = module()
    p = tmp_path / "one"
    p.write_bytes(b"original")
    out = tmp_path / "receipt.json"
    out.write_text("keep")
    args = sum(
        (
            ["--" + k, str(p)]
            for k in ["mri", "montage", "electrode-geometry", "boundary-conditions"]
        ),
        [],
    )
    with pytest.raises(FileExistsError):
        helper.main(
            [
                "receipt",
                *args,
                "--role",
                "nonlesion",
                "--components",
                "magnitude",
                "--solver",
                "test",
                "--solver-version",
                "1",
                "--output",
                str(out),
            ]
        )
    assert out.read_text() == "keep"
