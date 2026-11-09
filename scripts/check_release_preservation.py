"""Verify unchanged scientific syntax and frozen third-party/non-code payloads."""

from pathlib import Path
import argparse
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def tree(path, replacements=None):
    node = ast.parse(path.read_text(encoding="utf-8"))
    if replacements:

        class PresentationOnly(ast.NodeTransformer):
            def visit_Constant(self, value):
                if isinstance(value.value, str):
                    text = value.value
                    for old, new in replacements.items():
                        text = text.replace(old, new)
                    return ast.copy_location(ast.Constant(text), value)
                return value

        node = PresentationOnly().visit(node)
    return ast.dump(node, include_attributes=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = args.baseline / "software/uniform_tissue_workbench"
    after = ROOT / "software/uniform_tissue_workbench"
    maintenance = {"_version.py", "desktop_experience.py", "desktop_workflow.py"}
    presentation = {
        "slicer_regions.py": {
            "Auto Uniform: anatomical regions": "Rosales: anatomical regions"
        },
        "slicer_pipeline.py": {
            "Auto Uniform: tissues and FLAIR": "Rosales: tissues and FLAIR"
        },
        "research.py": {
            "<title>Auto Uniform research</title>": "<title>Rosales research</title>"
        },
    }
    title_only = []
    scientific = []
    resources = []
    files = lambda root: {
        p.relative_to(root)
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert files(before) == files(after), "Backend inventory changed"
    for name in sorted(files(before)):
        a, b = before / name, after / name
        if name.as_posix() in maintenance:
            continue
        if name.suffix == ".py" and "vendor" not in name.parts:
            if name.as_posix() in presentation:
                replacements = presentation[name.as_posix()]
                assert tree(a, replacements) == tree(b), str(name)
                title_only.append(
                    dict(
                        path=name.as_posix(),
                        permitted_literal_replacements=replacements,
                    )
                )
            else:
                assert tree(a) == tree(b), str(name)
                scientific.append(name.as_posix())
        else:
            assert a.read_bytes() == b.read_bytes(), str(name)
            resources.append(name.as_posix())
    result = dict(
        status="passed",
        baseline_version=ast.literal_eval(
            ast.parse((before / "_version.py").read_text()).body[-1].value
        ),
        software_version=ast.literal_eval(
            ast.parse((after / "_version.py").read_text()).body[-1].value
        ),
        scientific_Python_syntax_trees_identical=scientific,
        frozen_vendor_and_resources_byte_identical=resources,
        presentation_title_only_modules=title_only,
        maintenance_modules_excluded=sorted(maintenance),
        model_weights_preprocessing_refinement_or_default_precision_changed=False,
        fresh_neural_inference_executed=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                status="passed",
                scientific_modules=len(scientific),
                frozen_resources=len(resources),
            )
        )
    )


if __name__ == "__main__":
    main()
