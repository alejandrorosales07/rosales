"""Format owned Python only and prove that each syntax tree is unchanged."""

from pathlib import Path
import argparse
import ast
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def tree_hash(path):
    return hashlib.sha256(
        ast.dump(
            ast.parse(path.read_text(encoding="utf-8")), include_attributes=False
        ).encode()
    ).hexdigest()


def owned_python():
    return sorted(
        p
        for p in ROOT.rglob("*.py")
        if not any(
            part in {"vendor", "__pycache__", "build", "dist"}
            or part.endswith(".egg-info")
            for part in p.relative_to(ROOT).parts
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = owned_python()
    before = {
        p: (tree_hash(p), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files
    }
    subprocess.run(
        [sys.executable, "-m", "ruff", "format", *map(str, files)], check=True
    )
    changed = []
    for path in files:
        if tree_hash(path) != before[path][0]:
            raise RuntimeError("Formatting changed a syntax tree: " + str(path))
        if hashlib.sha256(path.read_bytes()).hexdigest() != before[path][1]:
            changed.append(path.relative_to(ROOT).as_posix())
    result = dict(
        status="passed",
        files_checked=len(files),
        files_reformatted=changed,
        all_Python_ASTs_unchanged_by_formatting=True,
        frozen_vendor_excluded=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                status="passed",
                files_checked=len(files),
                files_reformatted=len(changed),
            )
        )
    )


if __name__ == "__main__":
    main()
