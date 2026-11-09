#!/usr/bin/env bash
set -euo pipefail
task_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
task_slicer="${AU_SLICER:-}"
if [[ -z "$task_slicer" && $# -gt 0 ]]; then task_slicer="$1"; shift; fi
if [[ -z "$task_slicer" ]]; then task_slicer="$(command -v Slicer || true)"; fi
if [[ -z "$task_slicer" || ! -x "$task_slicer" ]]; then
    echo 'Run: bash launch_auto_uniform.sh /absolute/path/to/Slicer' >&2
    exit 1
fi
exec "$task_slicer" --additional-module-paths "$task_dir/AutoUniform" --python-script "$task_dir/Start_Auto_Uniform.py" "$@"
