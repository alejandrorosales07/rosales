"""Independent research commands; no additions to the standard analysis job."""

from pathlib import Path


def configure(sub):
    grace = sub.add_parser(
        "grace-research",
        help="Optional atomic T1-only GRACE analysis, CPU research profile",
    )
    for key in ["mri", "weights", "output"]:
        grace.add_argument("--" + key, type=Path, required=True)
    grace.add_argument("--case-name", default="Head")
    grace.add_argument("--threads", type=int, default=4)
    p = sub.add_parser(
        "research",
        help="Optional QC, method agreement, lesion models and simulation comparisons",
    )
    actions = p.add_subparsers(dest="research_action", required=True)
    v = actions.add_parser("verify")
    v.add_argument("case", type=Path)
    for name in [
        "qc",
        "compare",
        "lesions",
        "fields",
        "roast-export",
        "current-density",
    ]:
        command = actions.add_parser(name)
        command.add_argument("--mri", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--resume", action="store_true")
        if name in ["qc", "lesions", "roast-export"]:
            for key in ["labels", "uniform"]:
                command.add_argument("--" + key, type=Path, required=True)
            command.add_argument(
                "--schema", choices=["forknet14", "grace11"], default="forknet14"
            )
        if name == "qc":
            command.add_argument("--regions", type=Path)
        if name == "compare":
            for key in ["a", "b"]:
                command.add_argument("--" + key, type=Path, required=True)
            for key in ["schema-a", "schema-b"]:
                command.add_argument(
                    "--" + key,
                    choices=["forknet14", "grace11", "binary"],
                    required=True,
                )
        if name == "lesions":
            for key in ["lesion", "flair"]:
                command.add_argument("--" + key, type=Path, required=True)
            command.add_argument(
                "--assumption",
                choices=["separate_candidate", "csf_proxy"],
                default="separate_candidate",
            )
            command.add_argument("--acknowledge-csf-proxy", action="store_true")
        if name == "fields":
            for key in ["nonlesion", "lesion", "metadata"]:
                command.add_argument("--" + key, type=Path, required=True)
            choice = command.add_mutually_exclusive_group(required=True)
            choice.add_argument("--roi", type=Path)
            choice.add_argument(
                "--labels", type=Path, help="Use WM, GM and combined-brain ROI presets"
            )
            for key in ["valid-a", "valid-b", "exclude", "regions"]:
                command.add_argument("--" + key, type=Path)
            command.add_argument(
                "--schema", choices=["forknet14", "grace11"], default="forknet14"
            )
        if name == "current-density":
            for key in ["electric-field", "conductivity", "labels", "metadata"]:
                command.add_argument("--" + key, type=Path, required=True)
            command.add_argument("--valid-a", type=Path)
            command.add_argument(
                "--schema", choices=["forknet14", "grace11"], default="forknet14"
            )
        if name == "roast-export":
            command.add_argument("--mapping", type=Path, required=True)


def execute(a):
    from .research import run, verify

    if a.research_action == "verify":
        return verify(a.case)
    operation = a.research_action.replace("-", "_")
    inputs = {"MRI": a.mri}
    settings = {}
    keys = {
        "qc": ["labels", "uniform", "regions"],
        "compare": ["a", "b"],
        "lesions": ["labels", "uniform", "lesion", "flair"],
        "fields": [
            "nonlesion",
            "lesion",
            "metadata",
            "roi",
            "labels",
            "valid_a",
            "valid_b",
            "exclude",
            "regions",
        ],
        "roast_export": ["labels", "uniform", "mapping"],
        "current_density": [
            "electric_field",
            "conductivity",
            "labels",
            "metadata",
            "valid_a",
        ],
    }[operation]
    for key in keys:
        value = getattr(a, key, None)
        if value is not None:
            inputs["FLAIR" if key == "flair" else key] = value
    if operation == "compare":
        settings.update(schema_a=a.schema_a, schema_b=a.schema_b)
    else:
        settings["schema"] = a.schema
    if operation == "lesions":
        if a.assumption == "csf_proxy" and not a.acknowledge_csf_proxy:
            raise ValueError(
                "CSF proxy is an explicit simulation assumption; use --acknowledge-csf-proxy to select it"
            )
        settings["assumption"] = a.assumption
    return run(operation, inputs, settings, a.output, resume=a.resume)
