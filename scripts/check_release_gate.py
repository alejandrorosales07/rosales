"""Reject prior/failed native receipts before a candidate can be packaged."""

from pathlib import Path
import argparse
import json
from package_release import verify_native_record
from package_desktop import VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    valid = dict(
        status="passed",
        exit_code=0,
        software_version=VERSION,
        desktop_payload_sha256="current",
        Slicer_version="5.12.4",
    )
    verify_native_record(valid, VERSION, "current")
    rejected = []
    for key, value in [
        ("status", "failed"),
        ("exit_code", -11),
        ("software_version", "0.24.5"),
        ("desktop_payload_sha256", "old"),
        ("Slicer_version", None),
    ]:
        changed = valid | {key: value}
        try:
            verify_native_record(changed, VERSION, "current")
        except ValueError:
            rejected.append(key)
        else:
            raise AssertionError("Invalid native record was accepted: " + key)
    try:
        verify_native_record({}, VERSION, "current")
    except ValueError:
        rejected.append("missing_record")
    assert len(rejected) == 6
    args.output.write_text(
        json.dumps(
            dict(
                status="passed",
                stale_or_failed_receipts_rejected=rejected,
                valid_current_receipt_accepted=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
