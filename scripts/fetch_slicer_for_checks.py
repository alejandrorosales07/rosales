"""Fetch the pinned Linux Slicer test runtime; never used by product setup."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request

URL = "https://download.slicer.org/bitstream/6aa1beb7ce9de556d3010204"
SHA512 = "ac76c5061a8fff20d4e59732855f74360930fd4891450085bcbc6a8eb1a1f4ade9a1ca4fc633142661b714dbe8c4604306079f9546e52053faa5e6f99410cf76"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    archive = args.archive.absolute()
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(archive.suffix + ".part")
        try:
            with (
                urllib.request.urlopen(URL, timeout=60) as response,
                temporary.open("wb") as target,
            ):
                while block := response.read(1024 * 1024):
                    target.write(block)
            with temporary.open("rb") as source:
                if hashlib.file_digest(source, "sha512").hexdigest() != SHA512:
                    raise ValueError("Slicer test archive checksum mismatch")
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha512").hexdigest() != SHA512:
            raise ValueError("Slicer test archive checksum mismatch")
    if args.directory:
        args.directory.mkdir(parents=True, exist_ok=False)
        with tarfile.open(archive) as source:
            source.extractall(args.directory, filter="data")
        if not (args.directory / "Slicer-5.12.4-linux-amd64/Slicer").is_file():
            raise ValueError("Verified archive did not contain the expected launcher")
    print(
        json.dumps(
            dict(
                status="passed",
                Slicer_version="5.12.4",
                official_archive_sha512=SHA512,
                source=URL,
                extracted=bool(args.directory),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
