"""Record exact upstream metadata for release review; never infer permission."""

from pathlib import Path
import argparse, concurrent.futures, datetime, hashlib, io, json, re, urllib.request, zipfile

ROOT = Path(__file__).resolve().parents[1]


def fetch(url):
    with urllib.request.urlopen(
        urllib.request.Request(
            url, headers={"User-Agent": "Rosales-release-audit/0.25.1"}
        ),
        timeout=60,
    ) as response:
        return response.read(12_000_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    requirements = {}
    for filename in ["requirements_runtime.lock", "requirements_regions.lock"]:
        for line in (ROOT / filename).read_text().splitlines():
            match = re.fullmatch(r"([\w.-]+)==([^\s;]+)", line.strip())
            if match:
                name, version = match.groups()
                key = (re.sub(r"[-_.]+", "-", name).lower(), version.split("+")[0])
                requirements.setdefault(key, []).append(filename)

    def dependency(item):
        (name, version), locks = item
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        try:
            data = fetch(url)
            j = json.loads(data)
            info = j["info"]
            lic = info.get("license")
            return dict(
                name=name,
                version=version,
                lock_files=locks,
                metadata_url=url,
                metadata_sha256=hashlib.sha256(data).hexdigest(),
                license_expression=info.get("license_expression"),
                legacy_license_field=lic
                if not lic or len(lic) < 500
                else lic[:350] + " [see actual distribution]",
                license_classifiers=[
                    v for v in info.get("classifiers", []) if v.startswith("License ::")
                ],
                upstream_links=info.get("project_urls"),
                source_distributions=[
                    {k: f.get(k) for k in ["filename", "url", "digests"]}
                    for f in j.get("urls", [])
                    if f.get("packagetype") == "sdist"
                ],
            )
        except Exception as error:
            return dict(name=name, version=version, metadata_url=url, error=str(error))

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        components = list(pool.map(dependency, sorted(requirements.items())))
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    inventory = dict(
        format="rosales-dependency-license-inventory-v1",
        product_name="Rosales",
        software_version="0.25.1",
        checked_at_UTC=timestamp,
        metadata_is_not_legal_clearance=True,
        scope="separately installed runtime and regional Python dependencies",
        components=components,
    )
    (a.output / "DEPENDENCY_LICENSE_INVENTORY.json").write_text(
        json.dumps(inventory, indent=2) + "\n"
    )
    urls = {
        "hd_bet_weights_record": "https://zenodo.org/api/records/2540695",
        "fastsurfer_weights_record": "https://zenodo.org/api/records/10390573",
        "lst_models_release": "https://api.github.com/repos/CompImg/LST-AI/releases/tags/v2.0.0-data",
        "forknet_pinned_tree": "https://api.github.com/repos/erashed/ForkNetPlus/git/trees/8655f76ed15999b26a5eb8975187417ed9091d7b?recursive=1",
        "forknet_current_metadata": "https://api.github.com/repos/erashed/ForkNetPlus",
        "lst_pinned_license": "https://raw.githubusercontent.com/CompImg/LST-AI/69e1ad0c57fd2b16e04cabae038a16749965e069/LICENSE",
        "hd_bet_adapter_metadata": "https://pypi.org/pypi/brainles-hd-bet/0.0.11/json",
        "grace_current_model_license": "https://raw.githubusercontent.com/lab-smile/GRACE/main/MODEL_LICENSE",
    }
    records = []
    for key, url in urls.items():
        try:
            data = fetch(url)
            name = key + (
                ".json"
                if key.endswith(("record", "release", "tree", "metadata"))
                else ".txt"
            )
            (a.output / name).write_bytes(data)
            records.append(
                dict(
                    key=key,
                    url=url,
                    file=name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    bytes=len(data),
                )
            )
        except Exception as error:
            records.append(dict(key=key, url=url, error=str(error)))
    meta = json.loads((a.output / "hd_bet_adapter_metadata.json").read_text())
    wheel = next(f for f in meta["urls"] if f["filename"].endswith(".whl"))
    data = fetch(wheel["url"])
    digest = hashlib.sha256(data).hexdigest()
    assert digest == wheel["digests"]["sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        license_paths = [n for n in z.namelist() if "license" in n.lower()]
        licenses = {n: z.read(n).decode(errors="replace") for n in license_paths}
    (a.output / "hd_bet_exact_wheel_license.json").write_text(
        json.dumps(
            dict(
                official_wheel_url=wheel["url"],
                sha256=digest,
                metadata_license=meta["info"].get("license"),
                embedded_licenses=licenses,
            ),
            indent=2,
        )
        + "\n"
    )
    (a.output / "sources.json").write_text(
        json.dumps(
            dict(
                checked_at_UTC=timestamp,
                sources=records,
                neural_weights_downloaded=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                components=len(components),
                errors=[x for x in components + records if "error" in x],
                status="passed"
                if not any("error" in x for x in components + records)
                else "incomplete",
            )
        )
    )


if __name__ == "__main__":
    main()
