"""Pinned downloads, per-file integrity, and safe immutable pilot extraction."""

import hashlib
import importlib
import json
import sys
from pathlib import Path, PurePosixPath

import requests


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch_checked(url, path, expected, algorithm="sha256", offline=False):
    path = Path(path)
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing cached input: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for block in response.iter_content(1024 * 1024):
                    output.write(block)
        if digest(temporary, algorithm) != expected:
            raise ValueError(f"Download checksum mismatch: {path.name}")
        temporary.replace(path)
    if digest(path, algorithm) != expected:
        raise ValueError(f"Cached checksum mismatch: {path.name}")


def acquire(root, source, offline=False):
    vendor = root / "vendor/nhl-tracking-pipeline"
    for name, checksum in source["files"].items():
        fetch_checked(
            f"https://raw.githubusercontent.com/eker3777/nhl-tracking-pipeline/"
            f"{source['revision']}/{name}",
            vendor / name,
            checksum,
            offline=offline,
        )
    for name, item in source["archives"].items():
        algorithm, checksum = item["checksum"].split(":", 1)
        fetch_checked(
            f"https://zenodo.org/records/{source['record_id']}/files/{name}?download=1",
            root / "data/archives" / name,
            checksum,
            algorithm,
            offline,
        )
    # Every module imported below has been pinned and verified; imports have no
    # acquisition side effects. The flat upstream module layout needs its src path.
    code = (vendor / "src").resolve()
    sys.path.insert(0, str(code))
    module = importlib.import_module("build_processed")
    if Path(module.__file__).resolve().parent != code:
        raise ValueError("Conflicting build_processed module in import path")
    return module


def checked_bytes(archive, member, file_manifest):
    expected = file_manifest.get(member)
    if expected is None:
        raise ValueError(f"Archive member missing from publisher manifest: {member}")
    data = archive.read(member)
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Archive member checksum mismatch: {member}")
    return data


def extract_member(archive, member, target_root, file_manifest):
    parts = PurePosixPath(member)
    if parts.is_absolute() or ".." in parts.parts or "\\" in member:
        raise ValueError("Unsafe archive member path")
    root = Path(target_root).resolve()
    path = root.joinpath(*parts.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Archive target escapes raw directory")
    data = checked_bytes(archive, member, file_manifest)
    if path.exists():
        if digest(path) != file_manifest[member]["sha256"]:
            raise ValueError(f"Immutable raw file changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return {"path": member, "bytes": len(data), "sha256": file_manifest[member]["sha256"]}


def load_file_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {row["path"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Publisher manifest has duplicate member paths")
    return result
