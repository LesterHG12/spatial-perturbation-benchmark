"""Download GitHub release files or unpack an already downloaded, verified bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
from zipfile import ZipFile

RELEASE = "https://github.com/LesterHG12/spatial-perturbation-benchmark/releases/download/v1.0.0"
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, size, sha256):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.stat().st_size != size or digest(path) != sha256:
            raise ValueError(f"Existing file differs from the manifest: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    offset = temporary.stat().st_size if temporary.exists() else 0
    if not 0 <= offset <= size:
        raise ValueError(f"Unexpected partial size {offset}: {temporary}")
    if offset < size:
        headers = {"User-Agent": "SpatialPerturbationReplication/1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
            resume = bool(offset and response.status == 206)
            if resume and response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                raise ValueError("Server returned an unexpected byte range")
            with temporary.open("ab" if resume else "wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
    if temporary.stat().st_size != size or digest(temporary) != sha256:
        raise ValueError(f"Checksum mismatch: {temporary}")
    temporary.replace(path)


def unpack(path, members):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if sorted(names) != sorted(members) or len(set(names)) != len(names):
            raise ValueError("Archive contents differ from the release manifest")
        for name in names:
            destination = ROOT / name
            if not destination.resolve().is_relative_to(ROOT) or destination.is_symlink():
                raise ValueError(f"Unsafe local archive destination: {name}")
            destination.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(name) as source:
                if destination.exists():
                    if hashlib.file_digest(source, "sha256").hexdigest() != digest(destination):
                        raise ValueError(f"Existing file differs: {destination}")
                    continue
                temporary = destination.with_suffix(destination.suffix + ".partial")
                with temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                temporary.replace(destination)


def main():
    manifest = json.loads((ROOT / "release-manifest.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="+", choices=manifest)
    parser.add_argument("--from-dir", type=Path, help="Read previously downloaded bundles")
    args = parser.parse_args()
    store = args.from_dir or ROOT / ".cache/release"
    for name in args.bundle:
        entry = manifest[name]
        asset = store / entry["asset"]
        if args.from_dir:
            if asset.stat().st_size != entry["bytes"] or digest(asset) != entry["sha256"]:
                raise ValueError(f"Checksum mismatch: {asset}")
        else:
            download(f"{RELEASE}/{entry['asset']}", asset, entry["bytes"], entry["sha256"])
        unpack(asset, entry["members"])
        print(f"Verified and restored {entry['asset']}")


if __name__ == "__main__":
    main()
