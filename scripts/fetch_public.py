"""Download public scientific inputs without credentials; bound downloads explicitly."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

ALLOWED = {
    "www.ncbi.nlm.nih.gov", "ftp.ncbi.nlm.nih.gov", "www.ebi.ac.uk",
    "raw.githubusercontent.com", "api.github.com", "zenodo.org",
    "spac.pku-genomics.org", "omnipathdb.org", "www.omnipathdb.org",
    "api.omnipathdb.org", "saezlab.github.io", "storage.googleapis.com",
    "idk-etl-prod-download-bucket.s3.amazonaws.com", "cdn.prod.website-files.com",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("destination", type=Path)
    p.add_argument("--max-bytes", type=int, default=16 * 1024**2)
    args = p.parse_args()
    parsed = urllib.parse.urlparse(args.url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED:
        p.error("Only HTTPS downloads from the scientific source allowlist are permitted")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    if args.destination.exists():
        p.error("Destination exists; inspect and reuse it instead of overwriting")
    temporary = args.destination.with_name(args.destination.name + ".partial")
    if temporary.exists():
        p.error("Partial download exists; inspect it before retrying")
    sha = hashlib.sha256()
    size = 0
    request = urllib.request.Request(args.url, headers={"User-Agent": "AuditDiagnoseFix/1.0 scientific-data-audit"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if int(response.headers.get("Content-Length", 0)) > args.max_bytes:
            raise ValueError("Download exceeds the explicitly configured byte limit")
        with temporary.open("wb") as output:
            while chunk := response.read(1024**2):
                size += len(chunk)
                if size > args.max_bytes:
                    raise ValueError("Download exceeds the explicitly configured byte limit")
                sha.update(chunk)
                output.write(chunk)
    temporary.replace(args.destination)
    record = {"url": args.url, "path": str(args.destination), "bytes": size, "sha256": sha.hexdigest()}
    args.destination.with_name(args.destination.name + ".provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
