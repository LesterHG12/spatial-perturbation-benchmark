"""Retrieve public study files using the archived URLs, share IDs, and SHA-256 checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request

from scripts.fetch_replication import download

SHARE = "https://bj21400.api.aliyunfile.com"
RAW = Path("data/raw")


def public_json(endpoint, payload, share_token=None):
    headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
    if share_token:
        headers["x-share-token"] = share_token
    request = urllib.request.Request(SHARE + endpoint, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def resolve_share(info):
    share = info["public_share_id"]
    token = public_json("/v2/share_link/get_share_token", {"share_id": share, "ignoreError": True})
    listing = public_json("/v2/file/list", {"share_id": share, "parent_file_id": "root", "limit": 100,
                          "marker": "", "fields": "url,content_type,crc64_hash",
                          "url_expire_sec": min(7200, int(token["expires_in"]))}, token["share_token"])
    match, = (item for item in listing["items"] if item["name"] == info["file"] and item.get("size") == info["bytes"])
    return match["download_url"]


def fetch(receipt):
    info = json.loads(receipt.read_text())
    target = receipt.with_name(receipt.name.removesuffix(".provenance.json"))
    if target.exists():
        from scripts.fetch_replication import digest
        if target.stat().st_size != info["bytes"] or digest(target) != info["sha256"]:
            raise ValueError(f"Local file fails provenance checks: {target}")
    else:
        url = info.get("url") or resolve_share(info)
        if not url.startswith("https://"):
            raise ValueError(f"Expected HTTPS for {target}")
        download(url, target, info["bytes"], info["sha256"])
    print(f"Verified {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("hippocampus", "spac", "priors"))
    args = parser.parse_args()
    patterns = {"hippocampus": ("geo/*.gef.provenance.json", "reference/allen_10x_trimmed_means.csv.provenance.json"),
                "spac": ("spac_seq_source/*/*.provenance.json",),
                "priors": ("priors/CellChatDB.mouse.rda.provenance.json", "priors/CollecTRI_regulons.csv.provenance.json",
                           "priors/human_mouse_hcop_fifteen_column.txt.gz.provenance.json")}
    receipts = sorted(file for pattern in patterns[args.dataset] for file in RAW.glob(pattern))
    if not receipts:
        raise FileNotFoundError("Run from the repository root with the study provenance receipts present")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, receipts))


if __name__ == "__main__":
    main()
