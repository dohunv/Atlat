"""Download the two full Sentinel-1A GRD acquisitions as cloud-optimized measurements."""
import base64
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/sentinel1_202510"
CATALOG = "https://planetarycomputer.microsoft.com/api/stac/v1/collections"
SCENES = {
    "20251016": "S1A_IW_GRDH_1SDV_20251015T223608_20251015T223637_061442_07AB74",
    "20251028": "S1A_IW_GRDH_1SDV_20251027T223608_20251027T223637_061617_07B27B",
}
BLOCK = 4 * 1024**2  # Azure supplies an MD5 for ranges up to 4 MiB.
CLIENT = threading.local()


def session():
    if not hasattr(CLIENT, "http"):
        CLIENT.http = requests.Session()
    return CLIENT.http


@lru_cache(maxsize=4)
def container_token(account, container):
    endpoint = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}"
    for attempt in range(5):
        response = session().get(endpoint, timeout=30)
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 15 * (attempt + 1))))
            continue
        response.raise_for_status()
        return response.json()["token"]
    raise RuntimeError(f"Data access temporarily throttled for {container}")


def signed(href):
    parts = urlsplit(href)
    account = parts.hostname.split(".")[0]
    container = parts.path.split("/")[1]
    return href + "?" + container_token(account, container).lstrip("?")


def read_block(url, start, stop, size, etag):
    headers = {"Range": f"bytes={start}-{stop}", "If-Match": etag,
               "x-ms-range-get-content-md5": "true"}
    for attempt in range(4):
        try:
            response = session().get(url, headers=headers, timeout=(15, 75))
            data = response.content
            digest = base64.b64encode(hashlib.md5(data).digest()).decode()
            if (response.status_code == 206 and len(data) == stop-start+1
                    and response.headers.get("Content-Range") == f"bytes {start}-{stop}/{size}"
                    and response.headers.get("Content-MD5") == digest):
                return data
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise OSError(f"Unable to verify bytes {start}-{stop} of {urlsplit(url).path}")


def download(href, path):
    url = signed(href)
    head = session().head(url, timeout=40)
    if head.status_code != 200:
        raise OSError(f"HTTP {head.status_code} for {path.name}")
    size, etag = int(head.headers["Content-Length"]), head.headers["ETag"]
    expected = head.headers.get("Content-MD5")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == size and expected:
        with path.open("rb") as f:
            if base64.b64encode(hashlib.file_digest(f, "md5").digest()).decode() == expected:
                return
    partial = path.with_name(path.name + ".part")
    digest = hashlib.md5()
    with ThreadPoolExecutor(max_workers=8) as pool, partial.open("wb") as out:
        # Bound memory while allowing several verified ranges to arrive in parallel.
        for first in range(0, size, BLOCK*8):
            starts = range(first, min(size, first+BLOCK*8), BLOCK)
            for data in pool.map(lambda s: read_block(url, s, min(size, s+BLOCK)-1, size, etag), starts):
                digest.update(data)
                out.write(data)
    if partial.stat().st_size != size or (expected and base64.b64encode(digest.digest()).decode() != expected):
        raise OSError(f"File integrity check failed: {path.name}")
    os.replace(partial, path)
    print(f"{path.relative_to(OUT)}: {size:,} bytes verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", choices=SCENES, help="Download a single date (Vietnam local time)")
    args = parser.parse_args()
    for day, scene in SCENES.items():
        if args.day and day != args.day:
            continue
        dest = OUT / day
        dest.mkdir(parents=True, exist_ok=True)
        response = requests.get(f"{CATALOG}/sentinel-1-grd/items/{scene}", timeout=30)
        response.raise_for_status()
        item = response.json()
        (dest / "item.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
        base = item["assets"]["safe-manifest"]["href"].rsplit("/", 1)[0] + "/"
        urls = {a["href"] for a in item["assets"].values()
                if a["href"].startswith(base) and "/preview/" not in a["href"]}
        for pol in ["vv", "vh"]:
            urls.add(base + f"annotation/iw-{pol}.xml")
        for href in sorted(urls, key=lambda u: ("/measurement/" not in u, u)):
            download(href, dest / href.removeprefix(base))


if __name__ == "__main__":
    main()
