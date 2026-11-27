"""Fetch the files needed for a selected workflow from the published Zenodo ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib


ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024


def read_range(url, start, length):
    """Read exactly one byte range. Never fall back to a multi-GB download."""
    end = start + length - 1
    for attempt in range(4):
        request = Request(
            f"{url}?range={start}-{end}&attempt={attempt}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or not re.fullmatch(
                    rf"bytes {start}-{end}/\d+", response.headers.get("Content-Range", "")
                ):
                    raise ValueError("Zenodo did not serve the requested byte range")
                data = response.read(length)
                if len(data) != length:
                    raise OSError("Incomplete download")
                return data
        except (HTTPError, URLError, HTTPException, OSError) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            retry_after = getattr(error, "headers", {}) or {}
            delay = retry_after.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else 2 ** attempt)


def matches(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def fetch(record, asset):
    dest = ROOT / asset["path"]
    expected = asset["sha256"]
    if dest.exists():
        if matches(dest, expected):
            return f"Verified {asset['path']}"
        raise ValueError(f"{dest} differs from the archive. Move it aside and rerun.")

    # The record is version-specific, so the ZIP member offsets are stable.
    url = f"https://zenodo.org/records/{record}/files/Zenodo_GNN_part_{asset['part']:02d}_of_12.zip"
    offset = asset["header_offset"]
    header = read_range(url, offset, 30)
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    method = struct.unpack_from("<H", header, 8)[0]
    if header[:4] != b"PK\x03\x04" or method not in (0, 8):
        raise ValueError(f"Unsupported ZIP header for {dest.name}")
    name = read_range(url, offset + 30, name_length).decode("utf-8")
    if name != "Zenodo_GNN/reproducibility/" + asset["member"]:
        raise ValueError(f"ZIP index does not match {name}")

    start = offset + 30 + name_length + extra_length
    stop = start + asset["compressed_size"]
    inflater = zlib.decompressobj(-15) if method == 8 else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        with temp.open("wb") as stream:
            for pos in range(start, stop, CHUNK):
                data = read_range(url, pos, min(CHUNK, stop - pos))
                stream.write(inflater.decompress(data) if inflater else data)
            if inflater:
                stream.write(inflater.flush())
        if not matches(temp, expected):
            raise ValueError(f"SHA-256 mismatch for {asset['path']}")
        # A concurrent download of the same immutable member produces identical bytes.
        os.replace(temp, dest)
        return f"Downloaded {asset['path']}"
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["predictor", "scoring", "figures", "all"])
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifests/zenodo_assets.json").read_text(encoding="utf-8"))
    assets = [a for a in manifest["files"] if args.group == "all" or args.group in a["groups"]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for message in pool.map(lambda asset: fetch(manifest["record"], asset), assets):
            print(message, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError, zlib.error) as exc:
        sys.exit(f"Download failed: {exc}")
