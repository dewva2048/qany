"""Download the test corpus listed in datasets/manifest.toml.

Usage: uv run python scripts/fetch_dataset.py [--dest DIR] [--force] [--only SUBSTRING]

Files are written under datasets/corpus/ (git-ignored). Existing files are skipped.
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import sys
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "datasets" / "manifest.toml"
USER_AGENT = "dataset-fetch/0.1"
MAX_BYTES = 40 * 1024 * 1024
# Pause between requests to the same host, to stay polite to the source sites.
HOST_DELAY_SECONDS = 1.0


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES} bytes")
    return data


def pick_zip_member(data: bytes, pattern: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if not info.is_dir() and fnmatch.fnmatch(info.filename.lower(), pattern):
                # Only the bytes are used; the member's own path is never written to disk.
                return archive.read(info)
    raise ValueError(f"no zip member matching {pattern}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=ROOT / "datasets" / "corpus")
    parser.add_argument("--force", action="store_true", help="download even if the file exists")
    parser.add_argument("--only", help="only entries whose path contains this text")
    args = parser.parse_args()

    with MANIFEST.open("rb") as f:
        entries = tomllib.load(f)["files"]
    if args.only:
        entries = [e for e in entries if args.only in e["path"]]

    last_request: dict[str, float] = {}
    fetched = skipped = 0
    failures: list[tuple[str, str]] = []
    for entry in entries:
        target = args.dest / entry["path"]
        if target.exists() and not args.force:
            skipped += 1
            continue

        host = urlsplit(entry["url"]).netloc
        wait = HOST_DELAY_SECONDS - (time.monotonic() - last_request.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        try:
            data = download(entry["url"])
            if "unzip" in entry:
                data = pick_zip_member(data, entry["unzip"])
        except (urllib.error.URLError, ValueError, zipfile.BadZipFile, TimeoutError) as e:
            failures.append((entry["path"], str(e)))
            print(f"FAILED  {entry['path']}: {e}", file=sys.stderr)
            continue
        finally:
            last_request[host] = time.monotonic()

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        fetched += 1
        print(f"fetched {entry['path']} ({len(data):,} bytes)")

    print(f"\n{fetched} fetched, {skipped} already present, {len(failures)} failed -> {args.dest}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
