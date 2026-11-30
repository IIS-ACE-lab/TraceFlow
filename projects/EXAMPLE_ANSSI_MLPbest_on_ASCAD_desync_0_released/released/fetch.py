#!/usr/bin/env python3
"""Download ANSSI's released MLPbest (ASCAD desync 0) into released/files/, checked against ANSSI's SHA-256.

Location : projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/fetch.py

    python3 projects/EXAMPLE_ANSSI_MLPbest_on_ASCAD_desync_0_released/released/fetch.py

ANSSI publishes the model inside its ASCAD data package, one 4.4 GB zip (released_models.yaml: archive_url). The
server answers HTTP range requests, so only the model's own bytes are downloaded (about 2.9 MB): a small seekable
file over Range requests lets Python's zipfile read the zip's directory and the one member. zipfile checks the
member's CRC-32 while reading it; the file is then kept only if its SHA-256 is the one ANSSI publishes for it
(released_models.yaml: sha256). The archive's own SHA-256 cannot be checked without downloading all of it.

    a file already in released/files/ with the right SHA-256 is kept (nothing is downloaded);
    one with another SHA-256 is moved aside as <file>.mismatch-<SHA-256 prefix> (never deleted), then fetched;
    a download is written to <file>.partial and renamed only once its SHA-256 is right, else deleted (exit 1).

Python's standard library only. The model is ANSSI's, under ANSSI's BSD licence; it is downloaded from ANSSI,
never copied into this repository (released/.gitignore).

Author: Shraddha Mishra
"""
import hashlib
import http.client
import io
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
USER_AGENT = "TraceFlow-fetch"
TIMEOUT_S = 120
ATTEMPTS = 5
CHUNK = 1 << 20


def read_pinned(path: Path) -> dict:
    """released_models.yaml, written as plain `key: value` lines: a mapping of mappings and lists of mappings."""
    root: dict = {}
    block = None                                   # the current top-level container (dict or list)
    item = None                                    # the current list item
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        text = line.strip()
        is_item = text.startswith("- ")
        key, _, value = (text[2:] if is_item else text).partition(":")
        key, value = key.strip(), value.strip()
        if indent == 0:
            block = root[key] = None if not value else value
            continue
        if root[next(reversed(root))] is None:     # the first line under a top-level key decides its kind
            block = root[next(reversed(root))] = [] if is_item else {}
        if is_item:
            item = {}
            block.append(item)
        (item if isinstance(block, list) else block)[key] = value
    return root


class RangeRefused(Exception):
    """The server answered without a byte range: nothing to retry."""


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url: str):
        super().__init__()
        self.position = 0
        self.url = url
        self.size = 1                              # the first request asks for byte 0, follows ANSSI's redirect
        self._range(0, 0)                          # to the file server and reads the size from Content-Range

    def _range(self, first: int, last: int) -> bytes:
        """Bytes first..last, retried on a network error (a dropped connection, a busy server)."""
        for attempt in range(1, ATTEMPTS + 1):
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}",
                                                                "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                    span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not span or int(span.group(1)) != first:
                        raise RangeRefused(f"{self.url}: the server does not answer range requests "
                                           f"(HTTP {response.status})")
                    self.url, self.size = response.geturl(), int(span.group(3))
                    data = response.read()
                if len(data) != last - first + 1:
                    raise OSError(f"asked for {last - first + 1} bytes at {first}, got {len(data)}")
                return data
            except RangeRefused:
                raise
            except (OSError, http.client.HTTPException) as exc:   # URLError and timeouts are OSError
                if attempt == ATTEMPTS:
                    raise OSError(f"{self.url}: bytes {first}-{last}: {exc} ({ATTEMPTS} attempts)") from exc
                time.sleep(2 * attempt)
        raise AssertionError("unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        buffer[:count] = self._range(self.position, self.position + count - 1)
        self.position += count
        return count


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, model: dict, target: Path) -> None:
    """The member of the zip at `url` into `target`, through <target>.partial, kept only with ANSSI's SHA-256."""
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(RangeFile(url)) as archive, archive.open(model["member"]) as member, \
                partial.open("wb") as out:
            for chunk in iter(lambda: member.read(CHUNK), b""):   # zipfile checks the CRC-32 at the end
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != model["sha256"]:
            raise OSError(f"SHA-256 {digest.hexdigest()} is not ANSSI's {model['sha256']}: refused")
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def main() -> int:
    pinned = read_pinned(HERE / "released_models.yaml")
    url = pinned["source"]["archive_url"]
    files = HERE / "files"
    files.mkdir(exist_ok=True)
    for model in pinned["models"]:
        target = files / model["file"]
        where = target.relative_to(ROOT)
        if target.exists():
            found = sha256(target)
            if found == model["sha256"]:
                print(f"  {model['name']}: {where} (already there, SHA-256 is ANSSI's)")
                continue
            aside = target.with_name(f"{target.name}.mismatch-{found[:12]}")
            shutil.move(target, aside)
            print(f"  {model['name']}: {where} had SHA-256 {found}, not ANSSI's: moved aside to {aside.name}")
        print(f"  {model['name']}: downloading {model['member']} from {url} (range requests, the member only)")
        try:
            fetch(url, model, target)
        except (OSError, KeyError, RangeRefused, zipfile.BadZipFile) as exc:
            print(f"  {model['name']}: FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"  {model['name']}: {where} ({target.stat().st_size:,} bytes, SHA-256 is ANSSI's)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
