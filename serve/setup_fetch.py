"""One file of a model from Hugging Face: goes on where it stopped, and gets its name only when its SHA-256 is right.

An unfinished file is NAME.part. A file that already has the name is hashed too, so what `fetch` leaves behind is always the pinned
file, whoever put it there."""
from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
BLOCK = 1 << 20
ANSWER_S = 30                               # seconds without a byte before a connection counts as lost
PAUSES_S = (1, 3, 10, 30, 60)               # before each new try that follows one without a single new byte


class FetchError(Exception):
    """Why there is no file, in words for the user."""


class Stopped(Exception):
    """The user stopped it; what was downloaded stays."""


def address(source: dict, file: dict) -> str:
    return f"{HUB}/{source['repo']}/resolve/{source['revision']}/{urllib.parse.quote(file['path'])}"


def part_of(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def missing_bytes(path: Path, size: int) -> int:
    """What is still to download of a file, by what the disk shows."""
    if path.is_file() and path.stat().st_size == size:
        return 0
    part = part_of(path)
    return max(0, size - (part.stat().st_size if part.is_file() else 0))


def hash_into(sha, path: Path, step, stop) -> None:
    with open(path, "rb") as f:
        while block := f.read(8 * BLOCK):
            if stop():
                raise Stopped
            sha.update(block)
            step(len(block))


def _receive(url: str, out, sha, have: int, size: int, step, stop) -> int:
    """Appends what the server sends to `out` and returns the bytes the file now has. A lost connection just ends it."""
    req = urllib.request.Request(url, headers={"User-Agent": "tegel", **({"Range": f"bytes={have}-"} if have else {})})
    try:
        with urllib.request.urlopen(req, timeout=ANSWER_S) as r:
            if have and r.status != 206:
                raise FetchError("the server cannot continue a download: delete the unfinished file and start again")
            while have < size and (block := r.read1(min(BLOCK, size - have))):
                if stop():
                    raise Stopped
                out.write(block)
                sha.update(block)
                have += len(block)
                step(len(block))
    except urllib.error.HTTPError as e:
        if e.code < 500 and e.code != 429:
            raise FetchError(f"Hugging Face answered {e.code} ({e.reason}) for {url}") from None
    except (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, ConnectionError, TimeoutError):
        pass
    return have


def _wait(seconds: float, stop) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if stop():
            raise Stopped
        time.sleep(0.1)


def fetch(url: str, path: Path, size: int, sha256: str, checking, step, stop) -> None:
    """Makes `path` the file of this size and sum. `checking(bool)`: bytes counted from now on are read from the disk (True) or
    downloaded; `step(n)`: n bytes more; `stop()`: whether to end."""
    part = part_of(path)
    if path.is_file():
        if path.stat().st_size == size:
            sha = hashlib.sha256()
            checking(True)
            hash_into(sha, path, step, stop)
            if sha.hexdigest() == sha256:
                return
        raise FetchError(f"{path} is another file than the one to download: move it away or delete it, then try again")
    path.parent.mkdir(parents=True, exist_ok=True)
    sha, have = hashlib.sha256(), part.stat().st_size if part.is_file() else 0
    if have > size:
        raise FetchError(f"{part} is larger than the file to download: delete it, then try again")
    if have:
        checking(True)
        hash_into(sha, part, step, stop)
    checking(False)
    tries = 0
    with open(part, "ab") as out:
        while have < size:
            before = have
            have = _receive(url, out, sha, have, size, step, stop)
            tries = 0 if have > before else tries + 1
            if have < size:
                if tries > len(PAUSES_S):
                    raise FetchError("Hugging Face cannot be reached: check the internet connection, then try again. "
                                     "What was downloaded stays")
                _wait(PAUSES_S[max(0, tries - 1)], stop)
        out.flush()
        os.fsync(out.fileno())
    if sha.hexdigest() != sha256:
        part.unlink()
        raise FetchError(f"{path.name} arrived damaged (its checksum is wrong) and was deleted: try again")
    os.replace(part, path)
