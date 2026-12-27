"""A model behind a Hugging Face link, as entries like those of the model table: what the link names, what its repository holds, and
what the converter says about the files' headers.

A link is text from outside. Only the names in it are used, each of a strict form, and every address is built from them. What Hugging Face
answers is checked the same way, since anybody can publish there."""
from __future__ import annotations

import contextlib
import json
import re
import struct
from pathlib import Path

from serve import setup_fetch as fetching, setup_models as table, setup_text as words
from tools.gguf_reader import GGUFFile

NAME, PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", r"[A-Za-z0-9_][A-Za-z0-9._+-]{0,199}"
FILE = rf"{PART}(?:/{PART}){{0,7}}"
LINK = re.compile(rf"(?:https://huggingface\.co/)?(?P<owner>{NAME})/(?P<name>{NAME})"
                  rf"(?:/(?:tree|blob|resolve)/(?P<revision>{NAME})(?:/(?P<path>{FILE}))?)?/?(?:[?#].*)?")
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
QUANT = re.compile(r"(?:UD-)?(?:I?Q\d\w*|MXFP\d\w*|NVFP\d\w*|B?F\d\d)$", re.I)
BESIDE = re.compile(r"mmproj|(?:^|/)(?:mtp|dflash|dspark|eagle|draft|assistant|imatrix)", re.I)     # no model by itself
UNPACKED = re.compile(r"B?F\d\d$", re.I)
API_MAX = 16 << 20
MODEST = 8192                               # the context of a model whose family has not run here


def parse(text: str) -> dict:
    """{"repo", "revision", "path"} of a link; ValueError says what a link looks like."""
    m = LINK.fullmatch(text.strip()) if len(text) < 1000 else None
    if m is None or ".." in m[0].split("?")[0] or m["owner"].lower() in ("huggingface.co", "datasets", "spaces"):
        raise ValueError("This is no link to a model on Hugging Face. It looks like https://huggingface.co/owner/repository, or owner/repository alone")
    return {"repo": f"{m['owner']}/{m['name']}", "revision": m["revision"] or "main", "path": m["path"]}


def look(where: dict, known: list[dict]) -> list[dict]:
    """The sizes in the repository, pinned to its present commit. `known`: the table; a size that is in it is that entry."""
    repo = where["repo"]
    try:
        doc = json.loads(fetching.read(f"{fetching.HUB}/api/models/{repo}/revision/{where['revision']}?blobs=true", API_MAX))
        revision, files = doc["sha"], [s for s in doc["siblings"] if str(s["rfilename"]).endswith(".gguf")]
        card = doc.get("cardData") or {}
        licence = card.get("license_name") or card.get("license")
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise fetching.FetchError(f"Hugging Face's answer about {repo} cannot be read") from None
    if doc.get("gated") or doc.get("private"):
        raise fetching.FetchError(fetching.NOT_OPEN)
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise fetching.FetchError(f"Hugging Face's answer about {repo} names no commit")
    if not files:
        raise fetching.FetchError(f"{repo} has no GGUF files. Tegel makes its own file from GGUF files only: look for a GGUF version of the model")
    source = {"repo": repo, "revision": revision}
    if isinstance(licence, str) and (licence := re.sub(r"[^\w .()+-]", "", licence)[:60]):
        source["licence"] = licence
    sizes = _groups(files)
    path = where["path"]
    if path:
        sizes = {k: g for k, g in sizes.items() if any(f["path"] == path or f["path"].startswith(path + "/") for f in g)}
    if not sizes:
        raise fetching.FetchError(f"{path or repo} has no GGUF file that is a whole model by itself")
    tested = {tuple(f["sha256"] for f in m["source"]["files"] if "role" not in f): m for m in known}
    out = [_entry(source, files) for files in sizes.values()]
    out = [tested.get(tuple(f["sha256"] for f in m["source"]["files"]), m) for m in out]
    ours = [m for m in out if not m.get("estimate")]
    usual = ours or [m for m in out if "Q4" in m["quant"].upper()] or [m for m in out if not UNPACKED.search(m["quant"])] or out
    start = next((m["start"] for m in ours if "start" in m), None) or max(usual, key=table.download_bytes)["quant"]
    about = words.link_about([m["quant"] for m in ours])
    return [{**m, "model": repo, "start": start, "about": about} for m in out]


def _groups(files: list[dict]) -> dict[str, list[dict]]:
    """The files that make one model each: a split one with all of its parts, in order."""
    groups: dict[str, list[dict]] = {}
    for s in files:
        path, size, sha = s["rfilename"], s.get("size"), (s.get("lfs") or {}).get("sha256")
        if (re.fullmatch(FILE, path) and ".." not in path and not BESIDE.search(path) and type(size) is int and 0 < size < 1 << 42
                and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            groups.setdefault(SHARD.sub(r"-of-\2", path), []).append({"path": path, "bytes": size, "sha256": sha})
    for key, group in list(groups.items()):
        group.sort(key=lambda f: f["path"])
        parts = [SHARD.search(f["path"]) for f in group]
        if parts[0] and [int(p[1]) for p in parts] != list(range(1, int(parts[0][2]) + 1)):
            del groups[key]
    return groups


def _entry(source: dict, files: list[dict]) -> dict:
    owner, repo = source["repo"].split("/")
    stem = table.pack_name(files[0]["path"]).removesuffix(".basalt")
    quant = QUANT.search(stem)
    folder = f"{owner}--{repo}"
    return {"id": f"{source['repo']}/{files[0]['path']}", "model": source["repo"], "name": re.sub(r"[-_.]GGUF$", "", repo, flags=re.I),
            "quant": quant[0] if quant else stem, "size-about": words.UNTESTED_SIZE, "estimate": True, "cards": list(table.FAMILIES),
            "vram-mib": 0, "pack": f"{owner}--{stem}.basalt", "pack-bytes": sum(f["bytes"] for f in files), "convert": [], "speeds": [],
            "source": {**source, "files": [{**f, "to": f"{folder}/{f['path']}"} for f in files]}}


def header(url: str, size: int, path: Path, stop) -> dict:
    """Writes `path` with the header of the file at `url` and its size, and no data; the metadata in it."""
    head = fetching.Head(url, size, stop)
    try:
        gguf = GGUFFile(path, head)
        if gguf.tensors and gguf.data_start > size:         # the first part of a split file can be a header alone
            raise ValueError
    except (ValueError, KeyError, TypeError, struct.error, OverflowError, MemoryError):
        raise fetching.FetchError(f"{path.name} is no GGUF file that Tegel can read") from None
    with open(path, "wb") as f:
        f.write(head.data[:head.at])
        f.truncate(size)
    return gguf.metadata


def family(facts: dict, known: list[dict]) -> dict | None:
    """The table's entry whose arguments a model with this header takes: of the same architecture and width, else of the same architecture."""
    arch = facts.get("general.architecture")
    same = [m for m in known if m["gguf"][0] == arch]
    exact = [m for m in same if m["gguf"][1] == facts.get(f"{arch}.embedding_length")]
    if not same:
        return None
    m = next((m for m in exact or same if m["quant"] == m.get("start")), (exact or same)[0])
    smallest = {n: min(x["context"][n]["recommended"] for x in exact or same) for n in m["context"]}
    return {**m, "context": {n: {"recommended": c if exact else min(MODEST, c)} for n, c in smallest.items()}}


def with_family(model: dict, family: dict | None) -> dict:
    """The entry with its family's cards and arguments. Not its settings: those are for a drafter that only the table's file has."""
    if family is None:
        return {**model, "context": {n: {"recommended": MODEST} for n in ("one", "two")}}
    convert = list(family["convert"])
    if "--name" in convert:
        at = convert.index("--name")
        del convert[at:at + 2]
    return {**model, **{k: family[k] for k in ("cards", "vram-mib", "two-cards") if k in family}, "convert": [*convert, "--name", model["name"]],
            "context": family["context"]}


def plan(lines: list[str]) -> dict | None:
    """What convert.py --headers-only planned: {"bytes", "experts"}."""
    with contextlib.suppress(StopIteration, ValueError):
        return json.loads(next(s for s in lines if s.startswith("plan: "))[6:])
    return None


def experts_refused(plan: dict, groups: list[list[str]]) -> str:
    """What the program does not read of the planned experts, by doctor's `expert_types`; empty when it reads all."""
    for gate, up, down in plan["experts"]:
        if gate != up:
            return f"one of its layers has the experts' gate rows in {gate} and their up rows in {up}, and Tegel reads only layers where both are the same"
        if not any(up in g and down in g for g in groups):
            return f"Tegel does not read experts in {up}" + (f" with {down}" if down != up else "")
    return ""
