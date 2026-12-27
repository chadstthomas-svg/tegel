"""The words of the guided setup, for the terminal and the page alike: pure functions over what `Setup.view()` holds."""
from __future__ import annotations

import math
import os
import shlex
import subprocess
from pathlib import PurePath

GB = 1e9
HEADINGS = {"check": "Checking this PC", "choose": "Which model?", "confirm": "Ready to download", "download": "Getting the model", "convert": "Getting the model",
            "verify": "Getting the model", "look": "Looking at Hugging Face", "inspect": "Getting the model", "settings": "How should it run?",
            "ready": "Tegel is set up", "start": "Starting Tegel", "running": "Tegel is running", "failed": "That did not work"}
STAGES = {"This PC": ("check",), "Model": ("choose", "look", "inspect", "confirm", "download", "convert", "verify"), "Settings": ("settings",),
          "Start": ("ready", "start", "running")}
OWN = "Set the values yourself"
LINK = {"title": "Another model from Hugging Face", "text": "A link to a repository with GGUF files or to one of its files, or its name as owner/repository",
        "button": "Look at it"}
HERE, NOT_HERE, NO = "On this PC", "Does not fit this PC", "Does not fit: "     # the packs in the folder; the models that cannot be chosen
GOES_ON = "What is downloaded stays: the download goes on where it was, also when Tegel or the PC was closed."


def gb(n: float) -> str:
    return f"{n / 1e6:.0f} MB" if n < GB else f"{n / GB:.1f} GB" if n < 10 * GB else f"{n / GB:.0f} GB"


def duration(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def heading(state: str, step: str) -> str:
    return "Tegel cannot run on this PC yet" if state == "failed" and step == "check" else HEADINGS[state]


def stages(state: str, step: str) -> list[dict]:
    """The four parts of the way, and which one is on: "done", "now" or "next"."""
    now = next(i for i, states in enumerate(STAGES.values()) if (step if state == "failed" else state) in states)
    return [{"title": title, "is": "done" if i < now else "now" if i == now else "next"} for i, title in enumerate(STAGES)]


def progress(p: dict) -> str:
    """The numbers beside a progress line's text."""
    if not p["total"]:
        return duration(p["elapsed_s"])
    out = f"{gb(p['done'])} of {gb(p['total'])}, {100 * p['done'] // p['total']} %"
    if p["rate"]:
        out += f", {p['rate'] / 1e6:.{0 if p['rate'] >= 1e7 else 1}f} MB/s"
    return out + (f", {duration(p['left_s'])} left" if p["left_s"] else "")


def pc(pc: dict, models_dir: str) -> list[str]:
    out = []
    for c in pc["cards"]:
        size = f", {round(c['vram_mib'] / 1024)} GB" if c["vram_mib"] else ""
        out.append(f"{c['name']}{size}{'' if c['usable'] else ' (this Tegel cannot use it)'}")
    if pc["ram_mib"]:
        out.append(f"{pc['ram_mib'] / 1024:.0f} GB of RAM, {(pc['ram_free_mib'] or 0) / 1024:.0f} GB free")
        if (used := pc["ram_mib"] - (pc["ram_free_mib"] or 0)) > pc["ram_mib"] / 2:
            out.append(f"Other programs use {used / 1024:.0f} GB of RAM. What fits is judged by the rest: close what you can and start again")
    if pc["disk_free_bytes"] is not None:
        out.append(f"{gb(pc['disk_free_bytes'])} of disk free in {models_dir}")
    return out


def memory(n: float, up: bool = False) -> str:
    """RAM and card memory as they are sold: a card with 8 GB has 8 GiB. `up` rounds up, so that a need never looks like what is there."""
    n /= 1 << 30
    if up:
        n = math.ceil(n * 10) / 10 if n < 9.9 else math.ceil(n)
    return f"{n:.1f} GB" if n < 9.95 else f"{n:.0f} GB"


def takes(f: dict) -> str:
    """What a size takes on this PC; `f` is setup_models.fit's answer. Nothing where it cannot run: the verdict has the number."""
    if f["fit"] == "no":
        return ""
    return f"up to {memory(f['total'])} VRAM and RAM" if "total" in f else f"{memory(f['vram'])} VRAM, {memory(f['ram'])} RAM"


def verdict(f: dict) -> str:
    over, cards = memory(f["over"]), ("the card's" if len(f["cards"]) == 1 else "the cards'") + f" {sum(f['cards'])} GB"
    return {
        "fits": "Should fit" if "total" in f else "Fits",
        "together": f"May not fit: {memory(f.get('free', 0))} are free",
        "ssd": f"Slower: {over} are read from the SSD",
        "mlp": f"Slower: {over} run from RAM",
        "vram": f"{NO}needs {memory(f.get('vram', 0), up=True)} VRAM, {memory(f['vram_free'])} of {cards} are usable",
        "ram": f"{NO}needs {memory(f.get('ram', 0), up=True)} RAM, {memory(f['ram_free'])} are free",
        "disk": f"{NO}needs {gb(f['disk'])} of disk, {gb(f['disk_free'] or 0)} are free"}[f["verdict"]]


def link_about(repo: str) -> str:
    return f"From {repo.split('/')[0]} on Hugging Face"


def size_title(quant: str, repo: str) -> str:
    """The size with who made the file: the account on Hugging Face, where it is known."""
    return f"{quant} by {repo.split('/')[0]}" if repo else quant


def size(m: dict) -> str:
    return HERE if m["installed"] else f"{gb(m['download_bytes'])} to download" if m["download_bytes"] else "Downloaded"


def licence(name: str | None) -> str:
    return f"Licence: {name}" if name else "Its page names no licence"


def download(m: dict, models_dir: str) -> str:
    if m["installed"]:
        return f"{m['name']} {m['quant']} is in {models_dir} already."
    if m["estimate"]:
        return f"Downloads {gb(m['download_bytes'])}. Setup first reads the beginning of the files: it tells how large Tegel's own file gets"
    if not m["download_bytes"]:
        return f"The files are downloaded. Makes a file of {gb(m['pack_bytes'])} from them"
    return f"Downloads {gb(m['download_bytes'])} and makes a file of {gb(m['pack_bytes'])} from it"


def unchecked(pack: str) -> str:
    return f"{pack}, not yet compared with its downloaded files"


def leftover(path: str, size: int) -> str:
    return f"An earlier conversion left an unfinished file of {gb(size)}: {path}. If no conversion is running, you can delete it."


def delete(pack: str, models_dir: str) -> str:
    return f"{pack} is ready.\nTegel does not need the downloaded files in {models_dir} any more:"


def config_exists(config: str, another: str) -> dict:
    return {"text": f"{config} is there already.", "replace": "Replace it. The old one stays beside it under another name",
            "beside": f"Keep it, and write {PurePath(another).name}"}


def later(config: str, folder: str, command: list[str]) -> dict:
    return {"text": f"The settings are in {config}. To start Tegel later, run this in {folder}:",
            "command": subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)}
