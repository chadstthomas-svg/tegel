"""The words of the guided setup, for the terminal and the page alike: pure functions over what `Setup.view()` holds."""
from __future__ import annotations

import math
import os
import shlex
import subprocess
from pathlib import PurePath

from serve import setup_disk as disk

GB = 1e9
HEADINGS = {"check": "Checking this PC", "choose": "Which model?", "look": "Looking at Hugging Face", "inspect": "Getting the model",
            "confirm": "Ready to download", "use": "What is it for?", "download": "Getting the model", "convert": "Getting the model",
            "verify": "Getting the model", "settings": "How should it run?", "ready": "Tegel is set up", "start": "Starting Tegel",
            "running": "Tegel is running", "failed": "That did not work"}
STAGES = {"This PC": ("check",), "Model": ("choose", "look", "inspect", "confirm", "use", "download", "convert", "verify"), "Settings": ("settings",),
          "Start": ("ready", "start", "running")}
OWN = "Set the values yourself"
LINK = {"title": "Another model from Hugging Face", "text": "A link to a repository with GGUF files or to one of its files, or its name as owner/repository",
        "button": "Look at it"}
HERE, SHORT, NOT_HERE, NO = "On this PC", "Not recommended on this PC", "Does not fit this PC", "Does not fit: "     # the headings of the models
DRIVES = {"nvme": "NVMe SSD", "sata": "SATA SSD", "hard": "Hard disk", "usb": "USB drive", "other": "Drive of a kind that Tegel cannot tell"}
USES = {"code": "Coding", "chat": "Chat", "stories": "Writing stories", "mix": "A mix"}
GOES_ON = "What is downloaded stays: the download goes on where it was, also when Tegel or the PC was closed."


def gb(n: float) -> str:
    return f"{n / 1e3:.0f} KB" if n < 1e6 else f"{n / 1e6:.0f} MB" if n < GB else f"{n / GB:.1f} GB" if n < 10 * GB else f"{n / GB:.0f} GB"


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
    return f"{memory(f['total'])} VRAM and RAM without the chat" if "total" in f else f"{memory(f['vram'])} VRAM, {memory(f['ram'])} RAM"


def drafter(source: dict | None) -> dict:
    """`source`: where a drafter with a file of its own comes from."""
    text = ("This model has a drafter: a small extra model that proposes the next words. The model checks each of them, so the answers stay the "
            "same and only the speed changes.")
    if source:
        text += f" It is a download of its own, {source['repo']} on Hugging Face. {licence(source.get('licence'))}"
    return {"title": "Use the drafter", "text": text}


def tokens(n: int) -> str:
    return f"{n >> 10}K" if n % 1024 == 0 else f"{n:,}"


def percent(lo: int, hi: int) -> str:
    """How much faster, or slower."""
    a, b = sorted((abs(lo), abs(hi)))
    return f"{a if a == b else f'{a} to {b}'} % {'faster' if hi > 0 else 'slower'}"


def uses(gains: dict | None) -> list[dict]:
    """What a model with a drafter can be for: {"id", "title", "text", "drafts"}. `gains`: what was measured (setup_models.gains); the
    drafter is recommended where it wrote faster, and for a mix."""
    out = []
    for key, title in USES.items():
        gain = gains and gains.get(key)
        on, text = not gain or gain[1] > 0, ""
        if gain:
            text = f"With the drafter {percent(*gain)}, measured on {gains['on']}" + ("" if on else ". So it is off for stories")
        out.append({"id": key, "title": title, "text": text, "drafts": on})
    return out


def preset(p: dict) -> str:
    """What a choice of settings does; `p` is one of setup_models.presets."""
    if p["id"] == "roomy":
        card = "the" if len(p["fit"]["cards"]) == 1 else "each"
        text = (f"Also up to {tokens(p['settings']['max-context'])} tokens" + (", with the chat in RAM" if p["fit"]["history"] else "")
                + (f". Keeps 1 GB of {card} card free and u" if p["spare"] else ". U") + "nloads the model after 10 minutes without a question")
        return text + ("" if p["fit"]["fit"] == "good" else f". {verdict(p['fit'])}")
    text = f"A chat can have up to {tokens(p['settings']['max-context'])} tokens. {takes(p['fit'])}" + (", with the chat in RAM" if p["fit"]["history"] else "")
    return text + ("" if p["fit"]["fit"] == "good" else f". {verdict(p['fit'])}")


def basis(context: int) -> str:
    return f"VRAM and RAM are those for a chat of up to {tokens(context)} tokens."


def short(name: str, f: dict) -> str:
    """What to know before a model is taken that runs only with shorter chats."""
    return (f"{name} runs on this PC only with chats of up to {tokens(f['context'])} tokens. The instructions and tools of a coding agent alone can fill "
            f"much of that. Setup sets this limit.")


def verdict(f: dict) -> str:
    if f["verdict"] == "short":
        return (f"Not recommended: a chat of {tokens(f['wanted'])} tokens does not fit, {tokens(f['context'])} does"
                + (f". {verdict({**f, 'verdict': f['slower']})}" if f["slower"] else ""))
    over, chat = memory(f["over"]), f"for a chat of {tokens(f['context'])} tokens"
    cards = ("the card's" if len(f["cards"]) == 1 else "the cards'") + f" {sum(f['cards'])} GB"
    return {
        "fits": "Should fit" if "total" in f else "Fits",
        "together": f"May not fit: {memory(f.get('free', 0))} are free",
        "ssd": f"Slower: {over} are read from the SSD",
        "bare": f"Slower: a full chat leaves no room for experts on the card{'s' if len(f['cards']) > 1 else ''}, so the CPU computes them",
        "mlp": f"Slower: {over} run from RAM",
        "vram": f"{NO}needs {memory(f.get('vram', 0), up=True)} VRAM {chat}, {memory(f['vram_free'])} of {cards} are usable",
        "ram": f"{NO}needs {memory(f.get('ram', 0), up=True)} RAM {chat}, {memory(f['ram_free'])} are free",
        "disk": f"{NO}needs {gb(f['disk'])} of disk, {gb(f['disk_free'] or 0)} are free"}[f["verdict"]]


def chats(model: str, port: int, writes: dict, drives: list[dict]) -> dict:
    """The offer to keep chats on disk. `writes`: setup_disk.writes(); `drives`: setup_disk.drive() with their `sizes`."""
    many = f"{disk.CHAT:,}"

    def row(i: int, d: dict) -> dict:
        speed = disk.SPEED.get(d["kind"])
        back = f"A chat of {many} tokens comes back in about {math.ceil(writes['chat'] / speed)} s. " if speed else ""
        years = disk.years(d["total"], writes["heavy"])
        wear = "It does not wear from writes as an SSD does." if d["kind"] == disk.HARD else (
            f"With agents at work all day an SSD of this size reaches the writes that makers of common ones rate them for "
            f"({disk.RATED} TB for each TB) after about {years:.{0 if years >= 3 else 1}f} years.")
        return {"id": str(i), "title": f"{DRIVES[d['kind']]}, {gb(d['free'])} free", "text": f"{d['folder']}. {back}{wear}",
                "sizes": [{"id": str(n), "title": f"{n} GB", "text": f"about {int((n << 30) // writes['chat'])} chats of {many} tokens"} for n in d["sizes"]]}
    return {"title": "Also keep chats on disk", "folder": "Another folder",
            "page_folder": "For another folder, set conversation-cache-dir in the settings file afterwards.",
            "text": ["Tegel keeps chats in RAM. They are there again at once, and nothing is written, until it ends or RAM is short. If RAM is often short, "
                     "more RAM is the best answer, then a hard disk that is already there, then a second SSD. On a drive the chats also outlive a restart.",
                     f"An SSD wears from writes, and this can write a lot. For {model} it is about {gb(writes['light'])} a day with two chats of {many} tokens, "
                     f"and about {gb(writes['heavy'])} with agents at work all day, calculated from two days of one user's log. A smaller limit does not write "
                     "less, it only keeps fewer chats. The numbers for the drives are calculated too.",
                     "The files hold what was said, not encrypted. Only your account on this PC can read them. To delete them, delete the folder while Tegel "
                     f"is not running, or run: curl -X POST http://127.0.0.1:{port}/v1/cache/clear"],
            "drives": [row(i, d) for i, d in enumerate(drives)]}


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
    return downloads([(m["download_bytes"], m["pack_bytes"])])


def downloads(parts: list[tuple[int, int]]) -> str:
    """`parts`: of each file that is still to be made, the bytes to download and those of the file."""
    load, made = sum(p[0] for p in parts), " and ".join(gb(p[1]) for p in parts)
    if not parts:
        return ""
    files = f"{'files' if len(parts) > 1 else 'a file'} of {made}"
    return f"Downloads {gb(load)} and makes {files} from it" if load else f"The files are downloaded. Makes {files} from them"


def unchecked(pack: str) -> str:
    return f"{pack}, not yet compared with its downloaded files"


def leftover(path: str, size: int) -> str:
    return f"An earlier conversion left an unfinished file of {gb(size)}: {path}. If no conversion is running, you can delete it."


def delete(models_dir: str) -> str:
    return f"Tegel's own files are made and checked. It does not need the downloaded ones in {models_dir} any more:"


def config_exists(config: str, another: str) -> dict:
    return {"text": f"{config} is there already.", "replace": "Replace it. The old one stays beside it under another name",
            "beside": f"Keep it, and write {PurePath(another).name}"}


def tune(command: list[str]) -> dict:
    """`command`: the one that starts the server."""
    return {"text": "Tune measures on this PC which settings are faster, in about 5 minutes. Run it there while Tegel is not running:",
            "command": shell([command[0], "tune", *command[2:]])}


def shell(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def later(config: str, folder: str, command: list[str]) -> dict:
    return {"text": f"The settings are in {config}. To start Tegel later, run this in {folder}:",
            "command": shell(command)}
