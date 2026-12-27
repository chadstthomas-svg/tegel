"""The words of the guided setup, for the terminal and the page alike: pure functions over what `Setup.view()` holds."""
from __future__ import annotations

import subprocess
from pathlib import PurePath

GB = 1e9
HEADINGS = {"check": "Checking this PC", "choose": "Which model?", "download": "Getting the model", "convert": "Getting the model",
            "verify": "Getting the model", "look": "Looking at Hugging Face", "inspect": "Getting the model", "settings": "How should it run?", "ready": "Tegel is set up", "start": "Starting Tegel",
            "running": "Tegel is running", "failed": "That did not work"}
STAGES = {"This PC": ("check",), "Model": ("choose", "look", "inspect", "download", "convert", "verify"), "Settings": ("settings",), "Start": ("ready", "start", "running")}
OWN = "Set the values yourself"
UNTESTED = "This model has not been tested with Tegel"
UNTESTED_SIZE = "Not tested with Tegel"
LINK = {"title": "Another model from Hugging Face", "text": "A link to a repository with GGUF files or to one of its files, or its name as owner/repository",
        "button": "Look at it"}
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
    if pc["disk_free_bytes"] is not None:
        out.append(f"{gb(pc['disk_free_bytes'])} free for {models_dir}")
    return out


def model(m: dict) -> list[str]:
    """What stands under a model's name; `m` has its sizes."""
    pick = next((s for s in m["sizes"] if s["id"] == m["size"]), None)
    if pick is None:
        return [m["about"]]
    speed = f"{pick['speed']['write']:.0f} tokens a second on {' and '.join(pick['cards'])}, " if pick["speed"] else ""
    download = "installed" if pick["installed"] else f"{gb(pick['download_bytes'])} to download"
    return [m["about"], f"{pick['title']}: {speed}{download}", *but(m)]


def but(m: dict) -> list[str]:
    return [f"But {reason}" for reason in m["why"]]


def link_about(tested: list[str]) -> str:
    return f"Tested with Tegel: {', '.join(tested)}. Its other sizes have not been tested" if tested else UNTESTED


def one_size(m: dict) -> list[str]:
    """What stands under a size."""
    out = [m["about"]] if m["about"] else []
    if m["same_word"]:
        out.append(f"Picks the same next word as the original model {m['same_word']} % of the time")
    if m["estimate"]:
        out.append(f"Estimated: {gb(m['download_bytes'])} of RAM and card memory together hold all of it")
    if s := m["speed"]:
        out.append(f"Measured on {' and '.join(m['cards'])}: writes {s['write']:.0f} tokens a second, reads {s['read']:,} "
                   f"(prompt of {s['prompt']:,} tokens)")
    return out + but(m)


def size_title(m: dict) -> str:
    """The size with who made the file: the account on Hugging Face."""
    return f"{m['quant']} by {m['source']['repo'].split('/')[0]}"


def size(m: dict) -> str:
    if m["installed"]:
        return "installed"
    return f"{gb(m['download_bytes'])} to download, {'about ' if m['estimate'] else ''}{gb(m['disk_bytes'])} of free disk needed"


def licence(name: str | None) -> str:
    return f"Licence: {name}" if name else "Its page names no licence"


def download(m: dict, models_dir: str) -> str:
    if m["installed"]:
        return f"{m['name']} {m['quant']} is in {models_dir} already."
    return f"Tegel downloads {gb(m['download_bytes'])} to {models_dir} and makes its own file of {'about ' if m['estimate'] else ''}{gb(m['pack_bytes'])} from it."


def leftover(path: str, size: int) -> str:
    return f"An earlier conversion left an unfinished file of {gb(size)}: {path}. If no conversion is running, you can delete it."


def delete(pack: str) -> str:
    return f"{pack} is ready, and it holds what the downloaded files hold. Tegel does not need them any more."


def config_exists(config: str, another: str) -> dict:
    return {"text": f"{config} is there already.", "replace": "Replace it. The old one stays beside it under another name",
            "beside": f"Keep it, and write {PurePath(another).name}"}


def later(config: str, command: list[str]) -> dict:
    return {"text": f"The settings are in {config}. To start Tegel later:", "command": subprocess.list2cmdline(command)}
