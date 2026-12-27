"""The words of the guided setup, for the terminal and the page alike: pure functions over what `Setup.view()` holds."""
from __future__ import annotations

import subprocess
from pathlib import PurePath

GB = 1e9
HEADINGS = {"check": "Checking this PC", "choose": "Which model?", "download": "Getting the model", "convert": "Getting the model",
            "verify": "Getting the model", "settings": "How should it run?", "ready": "Tegel is set up", "start": "Starting Tegel",
            "running": "Tegel is running", "failed": "That did not work"}
STAGES = {"This PC": ("check",), "Model": ("choose", "download", "convert", "verify"), "Settings": ("settings",), "Start": ("ready", "start", "running")}
OWN = "Set the values yourself"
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
    """What stands under a model's name."""
    out = [m["about"]]
    if s := m["speed"]:
        out.append(f"Measured with {' and '.join(m['cards'])}: writes {s['write']:.0f} tokens a second, reads {s['read']:,} "
                   f"(prompt of {s['prompt']:,} tokens)")
    return out + [f"But {reason}" for reason in m["why"]]


def size(m: dict) -> str:
    return "installed" if m["installed"] else f"{gb(m['download_bytes'])} to download"


def licence(m: dict) -> str:
    return f"Licence: {m['licence']}" if m["licence"] else "Its page names no licence"


def download(m: dict, models_dir: str) -> str:
    if m["installed"]:
        return f"{m['name']} {m['quant']} is in {models_dir} already."
    return f"Tegel downloads {gb(m['download_bytes'])} to {models_dir} and makes its own file of {gb(m['pack_bytes'])} from it."


def leftover(path: str, size: int) -> str:
    return f"An earlier conversion left an unfinished file of {gb(size)}: {path}. If no conversion is running, you can delete it."


def delete(pack: str) -> str:
    return f"{pack} is ready, and it holds what the downloaded files hold. Tegel does not need them any more."


def config_exists(config: str, another: str) -> dict:
    return {"text": f"{config} is there already.", "replace": "Replace it. The old one stays beside it under another name",
            "beside": f"Keep it, and write {PurePath(another).name}"}


def later(config: str, command: list[str]) -> dict:
    return {"text": f"The settings are in {config}. To start Tegel later:", "command": subprocess.list2cmdline(command)}
