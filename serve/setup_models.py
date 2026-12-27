"""The model table of the guided setup (data/setup-models.toml): which models and sizes run on this PC, why the others do not, and
the settings each choice stands for. Pure functions over the table and the report of `tegel doctor --json`.

An entry is one size of a model with everything it shares with the others; `model` in it is the id of the model."""
from __future__ import annotations

import functools
import re
import tomllib
from pathlib import Path

from serve import ROOT

PATH = ROOT / "data" / "setup-models.toml"
GIB = 1 << 30
FAMILIES = {"gtx10": "GTX 10", "gtx16": "GTX 16", "rtx20": "RTX 20", "rtx30": "RTX 30"}
GOOD, SLOW, NO = "good", "slow", "no"       # how a model fits this PC; `slow` runs, with a reason to think twice
RAM_SLACK_GIB = 1                           # what is free changes by this much while nobody does anything
CONTEXT_MIN, CONTEXT_MAX = 2048, 1 << 20


@functools.cache
def load(path: Path = PATH) -> list[dict]:
    with open(path, "rb") as f:
        return [_entry(model, size) for model in tomllib.load(f)["models"] for size in model["sizes"]]


def _entry(model: dict, size: dict) -> dict:
    out = {k: v for k, v in (model | size).items() if k not in ("sizes", "files", "repo", "revision", "licence")}
    source = {k: v for k, v in (model | size).items() if k in ("repo", "revision", "licence", "files")}
    return {"pack": pack_name(source["files"][0]["path"]), "speeds": [], **out, "id": f"{model['id']}/{size['quant']}", "model": model["id"],
            "about": model["about"], "size-about": size.get("about"), "source": source}


def pack_name(path: str) -> str:
    """The pack's name after the first GGUF file it is made from."""
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", path.rsplit("/", 1)[-1]) + ".basalt"


def recommended(sizes: list[tuple[dict, str]]) -> dict | None:
    """The size to preselect, of (entry, fit) from the smallest to the largest: the one to start with, else the next smaller, else the
    next larger that fits well; where none does, the smallest that runs."""
    at = next((i for i, (m, _) in enumerate(sizes) if m["quant"] == m.get("start")), 0)
    return next((m for m, how in [*sizes[at::-1], *sizes[at + 1:]] if how == GOOD), None) or next((m for m, how in sizes if how == SLOW), None)


def family(card: dict) -> str | None:
    """The table's name for a card of doctor's report; None for one Tegel has no kernels for."""
    arch, name = card.get("arch") or "", card.get("name") or ""
    if arch == "7.5":                       # the GTX 16 cards say 7.5 too, and have no tensor cores
        return "rtx20" if "RTX" in name or "Tesla T" in name else "gtx16"
    return {"6.0": "gtx10", "6.1": "gtx10", "8.0": "rtx30", "8.6": "rtx30"}.get(arch)


def short_name(card: dict) -> str:
    return re.sub(r"^(NVIDIA )?(GeForce )?", "", card.get("name") or "unknown card")


def usable_cards(report: dict) -> list[dict]:
    """The cards this program runs on, the one with the most memory first (of equal ones the newest): it becomes the main card."""
    usable = report.get("usable_gpus") or []
    cards = [c for c in report.get("gpus") or [] if c.get("index") in usable and family(c)]
    return sorted(cards, key=lambda c: (-round((c.get("vram_mib") or 0) / 1024), -float(c["arch"]), c["index"]))


def cards_for(model: dict, report: dict) -> list[dict]:
    """The cards this model would use here: two at most, one where it takes no second."""
    fitting = [c for c in usable_cards(report) if family(c) in model["cards"] and (c.get("vram_mib") or 0) >= model["vram-mib"]]
    return fitting[:2 if "two-cards" in model else 1]


def download_bytes(model: dict) -> int:
    return sum(f["bytes"] for f in model["source"]["files"])


def _card_reason(model: dict, report: dict) -> str:
    cards = usable_cards(report)
    if not any(family(c) in model["cards"] for c in cards):
        have = " and ".join(sorted({f"{FAMILIES[family(c)]} cards" for c in cards})) or "this card"
        return f"it has not run on {have} yet, only on {', '.join(FAMILIES[f] for f in model['cards'])}"
    return f"it has not run on a card with less than {round(model['vram-mib'] / 1024)} GB of memory"


def fit(model: dict, report: dict, disk_needed: int, disk_free: int | None) -> tuple[str, list[str]]:
    """How the model fits, and each reason in words. `disk_needed`: bytes still to be written. Too little RAM is never a no: what
    it does not hold is read from the SSD, and most of the limits are only the smallest PC a model was tested on."""
    cards, ram = cards_for(model, report), report.get("ram") or {}
    total, free = ((ram.get(k) or 0) / 1024 for k in ("total_mib", "available_mib"))
    no, slow = [], []
    if not cards:
        no.append(_card_reason(model, report))
    elif len(cards) < model.get("tested-cards", 1):
        slow.append("it has not been tested on one card, only on two")
    if total and total < model.get("ram-gib", 0):
        slow.append(f"it has not been tested with less than {_marketed(model['ram-gib'])} GB of RAM, and this PC has {total:.0f} GB")
    memory = total + sum(c["vram_mib"] or 0 for c in cards) / 1024
    if model.get("estimate") and total and download_bytes(model) / GIB > memory:
        slow.append(f"it is larger than the RAM and the cards of this PC together ({memory:.0f} GB): what does not fit is read from the SSD")
    whole = model.get("ram-free-gib", 0)
    if free and free < whole - RAM_SLACK_GIB:
        slow.append(f"it is fastest with {whole} GB of free RAM, and " +
                    (f"{free:.0f} GB are free now. Closing other programs helps" if total >= whole + 2 else "this PC has less")
                    + ": what does not fit is read from the SSD")
    if disk_free is not None and disk_needed > disk_free:
        no.append(f"it needs {disk_needed / 1e9:.0f} GB of free disk while both files are there, and {disk_free / 1e9:.0f} GB are free")
    return (NO if no else SLOW if slow else GOOD), no or slow


def _marketed(gib: float) -> int:
    """The size a PC with at least so much RAM is sold with: 14 is 16, 22 is 24, 30 is 32."""
    return next((n for n in (8, 16, 24, 32, 48, 64, 96, 128) if n >= gib), round(gib))


def speed(model: dict, cards: list[dict]) -> dict | None:
    """The measured row for exactly these cards; None where the docs have none."""
    names = [short_name(c) for c in cards]
    return next((s for s in model["speeds"] if s["cards"] == names
                 and all((c.get("vram_mib") or 0) >= s.get("vram-mib", 0) for c in cards)), None)


def presets(model: dict, cards: list[dict]) -> list[dict]:
    """The choices of the settings step, the recommended first: {"id", "title", "text", "settings"}."""
    context = model["context"]["two" if len(cards) > 1 else "one"]
    base = {"gpu": ",".join(str(c["index"]) for c in cards)}
    if len(cards) > 1:
        base["gpu-mode"] = model["two-cards"]
    base |= model.get("settings", {})
    small = min(8192, context["recommended"])
    out = [{"id": "recommended", "title": "Recommended", "settings": {**base, "max-context": context["recommended"]},
            "text": f"A chat can have {context['recommended']:,} tokens"}]
    if "longer" in context:
        out.append({"id": "longer", "title": "Longer context", "settings": {**base, "max-context": context["longer"]},
                    "text": f"Up to {context['longer']:,} tokens, for long documents and code. A long chat takes card memory and gets slower"})
    out.append({"id": "roomy", "title": "Leave room for other programs",
                "settings": {**base, "max-context": small, "vram-reserve-mib": 1024, "idle-unload": 600},
                "text": f"{small:,} tokens, 1 GiB of each card stays free, and the model leaves the memory after 10 minutes without a question"})
    return out


def details(model: dict, cards: list[dict], settings: dict) -> list[dict]:
    """What a person who tunes can change, with its present value: {"key", "label", "value", "choices" or "min" and "max"}."""
    out = [{"key": "max-context", "label": "Longest chat, in tokens", "value": settings["max-context"], "min": CONTEXT_MIN, "max": CONTEXT_MAX}]
    if len(cards) > 1:
        choices = [settings["gpu"], *(str(c["index"]) for c in cards)]
        out.append({"key": "gpu", "label": "Cards (" + ", ".join(f"{c['index']}: {short_name(c)}" for c in cards) + ")",
                    "value": settings["gpu"], "choices": list(dict.fromkeys(choices))})
    out += [{"key": "vram-reserve-mib", "label": "Card memory left free, in MiB (0: the model's own choice)",
             "value": settings.get("vram-reserve-mib", 0), "min": 0, "max": 8192},
            {"key": "ram-reserve-mib", "label": "RAM left free, in MiB", "value": settings.get("ram-reserve-mib", 2048), "min": 1024, "max": 65536},
            {"key": "idle-unload", "label": "Unload the model after so many seconds without a question (0: never)",
             "value": settings.get("idle-unload", 0), "min": 0, "max": 86400},
            {"key": "port", "label": "Port of the server", "value": settings["port"], "min": 1024, "max": 65535}]
    return out


def changed(settings: dict, fields: list[dict], changes: dict) -> dict:
    """`settings` with a person's changes, each checked against its field. ValueError names the one that is wrong."""
    out, known = dict(settings), {f["key"]: f for f in fields}
    for key, value in changes.items():
        field = known.get(key)
        if field is None:
            raise ValueError(f"{key} cannot be changed here")
        if "choices" in field:
            if value not in field["choices"]:
                raise ValueError(f"{field['label']}: one of {', '.join(field['choices'])}")
        elif not isinstance(value, int) or isinstance(value, bool) or not field["min"] <= value <= field["max"]:
            raise ValueError(f"{field['label']}: a whole number from {field['min']:,} to {field['max']:,}")
        out[key] = value
    if "," not in out["gpu"]:
        out.pop("gpu-mode", None)
    return {k: v for k, v in out.items() if not (v == 0 and k in ("vram-reserve-mib", "idle-unload"))}
