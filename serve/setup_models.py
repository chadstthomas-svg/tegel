"""The model table of the guided setup (data/setup-models.toml): which models and sizes this program runs, what memory each takes on this
PC, and the settings each choice stands for. Pure functions over the table and the report of `tegel doctor --json`.

An entry is one size of a model with everything it shares with the others; `model` in it is the id of the model."""
from __future__ import annotations

import functools
import re
import tomllib
from pathlib import Path

from serve import ROOT

PATH = ROOT / "data" / "setup-models.toml"
GIB, MIB = 1 << 30, 1 << 20
FAMILIES = {"6.0", "6.1", "7.5", "8.0", "8.6"}      # doctor's `arch` of the cards Tegel has kernels for
GOOD, SLOW, NO = "good", "slow", "no"       # how a size fits this PC; `slow` runs, with a part of it outside the memory it should lie in
DRIVER = 600 * MIB                          # of each card, taken by the driver and a desktop
PROGRAM = 4 * GIB                           # free RAM beside what a model holds: 2 GiB the program takes, 2 it leaves free (--ram-reserve-mib)
PINNED = 1 + 1 / 36                         # the driver's list of page-locked RAM (pin_tracking_bytes)
MAPPED = 1 / 512                            # the card's table of it (pin_mapping_bytes)
CONTEXT_MIN, CONTEXT_MAX = 2048, 1 << 20


@functools.cache
def load(path: Path = PATH) -> list[dict]:
    with open(path, "rb") as f:
        return [_entry(model, size) for model in tomllib.load(f)["models"] for size in model["sizes"]]


def _entry(model: dict, size: dict) -> dict:
    out = {k: v for k, v in (model | size).items() if k not in ("sizes", "files", "repo", "revision", "licence")}
    source = {k: v for k, v in (model | size).items() if k in ("repo", "revision", "licence", "files")}
    return {"pack": pack_name(source["files"][0]["path"]), **out, "id": f"{model['id']}/{size['quant']}", "model": model["id"], "source": source}


def pack_name(path: str) -> str:
    """The pack's name after the first GGUF file it is made from."""
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", path.rsplit("/", 1)[-1]) + ".basalt"


def recommended(sizes: list[tuple[dict, dict]]) -> dict | None:
    """The size to preselect, of (entry, what fit() says) from the smallest to the largest: the largest that fits, else the smallest that
    runs. The n-gram table stays in the file, and every token waits for its rows where RAM has no room to keep them: a size with a larger
    table than the smallest one's must leave room for it. A size whose need is only guessed comes after those with a known one, and
    there the largest that the cards hold alone goes first."""
    good = [(m, f) for m, f in reversed(sizes) if f["fit"] == GOOD]
    known = [(m, f) for m, f in good if "memory" in m]
    least = min((m["memory"]["ngram"] for m, _ in known), default=0)
    return (next((m for m, f in known if m["memory"]["ngram"] <= least or f["ram"] + m["memory"]["ngram"] <= f["ram_free"]), None)
            or next((m for m, f in good if f.get("total", 0) <= f.get("vram_free", 0)), None)       # guessed, but all of it on the cards
            or next((m for m, _ in good), None) or next((m for m, f in sizes if f["fit"] == SLOW), None))


def runs(model: dict, report: dict) -> bool:
    """Whether this program has the model's architecture and reads its experts, as doctor says."""
    return model["arch"] in report["models"] and not experts_refused(model["expert-types"], report["expert_types"])


def experts_refused(types: list[list[str]], groups: list[list[str]]) -> str:
    """What the program does not read of the experts, by doctor's `expert_types`; empty when it reads all."""
    for gate, up, down in types:
        if gate != up:
            return f"one of its layers has the experts' gate rows in {gate} and their up rows in {up}, and Tegel reads only layers where both are the same"
        if not any(up in g and down in g for g in groups):
            return f"Tegel does not read experts in {up}" + (f" with {down}" if down != up else "")
    return ""


def short_name(card: dict) -> str:
    return re.sub(r"^(NVIDIA )?(GeForce )?", "", card.get("name") or "unknown card")


def usable_cards(report: dict) -> list[dict]:
    """The cards this program runs on, the one with the most memory first (of equal ones the newest): it becomes the main card."""
    usable = report.get("usable_gpus") or []
    cards = [c for c in report.get("gpus") or [] if c.get("index") in usable and c.get("arch") in FAMILIES]
    return sorted(cards, key=lambda c: (-round((c.get("vram_mib") or 0) / 1024), -float(c["arch"]), c["index"]))


def free_vram(card: dict) -> int:
    return max(0, (card.get("vram_mib") or 0) * MIB - DRIVER)


def cards_for(model: dict, report: dict) -> list[dict]:
    """The cards this model would use here: the main card, and a second one where the model takes two and that one has room for a part of it."""
    main, *others = usable_cards(report)
    if "two-cards" not in model or not others:
        return [main]
    own = (model["takes"]["card-mib"] + model["takes"]["lent-mib"]) * MIB if "takes" in model else 0
    return [main, others[0]] if free_vram(others[0]) > own else [main]


def download_bytes(model: dict) -> int:
    return sum(f["bytes"] for f in model["source"]["files"])


def context_of(model: dict, cards: list[dict]) -> dict:
    return model["context"]["two" if len(cards) > 1 else "one"]


def vram(model: dict, cards: list[dict], context: int) -> float:
    """Card memory for all that the model does not have to keep there, of a mixture of experts without any expert."""
    takes, held = model["takes"], model["memory"]
    return held["card"] + context * takes["context-kib"] * 1024 + len(cards) * takes["card-mib"] * MIB + held["experts"] * MAPPED


def fit(model: dict, report: dict, disk_needed: int, disk_free: int | None) -> dict:
    """What the size takes on this PC, in bytes, and how that fits: {"fit", "verdict", "vram", "ram", "over", ...}. `over` is what lies
    outside the memory it should lie in. `disk_needed`: bytes still to be written. Too little RAM for the experts is never a no: the
    others are read from the SSD."""
    cards, ram_free = cards_for(model, report), ((report.get("ram") or {}).get("available_mib") or 0) * MIB
    room = sum(map(free_vram, cards))
    out = {"disk": disk_needed, "disk_free": disk_free, "ram_free": ram_free, "over": 0, "vram_free": room,
           "cards": [round((c.get("vram_mib") or 0) / 1024) for c in cards]}

    def answer(how, verdict, **more):
        if disk_free is not None and disk_needed > disk_free and how != NO:
            how, verdict = NO, "disk"
        return {**out, **more, "fit": how, "verdict": verdict}
    if "memory" not in model:                               # a file behind a link, before its header is read: all it can take
        total = download_bytes(model) + PROGRAM
        return answer(*((SLOW, "together") if total > room + ram_free else (GOOD, "fits")), total=total, free=room + ram_free)
    held = model["memory"]
    need = vram(model, cards, context_of(model, cards)["recommended"])
    if held["experts"]:
        spare = room - need - len(cards) * model["takes"]["lent-mib"] * MIB     # card memory that spares RAM the experts in it
        outside = max(0, held["experts"] - max(0, spare))
    else:
        outside = max(0, need - room)                       # a dense model's MLPs that run from RAM
    out |= {"vram": need, "ram": outside * PINNED + held["table"] + PROGRAM}
    short = out["ram"] - ram_free
    if need - held["mlp"] > room:
        return answer(NO, "vram", vram=need - held["mlp"])
    if held["experts"]:
        return answer(SLOW, "ssd", over=min(short, outside)) if short >= GIB else answer(GOOD, "fits")
    if outside and short > 0:
        return answer(NO, "ram")
    return answer(SLOW, "mlp", over=outside) if outside else answer(GOOD, "fits")


def presets(model: dict, cards: list[dict]) -> list[dict]:
    """The choices of the settings step, the recommended first: {"id", "title", "text", "settings"}."""
    context = context_of(model, cards)
    base = {"gpu": ",".join(str(c["index"]) for c in cards)}
    if len(cards) > 1:
        base["gpu-mode"] = model["two-cards"]
    base |= model.get("settings", {})
    small = min(8192, context["recommended"])
    out = [{"id": "recommended", "title": "Recommended", "settings": {**base, "max-context": context["recommended"]},
            "text": f"A chat can have {context['recommended']:,} tokens"}]
    if "longer" in context and vram(model, cards, context["longer"]) <= sum(map(free_vram, cards)):
        out.append({"id": "longer", "title": "Longer context", "settings": {**base, "max-context": context["longer"]},
                    "text": f"Up to {context['longer']:,} tokens, for long documents and code. The longer a chat, the slower"})
    out.append({"id": "roomy", "title": "Leave room for other programs",
                "settings": {**base, "max-context": small, "vram-reserve-mib": 1024, "idle-unload": 600},
                "text": f"{small:,} tokens, keeps 1 GB of each card free, unloads after 10 minutes without a question"})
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
