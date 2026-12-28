"""Measure on this PC what the engine cannot decide by itself, and keep what is faster.

    tegel tune [MODEL] [--config FILE] [--for coding|chat|stories|mix] [--full]
    tegel tune --undo

MODEL is a model of the settings file, by its alias or its file's name; with one model it can be left out. It lists what it tries
first. Each choice is measured in turn, in the order A B B A, with text of the use you name. The faster one is written to the settings
file, and the old file stays beside it. The answers stay the same: nothing here changes the model or the precision of its memory."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from serve import ROOT, bench, doctor, setup_models as table, setup_packs
from serve.config_check import problems
from serve.setup import SetupError, another, doctor_report, write_config
from serve.setup_cli import head, item, number, say, yes
from serve.setup_text import USES, memory
from serve.util.config_json import load_config_json

LIMIT_S = 300                               # no start of the model begins that would end after it
DIE = 6                                     # cores that share a cache: fewer do not use up the RAM's speed, so one die alone cannot be faster
LEAST = 0.03                                # a setting changes only for a turn that is shorter by this part
WRITE, WRITE_MIN, WRITE_S = 256, 64, 20     # tokens written after each question: fewer where a start would write for longer than WRITE_S
KEPT, COLD, NEW = 28000, 8300, 1100         # characters: of the kept chat (about 8,000 tokens), of a new chat (2,000) and of a follow-up's text (300)
FOR = {"coding": "code", "chat": "chat", "stories": "stories", "mix": "mix"}
ASKS = {"code": "Write a new Python class for this module that records every change with a timestamp and can print a report. Answer with code only.",
        "chat": "I am new to this. Which three things should I look at first, and why? Explain in a friendly way.",
        "stories": "Forget the text above. Write a long story about a lighthouse keeper and a storm."}


class TuneError(Exception):
    """Why nothing was measured, in words for the user."""


# ---- what there is to try
# Each of these gives the choices for one setting, the present one first, as (label, entry of the settings file), or says in half a line
# why there is nothing to try.

def card_list(entry: dict) -> list[str]:
    gpu = entry.get("gpu", 0)
    return [str(g) for g in gpu] if isinstance(gpu, list) else str(gpu).split(",")


def on_cards(entry: dict, some: list[str], mode: str | None) -> dict:
    out = {k: v for k, v in entry.items() if k not in ("gpu", "gpu-mode", "gpu-share")}
    return {**out, "gpu": ",".join(some), **({"gpu-mode": mode} if len(some) == 2 else {})}


def fit_of(model: dict, entry: dict, report: dict, some: list[str]) -> dict:
    return table.fit(model, {**report, "usable_gpus": [int(i) for i in some]}, context=entry.get("max-context", 0))


def cards(model: dict, entry: dict, report: dict, _folder: Path) -> list | str:
    """One card or both."""
    known, now = {str(c["index"]): c for c in table.usable_cards(report)}, card_list(entry)
    others = [i for i in known if i not in now]
    if len(now) == 1 and not others:
        return "there is one card"
    if "two-cards" not in model or len(now) > 2 or not all(i in known for i in now):
        return "the settings name cards that tune does not know how to change"
    then = now[:1] if len(now) == 2 else [now[0], others[0]]
    a, b = fit_of(model, entry, report, now), fit_of(model, entry, report, then)
    if b["fit"] == table.NO or b["over"] > a["over"]:
        return "less of the model would lie in memory on one card"

    def label(some):
        return " and ".join(table.short_name(known[i]) for i in some) if len(some) == 2 else f"{table.short_name(known[some[0]])} alone"
    return [(label(now), entry), (label(then), on_cards(entry, then, model["two-cards"]))]


def first_card(_model: dict, entry: dict, report: dict, _folder: Path) -> list | str:
    known, now = {str(c["index"]): table.short_name(c) for c in table.usable_cards(report)}, card_list(entry)
    if len(now) != 2 or not all(i in known for i in now):
        return "one card is used"
    if known[now[0]] == known[now[1]]:
        return "the cards are of one kind"
    return [(known[now[0]], entry), (known[now[1]], on_cards(entry, now[::-1], entry.get("gpu-mode")))]


def drafter(model: dict, entry: dict, _report: dict, folder: Path) -> list | str:
    if "drafter" not in model:
        return "the model has none"
    on, off = dict(model["drafter"]["on"]), dict(model["drafter"]["off"])
    if "mtp" in on:                                             # a file of its own, beside the model's
        on["mtp"] = entry.get("mtp") or Path(entry["model"]).with_name(on["mtp"]).as_posix()
        if not (folder / on["mtp"]).is_file():
            return "its file is not on this PC, tegel setup downloads it"
    now = "mtp" in entry if "mtp" in on else entry.get("spec") != 0
    rest = {k: v for k, v in entry.items() if k not in on.keys() | off.keys()}
    choices = [("on", {**rest, **on}), ("off", {**rest, **off})]
    return choices if now else choices[::-1]


def threads(model: dict, entry: dict, report: dict, _folder: Path) -> list | str:
    """The performance cores alone, the cores of one die, all of them, and the engine's own number: each core as fast as the others and
    near the same cache is the case where all of them are right."""
    cpu = report.get("cpu") or {}
    own, all_cores = cpu.get("expert_threads"), cpu.get("cores")
    if not own or not all_cores:
        return "the CPU's cores are not known"
    if not fit_of(model, entry, report, card_list(entry))["hosted"]:
        return "the cards hold the whole model"
    dies = cpu.get("l3_cores") or []
    now = entry.get("pool-workers") or own
    some = [own, cpu.get("performance_cores") or own, dies[0] if len(dies) > 1 and dies[0] >= DIE else own]
    some = [n for n in dict.fromkeys(some) if 1 < n <= own and n != now]          # more would only spend a quota sooner
    if not some:
        return f"its {all_cores} cores are alike" if all_cores == own else "it has the threads that its quota allows"
    rest = {k: v for k, v in entry.items() if k != "pool-workers"}
    return [(str(now), entry), *((str(n), rest if n == own else {**rest, "pool-workers": n}) for n in some)]


def ngram_table(model: dict, entry: dict, report: dict, _folder: Path) -> list | str:
    """The n-gram table on the drive, of which the system keeps in RAM what was read, or whole in RAM."""
    size, f = model.get("memory", {}).get("ngram", 0), fit_of(model, entry, report, card_list(entry))
    if not size:
        return "the model has none"
    if not hasattr(os, "posix_fadvise"):
        return "tune can measure it only on Linux"
    in_ram = entry.get("ple-io") == "ram"
    if not in_ram and (short := f["ram"] + size - f["ram_free"]) > 0:
        return f"RAM lacks {memory(short, up=True)} to hold it"
    rest = {k: v for k, v in entry.items() if k != "ple-io"}
    choices = [("on the drive", rest), ("in RAM", {**rest, "ple-io": "ram"})]
    return choices[::-1] if in_ram else choices


SETTINGS = {"Cards": cards, "Drafter": drafter, "CPU threads": threads, "N-gram table": ngram_table, "First card": first_card}     # by expected gain


def model_of(entry: dict, folder: Path) -> dict | None:
    """What the setup knows of the entry's model; None: nothing."""
    path, known = folder / entry["model"], table.load()
    return next((m for m in known if m["pack"] == path.name), None) or setup_packs.entry(path, known)


# ---- the measurement

def text_of(use: str) -> list[list[dict]]:
    """The chats of one start: the first gets the server going, each of the others is a turn that is timed. For coding and a mix it is a
    question in a chat that is kept, for chat and stories the beginning of one."""
    def user(text):
        return {"role": "user", "content": text}
    doc = (ROOT / "docs/running.md").read_text(encoding="utf-8")
    if use in ("chat", "stories"):
        return [[user("Say hello.")], [user(doc[:COLD] + "\n\n" + ASKS[use])]]
    code = "".join((ROOT / "serve" / name).read_text(encoding="utf-8") for name in ("engine/process_slots.py", "setup_fetch.py"))
    chat = [user(code[:KEPT] + "\n\nThis is the module I work on. Read it, I have questions about it.")]
    told = {"role": "assistant", "content": "I have read the module. What would you like to know or change?"}
    more = {"code": code[KEPT:KEPT + NEW], "chat": doc[:NEW], "stories": doc[NEW:2 * NEW]}
    return [chat, *([*chat, told, user(f"{more[k]}\n\n{ASKS[k]}")] for k in (("code",) if use == "code" else ASKS))]


def request(base: str, chat: list[dict], count: int) -> dict:
    body = {"model": "tune", "messages": chat, "max_tokens": count, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=LIMIT_S) as r:
            doc = json.load(r)
        used, times = doc["usage"], doc["timings"]
        return {"read": times["prompt_ms"] / 1e3, "write": times["predicted_ms"] / 1e3, "prompt": used["prompt_tokens"],
                "kept": used["prompt_tokens_details"]["cached_tokens"], "written": used["completion_tokens"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise TuneError(f"the server did not answer a question: {e}") from None


class Tune:
    def __init__(self, engine_bin: str, config: Path, use: str, limit: float):
        self.engine_bin, self.config, self.use, self.limit = engine_bin, config, use, limit
        self.start, self.count, self.longest = time.monotonic(), 0, 0.0

    def measure(self, entry: dict, shared: dict) -> dict:
        """Starts the server with this entry and times the turns: seconds of reading and of writing."""
        chats = text_of(self.use)
        entry = {k: v for k, v in entry.items() if not k.startswith("conversation-cache-disk")}         # these chats are nobody's
        with tempfile.TemporaryDirectory(prefix="tegel-tune-") as tmp:
            trial = self.config.with_name(f".{self.config.name}.tune")          # beside the settings, whose paths are relative to them
            try:
                trial.write_text(json.dumps({"version": 2, "engine": shared, "models": [entry]}), encoding="utf-8")
                with bench.OwnServer(self.engine_bin, ["--config", str(trial), "--totals-file", "none"], Path(tmp) / "server.log", quiet) as server:
                    first = request(server.base, chats[0], 16)
                    if not self.count:
                        each = WRITE_S / (len(chats) - 1) * first["written"] / first["write"]
                        self.count = int(max(WRITE_MIN, min(WRITE, each)))
                    turns = [request(server.base, chat, self.count) for chat in chats[1:]]
            finally:
                trial.unlink(missing_ok=True)
        return {"read": sum(t["read"] for t in turns), "write": sum(t["write"] for t in turns), "turns": turns}

    def compare(self, title: str, now: tuple, other: tuple, shared: dict) -> dict:
        """Two choices of a setting, in the order A B B A: what was measured, with what decide() says. It ends as soon as the other one
        cannot win any more. One that this PC cannot run loses."""
        out = {"title": title, "arms": (now, other), "runs": ([], [])}
        for step, arm in enumerate((0, 1, 1, 0)):
            began = time.monotonic()
            if began - self.start + (4 - step) * self.longest > self.limit:
                break
            print(f"  {title}: {out['arms'][arm][0]}", end="", flush=True)
            if title == "N-gram table":
                forget_table(self.config.parent / now[1]["model"])
            try:
                run = self.measure(out["arms"][arm][1], shared)
            except bench.BenchError as e:
                if arm == 0:
                    raise
                print(": does not start", flush=True)
                return {**out, "pick": 0, "decided": True, "gain": None, "failed": str(e)}
            out["runs"][arm].append(run)
            self.longest = max(self.longest, time.monotonic() - began)
            print(f": reading {run['read']:.2f} s, writing {run['write']:.2f} s", flush=True)
            if arm == 1 and turn(run) >= turn(out["runs"][0][0]):
                break
        return {**out, **decide(out["runs"])}


def turn(run: dict) -> float:
    return run["read"] + run["write"]


def forget_table(pack: Path) -> None:
    """Drops the n-gram table from the system's page cache, so that a start finds it as a text that is new to this PC does."""
    file = setup_packs.ModelFile(str(pack))
    at, _ = file.section("gguf")
    found = json.loads(file.read("meta"))["tensors"]["per_layer_token_embd.weight"]
    fd = os.open(pack, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, at + found["offset"], found["bytes"], os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def quiet(_text: str) -> None:
    pass


def decide(runs: tuple[list[dict], list[dict]]) -> dict:
    """The choice to keep: the other one than the present only if both of its runs are shorter than both of the present one, by more than
    the runs of one choice differ and by LEAST. `gain`: the part of the time that it saves."""
    a, b = ([turn(r) for r in arm] for arm in runs)
    if a and b and b[0] >= a[0] and len(b) == 1:                # it cannot win any more
        gain = 1 - b[0] / a[0]
        return {"pick": 0, "decided": gain <= -LEAST, "gain": gain}
    if len(a) < 2 or len(b) < 2:
        return {"pick": 0, "decided": False, "gain": None}
    apart = max(b) < min(a) or max(a) < min(b)
    gain, spread = 1 - sum(b) / sum(a), max(max(a) - min(a), max(b) - min(b)) / (sum(a) / 2)
    clear = apart and abs(gain) > spread and abs(gain) >= LEAST
    return {"pick": int(clear and gain > 0), "decided": clear, "gain": gain}


def seconds(runs: list[dict]) -> dict:
    return {k: sum(r[k] for r in runs) / len(runs) for k in ("read", "write")}


def result_text(r: dict) -> str:
    kept, other = r["arms"][r["pick"]][0], r["arms"][1 - r["pick"]][0]
    what = f"{r['title']}: {'now' if r['pick'] else 'stays'} {kept}"
    if "failed" in r:
        return f"{what}. The model does not start with {other}"
    if r["gain"] is None:
        return f"{what}. Not measured: the time was up; tegel tune --full measures it"
    a, b = seconds(r["runs"][r["pick"]]), seconds(r["runs"][1 - r["pick"]])
    count = len(r["runs"][0][0]["turns"])
    times = (f"{'A turn' if count == 1 else f'{count} turns'} took {sum(a.values()):.1f} s, and {sum(b.values()):.1f} s with {other}. "
             f"Reading {a['read']:.2f} against {b['read']:.2f} s, writing {a['write']:.2f} against {b['write']:.2f} s")
    return f"{what}. {times}" + ("" if r["decided"] else ". That is too close to decide, so nothing was changed")


# ---- the settings file and the note beside it

def note_path(config: Path) -> Path:
    return config.with_name(config.stem + ".tune.json")


def note_of(config: Path) -> dict:
    with contextlib.suppress(OSError, ValueError):
        doc = json.loads(note_path(config).read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    return {}


def write_note(config: Path, engine_bin: str, model: str, use: str, results: list[dict], before: Path | None) -> None:
    version = subprocess.run([engine_bin, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    doc = {"what": "measured on this PC by tegel tune", "date": time.strftime("%Y-%m-%d %H:%M"), "version": version, "model": model, "for": use,
           "before": before.name if before else note_of(config).get("before"), "results": [
               {"setting": r["title"], "text": result_text(r), "runs": {label: runs for (label, _), runs in zip(r["arms"], r["runs"])}} for r in results]}
    note_path(config).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def undo(config: Path) -> str:
    """Puts the settings from before the last change back. The present file is kept under another name."""
    name = note_of(config).get("before")
    old = config.with_name(name) if isinstance(name, str) and name and name == Path(name).name else None
    if old is None or not old.is_file():
        raise TuneError(f"there is nothing to undo for {config}")
    aside = another(config)
    if config.exists():
        config.rename(aside)
    old.rename(config)
    note_path(config).unlink()
    return f"{config.name} is again what it was before the tune. The tuned settings are in {aside.name}."


# ---- the way through it

def pick_model(doc: dict, wanted: str | None) -> int:
    """The number of the entry; `wanted`: its alias or its file's name, or a path that ends in one of them."""
    entries = doc["models"]
    names = [{str(e.get("alias", "")), Path(e["model"]).name, Path(e["model"]).name.removesuffix(".basalt")} for e in entries]
    if wanted is None and len(entries) == 1:
        return 0
    found = [i for i, n in enumerate(names) if wanted and Path(wanted).name in n]
    if len(found) != 1:
        raise TuneError("name one of the models in the settings file: " + ", ".join(str(e.get("alias") or Path(e["model"]).name) for e in entries))
    return found[0]


def in_use(cards: list[dict]) -> str:
    """What other programs hold of the cards now, from half a GB on; empty where the driver does not say."""
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        run = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        rows = [line.rsplit(", ", 1) for line in run.stdout.splitlines()]
        names = [table.short_name(c) for c in cards]
        return ", ".join(f"{int(used) / 1024:.1f} GB of the {short}" for name, used in rows 
                         if int(used) >= 512 and (short := table.short_name({"name": name})) in names)
    return ""


class Tuning:
    """One model of a settings file, and what there is to measure for it."""

    def __init__(self, engine_bin: str, config: Path, wanted: str | None = None, report: dict | None = None, full: bool = False):
        if not config.is_file():
            raise TuneError(f"there is no settings file {config}: tegel setup makes one, or name yours with --config")
        if wrong := problems(str(config), engine_bin):
            raise TuneError(f"{config.name}: " + "; ".join(e["message"] for e in wrong))
        self.engine_bin, self.config, self.doc, self.full = engine_bin, config, load_config_json(str(config)), full
        self.index = pick_model(self.doc, wanted)
        self.entry, self.shared = self.doc["models"][self.index], self.doc.get("engine", {})
        self.name = str(self.entry.get("alias") or Path(self.entry["model"]).name)
        if both := self.shared.keys() & {"gpu", "gpu-mode", "gpu-share", "mtp", "spec", "pool-workers", "ple-io"}:
            raise TuneError(f"{config.name} sets {' and '.join(sorted(both))} for all models under \"engine\": move it to the model first")
        self.report = report or doctor_report(engine_bin)
        self.model = model_of(self.entry, config.absolute().parent)
        found = {title: self.choices(title) for title in SETTINGS} if self.model else {}
        self.trials = {title: c for title, c in found.items() if isinstance(c, list)}
        self.left_out = {title: c for title, c in found.items() if isinstance(c, str)}

    def choices(self, title: str) -> list | str:
        return SETTINGS[title](self.model, self.entry, self.report, self.config.absolute().parent)

    def nothing(self) -> str:
        why = "; ".join(f"{title}: {text}" for title, text in self.left_out.items()) or "tune does not know this model family"
        return f"{self.name}: nothing is left to tune on this PC ({why})."

    def show(self) -> None:
        """What a tune would do, before the question whether to."""
        port = (self.doc.get("server") or {}).get("port", 8080)
        if "loaded" in (bench.get(f"http://127.0.0.1:{port}", "/health") or {}):
            raise TuneError(f"Tegel is running on port {port}: stop it, then start tune again")
        say(f"Tune measures on this PC what is faster for {self.name}:\n")
        for title, choices in self.trials.items():
            say((title, "label"), ": " + " or ".join(label for label, _ in choices), indent=2, hang=4)
        for title, why in self.left_out.items():
            say((f"Not {title}: {why}", "secondary"), indent=2, hang=4)
        starts = sum(4 * (len(c) - 1) for c in self.trials.values())
        used = in_use(table.usable_cards(self.report))
        say(f"\nIt starts the model up to {starts} times and takes "
            + ("as long as that needs, half a minute to two minutes each." if self.full else f"about {LIMIT_S // 60} minutes at most.")
            + " The cards must be free, so close games and other programs that use them" + (f" (in use now: {used})" if used else "")
            + ". Ctrl+C stops it and changes nothing.")

    def run(self, use: str) -> None:
        """Measures, writes the settings if something is faster, and the note beside them."""
        run, results = Tune(self.engine_bin, self.config, use, math.inf if self.full else LIMIT_S), []
        print(flush=True)
        for title in SETTINGS:
            choices = self.choices(title)
            if isinstance(choices, str):
                continue
            now, *others = choices
            for other in others:
                results.append(run.compare(title, now, other, self.shared))
                now = results[-1]["arms"][results[-1]["pick"]]
            self.entry = now[1]
        head("Measured on this PC")
        for r in results:
            say(result_text(r) + ".\n", indent=2)
        before = None
        if any(r["pick"] for r in results):
            models = [self.entry if i == self.index else e for i, e in enumerate(self.doc["models"])]
            before = write_config(self.config, {**self.doc, "models": models}, self.engine_bin)
        write_note(self.config, self.engine_bin, self.name, use, results, before)
        say(f"The new settings are in {self.config.name}, the old ones in {before.name}: tegel tune --undo puts them back." if before
            else f"{self.config.name} stays as it is.", f" The numbers are in {note_path(self.config).name}.")


def ask_use() -> str:
    print()
    for i, title in enumerate(USES.values(), 1):
        item(i, (title, "label"))
    print()
    return list(USES)[number("What do you use it for?", len(USES), len(USES) - 1)]


def tune(engine_bin: str, config: Path, wanted: str | None, use: str | None, full: bool) -> int:
    tuning = Tuning(engine_bin, config, wanted, full=full)
    if not tuning.trials:
        say(tuning.nothing())
        return 0
    if use is None and not sys.stdin.isatty():
        raise TuneError("say what the model is for: --for coding, chat, stories or mix")
    print()
    tuning.show()
    tuning.run(use or ask_use())
    return 0


def main(argv: list[str]) -> int:
    if problems := doctor.environment_problems():
        print("tegel tune: error: " + "\n".join(problems), file=sys.stderr)
        return 1
    from serve import flag_table
    from serve.config import parser_arguments
    ap = argparse.ArgumentParser(prog="tegel tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for key, entry in flag_table.load()["tune"].items():
        ap.add_argument(f"--{key}", **parser_arguments(key, entry))
    a = ap.parse_args(argv)
    config = Path(a.started_in) / a.config if a.config else ROOT / "basalt_config.json"

    def ended(_signum, _frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    try:
        if a.undo:
            say(undo(config))
            return 0
        return tune(a.engine_bin, config, a.model, FOR.get(getattr(a, "for")), a.full)
    except (TuneError, SetupError, bench.BenchError, ValueError, OSError) as e:
        print(f"\ntegel tune: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. The settings are as they were.", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
