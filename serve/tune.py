"""Measure on this PC what the engine cannot decide by itself, and keep the faster setting: the drafter on or off, one card or both.

    tegel tune [MODEL] [--config FILE] [--for coding|chat|stories|mix]
    tegel tune --undo

MODEL is a model of the settings file, by its alias or its file's name; with one model it can be left out. Each choice is measured in
turn, twice a side in the order A B B A, with text of the use you name. The faster one is written to the settings file, and the
old file stays beside it. The answers stay the same: nothing here changes the model or the precision of its memory."""
from __future__ import annotations

import argparse
import contextlib
import json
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
from serve.setup_text import USES
from serve.util.config_json import load_config_json

LIMIT_S = 300                               # no start of the model begins that would end after it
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

def card_list(entry: dict) -> list[str]:
    gpu = entry.get("gpu", 0)
    return [str(g) for g in gpu] if isinstance(gpu, list) else str(gpu).split(",")


def on_cards(entry: dict, some: list[str], mode: str | None) -> dict:
    out = {k: v for k, v in entry.items() if k not in ("gpu", "gpu-mode", "gpu-share")}
    return {**out, "gpu": ",".join(some), **({"gpu-mode": mode} if len(some) == 2 else {})}


def cards_trial(model: dict, entry: dict, report: dict, _folder: Path) -> dict | None:
    """One card or both, unless less of the model would then lie in memory."""
    cards, now = {str(c["index"]): c for c in table.usable_cards(report)}, card_list(entry)
    others = [i for i in cards if i not in now]
    if "two-cards" not in model or not all(i in cards for i in now) or len(now) > 2 or (len(now) == 1 and not others):
        return None
    then = now[:1] if len(now) == 2 else [now[0], others[0]]
    a, b = (table.fit(model, {**report, "usable_gpus": [int(i) for i in some]}, context=entry.get("max-context", 0)) for some in (now, then))
    if b["fit"] == table.NO or b["over"] > a["over"]:
        return None

    def label(some):
        return " and ".join(table.short_name(cards[i]) for i in some) if len(some) == 2 else f"{table.short_name(cards[some[0]])} alone"
    return {"title": "Cards", "arms": [(label(now), entry), (label(then), on_cards(entry, then, model["two-cards"]))]}


def first_card_trial(_model: dict, entry: dict, report: dict, _folder: Path) -> dict | None:
    """Which of two different cards comes first."""
    cards, now = {str(c["index"]): table.short_name(c) for c in table.usable_cards(report)}, card_list(entry)
    if len(now) != 2 or not all(i in cards for i in now) or cards[now[0]] == cards[now[1]]:
        return None
    return {"title": "First card", "arms": [(cards[now[0]], entry), (cards[now[1]], on_cards(entry, now[::-1], entry.get("gpu-mode")))]}


def drafter_trial(model: dict, entry: dict, _report: dict, folder: Path) -> dict | None:
    if "drafter" not in model:
        return None
    on, off = dict(model["drafter"]["on"]), dict(model["drafter"]["off"])
    if "mtp" in on:                                             # a file of its own, beside the model's
        on["mtp"] = entry.get("mtp") or Path(entry["model"]).with_name(on["mtp"]).as_posix()
        if not (folder / on["mtp"]).is_file():
            return None
    now = "mtp" in entry if "mtp" in on else entry.get("spec") != 0
    rest = {k: v for k, v in entry.items() if k not in on.keys() | off.keys()}
    arms = [("on", {**rest, **on}), ("off", {**rest, **off})]
    return {"title": "Drafter", "arms": arms if now else arms[::-1]}


TRIALS = (cards_trial, drafter_trial, first_card_trial)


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
    def __init__(self, engine_bin: str, config: Path, use: str):
        self.engine_bin, self.config, self.use = engine_bin, config, use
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

    def compare(self, trial: dict, shared: dict) -> dict:
        """Both arms, twice each in the order A B B A: the trial with its "runs" and what decide() says. An arm that the PC cannot run loses."""
        runs: list[list[dict]] = [[], []]
        for step, arm in enumerate((0, 1, 1, 0)):
            began = time.monotonic()
            if began - self.start + (4 - step) * self.longest > LIMIT_S:
                break
            print(f"  {trial['title']}: {trial['arms'][arm][0]} ({step + 1} of 4)", end="", flush=True)
            try:
                run = self.measure(trial["arms"][arm][1], shared)
            except bench.BenchError as e:
                if arm == 0:
                    raise
                print(": does not start", flush=True)
                return {**trial, "runs": runs, "pick": 0, "decided": True, "gain": None, "failed": str(e)}
            runs[arm].append(run)
            self.longest = max(self.longest, time.monotonic() - began)
            print(f": reading {run['read']:.2f} s, writing {run['write']:.2f} s", flush=True)
        return {**trial, "runs": runs, **decide(runs)}


def quiet(_text: str) -> None:
    pass


def decide(runs: list[list[dict]]) -> dict:
    """The arm to keep: the other one than the present only if both of its runs are shorter than both of the present one, by more than the
    runs of one arm differ and by LEAST. `gain`: the part of the time that it saves."""
    a, b = ([r["read"] + r["write"] for r in arm] for arm in runs)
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
        return f"{what}. Not measured: the time was up"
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

    def __init__(self, engine_bin: str, config: Path, wanted: str | None = None, report: dict | None = None):
        if not config.is_file():
            raise TuneError(f"there is no settings file {config}: tegel setup makes one, or name yours with --config")
        if wrong := problems(str(config), engine_bin):
            raise TuneError(f"{config.name}: " + "; ".join(e["message"] for e in wrong))
        self.engine_bin, self.config, self.doc = engine_bin, config, load_config_json(str(config))
        self.index = pick_model(self.doc, wanted)
        self.entry, self.shared = self.doc["models"][self.index], self.doc.get("engine", {})
        self.name = str(self.entry.get("alias") or Path(self.entry["model"]).name)
        if both := self.shared.keys() & {"gpu", "gpu-mode", "gpu-share", "mtp", "spec"}:
            raise TuneError(f"{config.name} sets {' and '.join(sorted(both))} for all models under \"engine\": move it to the model first")
        self.report = report or doctor_report(engine_bin)
        self.model = model_of(self.entry, config.absolute().parent)
        self.trials = [t for make in TRIALS if (t := self.trial(make))]

    def trial(self, make) -> dict | None:
        return self.model and make(self.model, self.entry, self.report, self.config.absolute().parent)

    def nothing(self) -> str:
        why = "The engine decides the rest by itself" if self.model else "Tune does not know its model family"
        if "mtp" in (self.model or {}).get("drafter", {}).get("on", {}) and "mtp" not in self.entry:
            why = "Its drafter is not on this PC: tegel setup downloads it"
        return f"{self.name}: nothing is left to tune on this PC. {why}."

    def about(self) -> str:
        """What a tune would do, for the question before it."""
        port = (self.doc.get("server") or {}).get("port", 8080)
        if "loaded" in (bench.get(f"http://127.0.0.1:{port}", "/health") or {}):
            raise TuneError(f"Tegel is running on port {port}: stop it, then start tune again")
        *first, last = ({"Cards": "one card or both", "Drafter": "the drafter on or off", "First card": "which card comes first"}[t["title"]]
                        for t in self.trials)
        what = f"{', '.join(first)} and {last}" if first else last
        used = in_use(table.usable_cards(self.report))
        return (f"Tune measures on this PC what is faster for {self.name}: {what}. It starts the model up to {4 * len(self.trials)} times and takes "
                f"about {LIMIT_S // 60} minutes at most. The cards must be free, so close games and other programs that use them"
                + (f" (in use now: {used})" if used else "") + ". Ctrl+C stops it and changes nothing.")

    def run(self, use: str) -> None:
        """Measures, writes the settings if something is faster, and the note beside them."""
        run, results = Tune(self.engine_bin, self.config, use), []
        print(flush=True)
        for make in TRIALS:
            if trial := self.trial(make):
                results.append(run.compare(trial, self.shared))
                self.entry = trial["arms"][results[-1]["pick"]][1]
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


def tune(engine_bin: str, config: Path, wanted: str | None, use: str | None) -> int:
    tuning = Tuning(engine_bin, config, wanted)
    if not tuning.trials:
        say(tuning.nothing())
        return 0
    if use is None and not sys.stdin.isatty():
        raise TuneError("say what the model is for: --for coding, chat, stories or mix")
    say("\n" + tuning.about())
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
        return tune(a.engine_bin, config, a.model, FOR.get(getattr(a, "for")))
    except (TuneError, SetupError, bench.BenchError, ValueError, OSError) as e:
        print(f"\ntegel tune: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. The settings are as they were.", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
