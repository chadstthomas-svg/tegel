"""Set Tegel up by questions: check this PC, choose a model, download and convert it, choose the settings, start the server.

    tegel setup [--models-dir DIR] [--config FILE] [--web]

An answer in [brackets] is what Enter alone gives. Ctrl+C stops at any time; an unfinished download goes on the next time."""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from serve import ROOT, doctor


def say(text: str = "", indent: int = 0) -> None:
    width = min(shutil.get_terminal_size().columns, 110) - 1
    pad = " " * indent
    print("\n".join(textwrap.fill(line, width, initial_indent=pad, subsequent_indent=pad, break_long_words=False, break_on_hyphens=False)
                    for line in text.split("\n")), flush=True)


def ask(question: str) -> str:
    print(f"{question} ", end="", flush=True)
    answer = sys.stdin.readline()
    if not answer:                          # the terminal is gone: nobody answers any more
        raise KeyboardInterrupt
    return answer.strip()


def yes(question: str, default: bool) -> bool:
    while True:
        answer = ask(f"{question} [{'Y/n' if default else 'y/N'}]").lower()
        if answer in ("", "y", "yes", "n", "no"):
            return default if not answer else answer[0] == "y"


def number(question: str, count: int, default: int = 0) -> int:
    while True:
        answer = ask(f"{question} [{default + 1}]") or str(default + 1)
        if answer.isdecimal() and 1 <= int(answer) <= count:
            return int(answer) - 1
        say(f"A number from 1 to {count}, please.")


def progress_text(p: dict) -> str:
    return f"{p['text']}{': ' if p['total'] else ', '}{p['numbers']}"


def follow(setup) -> dict:
    """Shows the running step until it has ended; what there is to show then."""
    live, said, shown = sys.stdout.isatty(), 0.0, ""
    while not setup.wait(0.2):
        p = setup.view().get("progress")
        if p is None:
            continue
        if p["text"] != shown:                      # a new step gets a line of its own
            if live and shown:
                print()
            shown, said = p["text"], 0.0
        if live:
            print("\r\x1b[K" + progress_text(p)[:shutil.get_terminal_size().columns - 1], end="", flush=True)
        elif time.monotonic() - said >= 10:
            said = time.monotonic()
            print(progress_text(p), flush=True)
    if live and shown:
        print("\r\x1b[K" + shown + ": done" if setup.view()["error"] is None else "")
    return setup.view()


def show_pc(view: dict) -> None:
    for line in view["pc"]["lines"] + [f"Note: {note}" for note in view["notes"]]:
        say(line, 2)


def choose_model(view: dict) -> dict | None:
    """The chosen size of a model; None: it comes from a link."""
    can = [m for m in view["models"] if m["size"]]
    say(f"\n{view['heading']}\n")
    for i, m in enumerate(can, 1):
        say(f"{i}. {m['name']}", 2)
        for line in m["lines"]:
            say(line, 5)
    say(f"{len(can) + 1}. {view['link']['title']}", 2)
    if cannot := [m for m in view["models"] if not m["size"]]:
        say("\nNot on this PC:")
        for m in cannot:
            say(f"{m['name']}: {'; '.join(m['why'])}", 2)
        say("For another disk: tegel setup --models-dir DIR", 2)
    for left in view["leftovers"]:
        say(f"\nNote: {left}")
    print()
    found = next((i for i, m in enumerate(can) if m["id"] == view["found"]), 0)
    chosen = number("Number", len(can) + 1, found)
    return choose_size(can[chosen]) if chosen < len(can) else None


def choose_size(m: dict) -> dict:
    sizes = [s for s in m["sizes"] if s["fit"] != "no"]
    say(f"\n{m['name']}, {m['page']}\n{m['licence_text']}\n")
    for i, s in enumerate(sizes, 1):
        say(f"{i}. {s['quant']}  ({s['size']})", 2)
        for line in s["lines"]:
            say(line, 5)
    for s in m["sizes"]:
        if s["fit"] == "no":
            say(f"Not on this PC: {s['quant']}, {'; '.join(s['why'])}", 2)
    print()
    return sizes[number("Size", len(sizes), next(i for i, s in enumerate(sizes) if s["id"] == m["size"]))]


def get_model(setup, view: dict) -> dict:
    """From the choice to a pack that is ready."""
    from serve.setup import SetupError
    while view["state"] == "choose":
        m = choose_model(view)
        try:
            if m is None:
                say(f"\n{view['link']['text']}.")
                if not (link := ask("Link:")):
                    continue
                setup.look(link)
            else:
                if not m["installed"]:
                    say(f"\n{m['download_text']}")
                    if not yes("Start?", True):
                        continue
                setup.begin(m["id"])
        except SetupError as e:
            say(str(e))
            view = setup.view()
            continue
        view = follow(setup)
        while view["state"] == "failed":
            say(f"\n{view['heading']}: {view['error']}")
            if yes("Try again?", view["step"] != "inspect"):
                try:
                    setup.retry()
                    view = follow(setup)
                except SetupError as e:
                    view = {**view, "error": str(e)}
            else:
                setup.back()
                view = setup.view()
    return view


def offer_delete(setup, view: dict) -> None:
    if not view["can_delete"]:
        return
    say(f"\n{view['delete_text']}\n")
    for file in view["can_delete"]:
        say(file, 2)
    if yes("Delete them?", False):
        say(f"Deleted, {words.gb(setup.delete_sources())}.")


def own_values(setup, preset: dict) -> dict:
    from serve.setup import SetupError
    changes = {}
    for field in preset["details"]:
        kinds = f" ({' or '.join(field['choices'])})" if "choices" in field else ""
        while answer := ask(f"  {field['label']}{kinds} [{field['value']}]"):
            value = int(answer) if "choices" not in field and answer.isdecimal() else answer
            try:
                setup.changed(preset["id"], {field["key"]: value})
            except SetupError as e:
                say(f"{e}", 2)
                continue
            changes[field["key"]] = value
            break
    return changes


def choose_settings(setup, view: dict) -> None:
    from serve.setup import ConfigExists, SetupError
    presets = view["presets"]
    say(f"\n{view['heading']}\n")
    for i, p in enumerate(presets, 1):
        say(f"{i}. {p['title']}", 2)
        if p["text"]:
            say(p["text"], 5)
    print()
    preset = presets[number("Number", len(presets))]
    changes = own_values(setup, preset) if "details" in preset else {}
    existing = None
    while True:
        try:
            setup.save(preset["id"], changes, existing)
            return
        except ConfigExists as e:
            say(f"\n{e}")
            for i, answer in enumerate(("beside", "replace"), 1):
                say(f"{i}. {view['config_exists'][answer]}", 2)
            existing = ("beside", "replace")[number("Number", 2)]
        except SetupError as e:
            say(f"\n{e}")
            if "details" not in preset:
                raise SystemExit(1) from None
            changes = own_values(setup, preset)


def run(setup) -> int:
    say("Tegel setup\n")
    setup.check()
    view = follow(setup)
    if view["state"] == "failed":
        say(f"\n{view['heading']}:\n{view['error']}")
        return 1
    show_pc(view)
    view = get_model(setup, view)
    offer_delete(setup, view)
    choose_settings(setup, view)
    view, command = setup.view(), [*setup.launch_command(), "--open"]
    say(f"\n{view['later']['text']}\n")
    print(f"  {view['later']['command']}\n", flush=True)
    if not yes("Start it now?", True):
        return 0
    say(f"When the model is loaded, the page opens: {view['url']}. Ctrl+C here ends Tegel.\n")
    if os.name == "nt":                     # no exec there: this process waits for the server
        return subprocess.call(command)
    os.execv(command[0], command)


def main(argv: list[str]) -> int:
    if problems := doctor.environment_problems():       # before anything is imported that needs the packages
        print("tegel setup: error: " + "\n".join(problems), file=sys.stderr)
        return 1
    from serve import flag_table
    from serve.config import parser_arguments
    ap = argparse.ArgumentParser(prog="tegel setup", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for key, entry in flag_table.load()["setup"].items():
        ap.add_argument(f"--{key}", **parser_arguments(key, entry))
    a = ap.parse_args(argv)
    if not a.web and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("tegel setup: error: it asks questions: start it in a terminal, or with --web in the browser", file=sys.stderr)
        return 2
    from serve.setup import Setup
    here = Path(a.started_in)
    setup = Setup(a.engine_bin, here / a.models_dir if a.models_dir else ROOT / "models",
                  here / a.config if a.config else ROOT / "basalt_config.json")

    def ended(_signum, _frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), ended)
    try:
        if a.web:
            import webbrowser
            from serve import setup_page
            return setup_page.run(setup, webbrowser.open)
        return run(setup)
    except KeyboardInterrupt:
        running = setup.state == "running"
        setup.close()
        print("\nStopped." + ("" if running else " What was downloaded stays: start tegel setup again to go on."), flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
