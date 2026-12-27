"""Set Tegel up by questions: check this PC, choose a model, download and convert it, choose the settings, start the server.

    tegel setup [--models-dir DIR] [--config FILE]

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

GB = 1e9


def gb(n: float) -> str:
    return f"{n / 1e6:.0f} MB" if n < GB else f"{n / GB:.1f} GB" if n < 10 * GB else f"{n / GB:.0f} GB"


def duration(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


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


def number(question: str, count: int) -> int:
    while True:
        answer = ask(f"{question} [1]") or "1"
        if answer.isdecimal() and 1 <= int(answer) <= count:
            return int(answer) - 1
        say(f"A number from 1 to {count}, please.")


def progress_text(p: dict) -> str:
    if not p["total"]:
        return f"{p['text']}, {duration(p['elapsed_s'])}"
    out = f"{p['text']}: {gb(p['done'])} of {gb(p['total'])}, {100 * p['done'] // p['total']} %"
    if p["rate"]:
        out += f", {p['rate'] / 1e6:.0f} MB/s"
    return out + (f", {duration(p['left_s'])} left" if p["left_s"] else "")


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
    pc = view["pc"]
    for c in pc["cards"]:
        size = f", {round(c['vram_mib'] / 1024)} GB" if c["vram_mib"] else ""
        say(f"{c['name']}{size}{'' if c['usable'] else ' (this Tegel cannot use it)'}", 2)
    say(f"{pc['ram_mib'] / 1024:.0f} GB of RAM, {pc['ram_free_mib'] / 1024:.0f} GB free", 2)
    say(f"{gb(pc['disk_free_bytes'])} free for {view['models_dir']}", 2)
    for note in view["notes"]:
        say(f"Note: {note}", 2)


def show_model(i: int, m: dict) -> None:
    say(f"{i}. {m['name']} {m['quant']}" + ("  (installed)" if m["installed"] else f"  ({gb(m['download_bytes'])} to download)"), 2)
    say(m["about"], 5)
    if s := m["speed"]:
        say(f"Measured with {' and '.join(m['cards'])}: writes {s['write']:.0f} tokens a second, reads {s['read']:,} "
            f"(prompt of {s['prompt']:,} tokens)", 5)
    for reason in m["why"]:
        say(f"But {reason}", 5)


def choose_model(view: dict) -> dict:
    can = [m for m in view["models"] if m["fit"] != "no"]
    if can:
        say("\nWhich model?\n")
        for i, m in enumerate(can, 1):
            show_model(i, m)
    if cannot := [m for m in view["models"] if m["fit"] == "no"]:
        say("\nNot on this PC:")
        for m in cannot:
            say(f"{m['name']} {m['quant']}: {'; '.join(m['why'])}", 2)
        say("For another disk: tegel setup --models-dir DIR", 2)
    for left in view["leftovers"]:
        say(f"\nNote: an earlier conversion left an unfinished file of {gb(left['bytes'])}: {left['path']}. If no conversion is running, "
            "you can delete it.")
    print()
    if not can:
        raise SystemExit("No model can be set up on this PC as it is.")
    return can[number("Number", len(can))]


def get_model(setup, view: dict) -> dict:
    """From the choice to a pack that is ready."""
    from serve.setup import SetupError
    while view["state"] == "choose":
        m = choose_model(view)
        if not m["installed"]:
            say(f"\nTegel downloads {gb(m['download_bytes'])} from {m['page']} to {view['models_dir']} and makes its own file of "
                f"{gb(m['pack_bytes'])} from it.")
            if not yes("Start?", True):
                continue
        try:
            setup.begin(m["id"])
        except SetupError as e:
            say(str(e))
            view = setup.view()
            continue
        view = follow(setup)
        while view["state"] == "failed":
            say(f"\nThat did not work: {view['error']}")
            if yes("Try again?", True):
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
    files = view["can_delete"]
    if not files:
        return
    say(f"\n{view['model']['pack']} is ready, and it holds what the downloaded files hold. Tegel does not need them any more:")
    for f in files:
        say(f"{f['path']} ({gb(f['bytes'])})", 2)
    if yes("Delete them?", False):
        say(f"Deleted, {gb(setup.delete_sources())}.")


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
    say("\nHow should it run?\n")
    for i, p in enumerate(presets, 1):
        say(f"{i}. {p['title']}", 2)
        say(p["text"], 5)
    say(f"{len(presets) + 1}. Set the values yourself\n", 2)
    n = number("Number", len(presets) + 1)
    own = n == len(presets)
    preset = presets[0 if own else n]
    changes = own_values(setup, preset) if own else {}
    replace = False
    while True:
        try:
            setup.save(preset["id"], changes, replace)
            return
        except ConfigExists as e:
            say(f"\n{e}.")
            replace = yes("Replace it? The old one stays beside it under another name.", False)
            if not replace:
                setup.config = setup.another_config()
        except SetupError as e:
            say(f"\n{e}")
            if not own:
                raise SystemExit(1) from None
            changes = own_values(setup, preset)


def run(setup) -> int:
    say("Tegel setup\n")
    setup.check()
    view = follow(setup)
    if view["state"] == "failed":
        say(f"\nTegel cannot run on this PC yet:\n{view['error']}")
        return 1
    show_pc(view)
    view = get_model(setup, view)
    offer_delete(setup, view)
    choose_settings(setup, view)
    command = setup.launch_command()
    say(f"\nThe settings are in {setup.config}. To start Tegel later:\n")
    print(f"  {subprocess.list2cmdline(command[:4])}\n", flush=True)
    if not yes("Start it now?", True):
        return 0
    say(f"When the model is loaded, the page opens: {setup.view()['url']}. Ctrl+C here ends Tegel.\n")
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
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("tegel setup: error: it asks questions: start it in a terminal", file=sys.stderr)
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
        return run(setup)
    except KeyboardInterrupt:
        setup.cancel()
        print("\nStopped. What was downloaded stays: start tegel setup again to go on.", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
