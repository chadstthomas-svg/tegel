"""`tegel tune`: what it tries on which PC, when it changes a setting, and that the settings file is safe. No model is loaded."""
import json
import sys
from pathlib import Path

import pytest

from serve import bench, setup_models as table, tune
from serve.tests.test_setup import ENGINE, G1080, R2070, R3070, posix, report

QWEN, NEMO, MUSE = (next(m for m in table.load() if m["id"].startswith(name)) for name in ("qwen4/UD-IQ4_XS", "nemochonk", "muse"))
CORES = {"cores": 6, "performance_cores": 6, "l3_cores": [3, 3], "expert_threads": 6}


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A settings file with Qwen4 and its drafter on two cards; `times` maps what is measured to seconds of a turn."""
    from serve.config import ENGINE_FLAGS
    (tmp_path / "report").write_text(json.dumps(report(R3070, R2070, free=20) | {"cpu": CORES}))       # no room for the table in RAM
    engine = tmp_path / "tegel"
    engine.write_text(ENGINE.format(python=sys.executable, report=str(tmp_path / "report"), flags="\n".join("--" + k for k in ENGINE_FLAGS)))
    engine.chmod(0o755)
    (tmp_path / "models").mkdir()
    for name in (QWEN["pack"], QWEN["drafter"]["pack"]):
        (tmp_path / "models" / name).write_bytes(b"")
    config = tmp_path / "basalt_config.json"
    config.write_text(json.dumps({"version": 2, "server": {"port": 9}, "models": [
        {"model": f"models/{QWEN['pack']}", "alias": "qwen", "gpu": "0,1", "gpu-mode": "split", "mtp": f"models/{QWEN['drafter']['pack']}"}]}))

    class Pc:
        path, engine_bin, tried = config, str(engine), []

        @staticmethod
        def times(seconds):
            def measure(_self, entry, _shared):
                Pc.tried.append((entry["gpu"], "mtp" in entry))
                value = seconds(entry["gpu"], "mtp" in entry, len(Pc.tried))
                return {"read": 1.0, "write": value, "turns": [{}]}
            monkeypatch.setattr(tune.Tune, "measure", measure)

        @staticmethod
        def tune(*words):
            return tune.main(["--engine-bin", str(engine), "--config", str(config), *words])
    return Pc


def runs(*seconds):
    return [{"read": 0.0, "write": s} for s in seconds]


def test_a_setting_changes_only_when_both_runs_are_clearly_better():
    def pick(a, b):
        found = tune.decide([runs(*a), runs(*b)])
        return found["pick"], found["decided"]
    assert pick((10, 10.1), (9, 9.1)) == (1, True)
    assert pick((9, 9.1), (10, 10.1)) == (0, True)              # the present one is better
    assert pick((10, 10.1), (9.8, 9.8)) == (0, False)           # by 2.5 %
    assert pick((10, 12), (9, 9.5)) == (0, False)               # by less than the runs differ
    assert pick((10, 11), (9, 10.5)) == (0, False)              # one run is not better
    assert pick((10,), (5,)) == (0, False)                      # the time was up
    assert pick((10,), (10.1,)) == (0, False) and pick((10,), (11,)) == (0, True)       # it cannot win any more


def tried(model, entry, tmp_path, *cards, cpu=CORES, **ram):
    """What there is to try for each setting: the choices beside the present one, or why there is none."""
    made = {title: make(model, entry, report(*cards, **ram) | {"cpu": cpu}, tmp_path) for title, make in tune.SETTINGS.items()}
    return {title: c if isinstance(c, str) else [label for label, _ in c[1:]] for title, c in made.items()}


def test_the_cards_and_the_drafter_are_tried_where_there_is_a_choice(tmp_path):
    entry = {"model": MUSE["pack"], "gpu": "0,1", "gpu-mode": "split"}
    one = tried(NEMO, {"model": NEMO["pack"]}, tmp_path, G1080)
    assert (one["Cards"], one["Drafter"], one["First card"]) == ("there is one card", "the model has none", "one card is used")
    assert tried(NEMO, {"model": NEMO["pack"], "gpu": 0}, tmp_path, R3070, R2070)["Cards"] == ["RTX 3070 and RTX 2070 SUPER"]
    assert "tegel setup" in tried(QWEN, {"model": QWEN["pack"]}, tmp_path, G1080)["Drafter"]
    two = tried(MUSE, entry, tmp_path, R3070, R2070)
    assert (two["Drafter"], two["First card"]) == (["off"], ["RTX 2070 SUPER"]) and "less of the model" in two["Cards"]
    assert tried(MUSE, {**entry, "spec": 0}, tmp_path, R3070, R2070)["Drafter"] == ["on"]
    assert "one kind" in tried(MUSE, entry, tmp_path, R3070, {**R3070, "index": 1})["First card"]


def test_the_threads_are_tried_on_a_cpu_with_unlike_cores(tmp_path):
    def of(cpu, **more):
        return tried(QWEN, {"model": QWEN["pack"], **more}, tmp_path, R3070, cpu=cpu)["CPU threads"]
    assert of(CORES) == "its 6 cores are alike" and "not known" in of(None)
    assert of({**CORES, "cores": 14, "performance_cores": 6, "l3_cores": [14], "expert_threads": 14}) == ["6"]
    assert of({**CORES, "cores": 16, "performance_cores": 16, "l3_cores": [8, 8], "expert_threads": 16}) == ["8"]
    assert "quota" in of({**CORES, "cores": 16, "performance_cores": 16, "l3_cores": [16], "expert_threads": 5})
    assert of(CORES, **{"pool-workers": 4}) == ["6"]                                            # the engine's own number
    small = {**QWEN, "memory": {**QWEN["memory"], "experts": 10 << 20}}
    assert "whole model" in tried(small, {"model": "x", "max-context": 8192}, tmp_path, R3070, cpu={**CORES, "performance_cores": 4})["CPU threads"]


def test_the_table_is_tried_in_ram_where_it_has_room(tmp_path, monkeypatch):
    entry = {"model": QWEN["pack"]}
    assert tried(NEMO, entry, tmp_path, R3070)["N-gram table"] == "the model has none"
    assert "RAM lacks" in tried(QWEN, entry, tmp_path, R3070, free=25)["N-gram table"]
    if hasattr(tune.os, "posix_fadvise"):
        assert tried(QWEN, entry, tmp_path, R3070, free=40)["N-gram table"] == ["in RAM"]
        assert tried(QWEN, {**entry, "ple-io": "ram"}, tmp_path, R3070, free=5)["N-gram table"] == ["on the drive"]
    monkeypatch.delattr(tune.os, "posix_fadvise", raising=False)
    assert "Linux" in tried(QWEN, entry, tmp_path, R3070, free=40)["N-gram table"]


@posix
def test_the_faster_settings_are_written_and_can_be_undone(pc, capsys):
    before = pc.path.read_text()
    pc.times(lambda gpu, drafter, n: 5 + drafter + (gpu != "0,1") * 2)
    assert pc.tune("--for", "stories") == 0
    assert pc.tried == [("0,1", True), ("0", True), ("0,1", True), ("0,1", False), ("0,1", False), ("0,1", True), ("0,1", False), ("1,0", False)]
    shown = " ".join(capsys.readouterr().out.split())
    assert "Measured on this PC" in shown and "Drafter: now off. A turn took 6.0 s, and 7.0 s with on. Reading 1.00 against 1.00 s" in shown
    entry = json.loads(pc.path.read_text())["models"][0]
    assert "mtp" not in entry and entry["gpu-mode"] == "split" and "measured" not in pc.path.read_text()
    note = json.loads(tune.note_path(pc.path).read_text())
    assert note["what"].startswith("measured on this PC") and note["model"] == "qwen" and note["date"] and note["for"] == "stories"
    assert (pc.path.parent / note["before"]).read_text() == before
    assert pc.tune("--undo") == 0 and pc.path.read_text() == before
    assert pc.tune("--undo") == 1 and "nothing to undo" in capsys.readouterr().err


@posix
def test_without_a_clear_winner_nothing_changes(pc, capsys):
    before = pc.path.read_text()
    pc.times(lambda _gpu, _drafter, n: 5 - (n in (2, 5)) + (n in (3, 6)))
    assert pc.tune("--for", "mix") == 0
    assert pc.path.read_text() == before and "too close to decide" in " ".join(capsys.readouterr().out.split())
    assert not list(pc.path.parent.glob("basalt_config-*.json"))


@posix
def test_a_stop_changes_nothing(pc, capsys):
    before = pc.path.read_text()

    def stop(_gpu, _drafter, n):
        if n == 6:
            raise KeyboardInterrupt
        return 5 + (_gpu == "0,1")                              # one card has won by then
    pc.times(stop)
    assert pc.tune("--for", "mix") == 130
    assert pc.path.read_text() == before and not tune.note_path(pc.path).exists() and "as they were" in capsys.readouterr().out


@posix
def test_a_choice_the_pc_cannot_run_loses(pc, capsys):
    def measure(_self, entry, _shared):
        if entry["gpu"] != "0,1":
            raise bench.BenchError("no room")
        return {"read": 1.0, "write": 1.0, "turns": [{}]}
    pc.times(lambda *_: 1)
    tune.Tune.measure = measure                                 # the fixture's monkeypatch puts the real one back
    assert pc.tune("--for", "mix") == 0
    assert "The model does not start with RTX 3070 alone" in " ".join(capsys.readouterr().out.split())


@posix
def test_no_start_begins_that_ends_after_the_time(pc, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(tune.time, "monotonic", lambda: clock[0])

    def slow(*_):
        clock[0] += 40
        return 5
    pc.times(slow)
    assert pc.tune("--for", "mix") == 0
    assert len(pc.tried) == 4                                   # 2 for each choice that does not win; the last would take until 320 s
    note = json.loads(tune.note_path(pc.path).read_text())
    assert "Not measured: the time was up" in note["results"][-1]["text"]


@posix
def test_it_refuses_beside_a_running_server_and_without_an_answer(pc, monkeypatch, capsys):
    pc.times(lambda *_: 1)
    assert pc.tune() == 1 and "--for" in capsys.readouterr().err
    monkeypatch.setattr(bench, "get", lambda *_: {"loaded": False})
    assert pc.tune("--for", "mix") == 1 and "stop it" in capsys.readouterr().err
    assert pc.tried == []


@posix
def test_nothing_left_is_one_line(pc, capsys):
    (pc.path.parent / "report").write_text(json.dumps(report(R3070, free=20)))
    doc = json.loads(pc.path.read_text())
    doc["models"][0] = {"model": doc["models"][0]["model"]}
    pc.path.write_text(json.dumps(doc))
    (pc.path.parent / "models" / QWEN["drafter"]["pack"]).unlink()
    assert pc.tune() == 0
    out = capsys.readouterr().out
    assert "nothing is left to tune" in out and "tegel setup downloads it" in " ".join(out.split())


def test_a_model_is_named_by_its_alias_or_file():
    doc = {"models": [{"model": "models/a.basalt", "alias": "one"}, {"model": "b.basalt"}]}
    assert [tune.pick_model(doc, w) for w in ("one", "/some/where/b", "b.basalt")] == [0, 1, 1]
    for wanted in (None, "c"):
        with pytest.raises(tune.TuneError, match="one, b.basalt"):
            tune.pick_model(doc, wanted)


def test_a_start_is_timed_with_the_text_of_the_use(tmp_path, monkeypatch):
    asked, given = [], {}

    class Server(bench.OwnServer):
        def __init__(self, engine, words, log, tell):
            super().__init__(engine, words, log, tell)
            given.update(json.loads(Path(words[1]).read_text()), words=words)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

    def request(_base, chat, count):
        asked.append((chat, count))
        return {"read": 1.0, "write": 1.0, "prompt": 9, "kept": 0, "written": min(count, 16)}
    monkeypatch.setattr(bench, "OwnServer", Server)
    monkeypatch.setattr(tune, "request", request)
    entry = {"model": "m.basalt", "conversation-cache-disk-mib": 100, "mtp": "d.basalt"}
    found = tune.Tune("tegel", tmp_path / "c.json", "mix", 300).measure(entry, {})
    assert (found["read"], found["write"]) == (3.0, 3.0) and list(tmp_path.iterdir()) == []
    assert given["models"] == [{"model": "m.basalt", "mtp": "d.basalt"}] and given["words"][2:] == ["--totals-file", "none"]
    kept = asked[0][0]
    assert all(chat[:1] == kept and len(chat) == 3 for chat, _ in asked[1:]) and [n for _, n in asked] == [16, 106, 106, 106]
    asked.clear()
    tune.Tune("tegel", tmp_path / "c.json", "stories", 300).measure(entry, {})
    assert "lighthouse" in asked[1][0][0]["content"] and len(asked) == 2 and asked[1][1] == 256
