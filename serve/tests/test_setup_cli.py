"""`tegel setup` in the terminal, over the stand-ins of test_setup."""
import json

from serve import setup_cli
from serve.tests.test_setup import hub, pc, posix  # noqa: F401 - fixtures


@posix
def test_the_terminal_asks_and_starts(pc, tmp_path, monkeypatch, capsys):
    (tmp_path / "basalt_config.json").write_text("mine")
    answers = iter(["x", "1", "", "", "4", "16k", "16384", "", "", "", "", "", "", ""])
    started = []
    monkeypatch.setattr(setup_cli, "ask", lambda q: next(answers))
    monkeypatch.setattr(setup_cli.os, "execv", lambda path, words: started.append(words))
    setup_cli.run(pc)
    shown = capsys.readouterr().out
    assert "a whole number from 2,048" in shown and "RTX 3070, 8 GB" in shown and "A number from 1 to 1" in shown and "writes 82 tokens a second" in shown
    assert (tmp_path / "models/sub/0").exists()                             # Enter alone deletes nothing
    assert (tmp_path / "basalt_config.json").read_text() == "mine"          # nor does it replace the settings
    assert json.loads((tmp_path / "basalt_config-2.json").read_text())["models"][0]["max-context"] == 16384
    assert started and started[0][3] == str(tmp_path / "basalt_config-2.json")


def test_without_a_terminal_it_says_so(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(setup_cli.doctor, "environment_problems", list)
    assert setup_cli.main(["--engine-bin", "b"]) == 2 and "terminal" in capsys.readouterr().err
