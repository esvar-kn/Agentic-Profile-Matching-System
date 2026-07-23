"""
Smoke tests that actually drive the CLI entry point.

These exist because a full green suite once hid a completely broken application:
`import uuid` was dropped from src/cli.py while `uuid.uuid4()` was still called,
so `main()` raised NameError on its very first line. Every other test passed,
because nothing imported or ran `main()`.

The bar here is deliberately low and cheap: import the module, render every
screen, and drive the menu loop to a clean exit. That is enough to catch missing
imports, undefined names, and signature drift in the interface layer.
"""

import builtins



import src.cli as cli


def _feed(monkeypatch, answers):
    """Feeds a scripted sequence to input(), raising EOFError when exhausted."""
    supply = iter(answers)

    def fake_input(prompt=""):
        try:
            return next(supply)
        except StopIteration:
            raise EOFError
    monkeypatch.setattr(builtins, "input", fake_input)


def test_cli_module_imports_cleanly():
    """Catches missing imports and undefined module-level names."""
    assert callable(cli.main)


def test_undefined_name_checking_stays_enabled():
    """
    Guards the config that catches undefined names statically.

    Detecting them by hand here is not worth it -- ruff's F821 and pyright's
    reportUndefinedVariable already do it correctly, and both would have flagged
    the `uuid` bug before the code ever ran. What is worth pinning is that
    nobody quietly drops the F rules from the lint selection.
    """
    import tomllib

    with open("pyproject.toml", "rb") as handle:
        config = tomllib.load(handle)

    selected = config["tool"]["ruff"]["lint"]["select"]
    ignored = config["tool"]["ruff"]["lint"].get("ignore", [])
    assert "F" in selected, "ruff F rules (incl. F821 undefined-name) must stay enabled"
    assert "F821" not in ignored
    assert "F841" not in ignored, "F841 is what surfaces assigned-but-unused API responses"


def test_menu_renders_and_exits(monkeypatch, capsys):
    """Drives the loop to the exit option and asserts a clean shutdown."""
    _feed(monkeypatch, ["12"])
    cli.main()
    out = capsys.readouterr().out
    assert "Shortlist" in out
    assert "Exit CLI" in out


def test_eof_exits_gracefully(monkeypatch):
    """Piped input that runs out must not raise (test_cli.sh relies on this)."""
    _feed(monkeypatch, [])
    cli.main()


def test_keyboard_interrupt_exits_gracefully(monkeypatch):
    def interrupt(prompt=""):
        raise KeyboardInterrupt
    monkeypatch.setattr(builtins, "input", interrupt)
    cli.main()


def test_actions_requiring_a_jd_are_guarded(monkeypatch, capsys):
    """Options 2-5 must refuse politely before a JD exists, not crash."""
    _feed(monkeypatch, ["2", "3", "4", "5", "6", "12"])
    cli.main()
    out = capsys.readouterr().out
    assert "Job Description" in out
    assert "Traceback" not in out


def test_pool_directory_renders(monkeypatch, capsys):
    _feed(monkeypatch, ["8", "12"])
    cli.main()
    out = capsys.readouterr().out
    assert "CANDIDATE POOL" in out.upper()


def test_export_with_nothing_to_export(monkeypatch, capsys):
    _feed(monkeypatch, ["10", "12"])
    cli.main()
    out = capsys.readouterr().out
    assert "Traceback" not in out


def test_invalid_menu_choice_is_rejected(monkeypatch, capsys):
    _feed(monkeypatch, ["99", "abc", "", "12"])
    cli.main()
    out = capsys.readouterr().out
    assert "Invalid" in out
    assert "Traceback" not in out


def test_doctor_runs_without_live_api(monkeypatch, capsys):
    """The health check must work offline (probe_groq defaults off)."""
    result = cli.run_doctor(probe_groq=False)
    out = capsys.readouterr().out
    assert isinstance(result, bool)
    assert "PASS" in out or "FAIL" in out


def test_module_has_a_main_entrypoint():
    """`python -m src.cli` and the `shortlist` console script both target main()."""
    import inspect
    source = inspect.getsource(cli)
    assert 'if __name__ == "__main__":' in source
    assert "main()" in source.split('if __name__ == "__main__":')[-1]
