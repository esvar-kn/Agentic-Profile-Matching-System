"""
Tests for terminal theme resolution and colour-independent encoding.

The palette is deliberately desaturated for long reading sessions. The risk it
carries is degradation: on an 8/16-colour terminal rich approximates each hex
with the nearest basic ANSI code, and the nearest match for a muted rose is
bright red -- the harshest colour available. These tests pin the guard against
that, and pin the rule that colour is never the sole carrier of meaning.
"""

import importlib

import pytest

import src.theme


def reload_theme(monkeypatch, env, color_system="truecolor"):
    """Reimports src.theme under a given environment and terminal capability."""
    for key in ("NO_COLOR", "SHORTLIST_THEME", "COLORFGBG"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setattr(
        "rich.console.Console.color_system",
        property(lambda self: color_system),
        raising=False,
    )
    return importlib.reload(src.theme)


@pytest.fixture(autouse=True)
def _restore_theme():
    """Leaves the module as the rest of the suite found it."""
    yield
    importlib.reload(src.theme)


def test_defaults_to_dark_on_capable_terminal(monkeypatch):
    assert reload_theme(monkeypatch, {}).MODE == "dark"


def test_explicit_light_is_honoured(monkeypatch):
    assert reload_theme(monkeypatch, {"SHORTLIST_THEME": "light"}).MODE == "light"


def test_no_color_forces_mono(monkeypatch):
    theme = reload_theme(monkeypatch, {"NO_COLOR": "1", "SHORTLIST_THEME": "dark"})
    assert theme.MODE == "mono"


@pytest.mark.parametrize("fgbg,expected", [
    ("0;15", "light"),   # dark text on a light background
    ("15;0", "dark"),    # light text on a dark background
    ("garbage", "dark"),
])
def test_colorfgbg_detection(monkeypatch, fgbg, expected):
    assert reload_theme(monkeypatch, {"COLORFGBG": fgbg}).MODE == expected


@pytest.mark.parametrize("color_system", ["standard", None])
def test_low_colour_terminals_fall_back_to_mono(monkeypatch, color_system):
    """A terminal that cannot render the palette must not get a mangled one."""
    theme = reload_theme(monkeypatch, {}, color_system=color_system)
    assert theme.MODE == "mono"


@pytest.mark.parametrize("color_system", ["standard", None])
def test_explicit_theme_yields_to_incapable_terminal(monkeypatch, color_system):
    """Asking for dark on an 8-colour terminal must not produce bright ANSI."""
    theme = reload_theme(monkeypatch, {"SHORTLIST_THEME": "dark"}, color_system=color_system)
    assert theme.MODE == "mono"


@pytest.mark.parametrize("color_system", ["256", "truecolor"])
def test_capable_terminals_keep_colour(monkeypatch, color_system):
    theme = reload_theme(monkeypatch, {}, color_system=color_system)
    assert theme.MODE == "dark"


def test_light_palette_is_darker_than_dark_palette():
    """Light-background values must be dark enough to read on white."""
    def luminance(hex_colour):
        h = hex_colour.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    for key in ("brand", "strong", "moderate", "weak", "muted"):
        assert luminance(src.theme.LIGHT[key]) < luminance(src.theme.DARK[key]), key


def test_width_is_capped_for_readability():
    """Unbounded lines on a wide monitor are the main source of eye travel."""
    assert 80 <= src.theme.MAX_CONTENT_WIDTH <= 120


# --- colour-independent encoding ------------------------------------------

def test_score_bands_have_distinct_markers():
    """Match strength must survive with no colour at all."""
    from src.display import score_band

    strong = score_band(92.0)
    partial = score_band(60.0)
    weak = score_band(20.0)

    markers = {strong[1], partial[1], weak[1]}
    assert len(markers) == 3, "score bands are distinguishable only by colour"
    assert score_band("n/a")[1] == " "


def test_rank_delta_uses_arrows_not_colour():
    from src.display import format_rank_delta

    assert format_rank_delta(3) == "▲ +3"
    assert format_rank_delta(-2) == "▼ -2"
    assert format_rank_delta(0) == "-"
    assert format_rank_delta(None) == "-"
