"""
Terminal theme and console construction.

Tuned for long review sessions rather than maximum contrast. Three things drive
eye strain in a terminal UI, and each is addressed here:

* **Saturation.** Pure ANSI red/green/magenta are the brightest colours a
  terminal can emit. Sustained reading against them is fatiguing, so every
  colour below is desaturated.
* **Line length.** Unbounded output on a wide monitor produces 200-column lines,
  forcing long horizontal eye travel and making it easy to lose your row. Output
  is capped at a comfortable measure.
* **Visual noise.** Heavy box-drawing (┏━━━┓) competes with the content it
  frames. Tables use light rules instead.

Set `SHORTLIST_THEME=light|dark|mono` to override detection. `NO_COLOR` (any
value) forces mono, per the no-color.org convention.
"""

import os

from rich.console import Console
from rich.theme import Theme

# Beyond roughly this width, prose becomes hard to track across lines. Tables
# still expand to the terminal when they genuinely need the room.
MAX_CONTENT_WIDTH = 100

# Desaturated palette for dark backgrounds.
DARK = {
    "brand": "#7aa2f7",
    "heading": "bold #7aa2f7",
    "accent": "#bb9af7",
    "strong": "#9ece6a",
    "moderate": "#e0af68",
    "weak": "#f7768e",
    "muted": "#9aa5ce",
    "rule": "#3b4261",
}

# Darker values for light backgrounds, where the palette above would wash out.
LIGHT = {
    "brand": "#2e5fa3",
    "heading": "bold #2e5fa3",
    "accent": "#6b4fa3",
    "strong": "#41682a",
    "moderate": "#8a6116",
    "weak": "#a3293f",
    "muted": "#585d70",
    "rule": "#c3c7d1",
}

# No colour at all: rely on weight and symbols.
MONO = {
    "brand": "bold",
    "heading": "bold",
    "accent": "bold",
    "strong": "bold",
    "moderate": "",
    "weak": "",
    "muted": "",
    "rule": "",
}


def _supports_rich_colour() -> bool:
    """
    True when the terminal can render the palette as specified.

    On an 8/16-colour terminal (color_system 'standard'), rich has to approximate
    every hex value with the nearest basic ANSI code -- and the nearest match for
    a muted rose is bright red, the single harshest colour a terminal emits. That
    is the opposite of the intent here, so such terminals get mono instead, where
    the ●/◐/○ and ▲/▼ markers still carry every distinction.
    """
    system = Console().color_system
    return system in ("256", "truecolor", "windows")


def _resolve_mode() -> str:
    """Chooses a palette from the environment."""
    if os.getenv("NO_COLOR") is not None:
        return "mono"
    requested = os.getenv("SHORTLIST_THEME", "").strip().lower()
    if requested == "mono":
        return "mono"
    if requested in ("light", "dark"):
        # An explicit request still yields to a terminal that cannot honour it.
        return requested if _supports_rich_colour() else "mono"
    if not _supports_rich_colour():
        return "mono"
    # COLORFGBG is set by several terminals as "foreground;background"; a low
    # background number means a dark background.
    fgbg = os.getenv("COLORFGBG", "")
    if ";" in fgbg:
        background = fgbg.rsplit(";", 1)[-1].strip()
        if background.isdigit() and int(background) >= 7:
            return "light"
    return "dark"


MODE = _resolve_mode()
PALETTE = {"dark": DARK, "light": LIGHT, "mono": MONO}[MODE]

# Code blocks inside rendered Markdown need a matching syntax theme; the rich
# default ("monokai") is high-saturation and clashes with everything above.
CODE_THEME = {"dark": "nord-darker", "light": "friendly", "mono": "bw"}[MODE]

THEME = Theme({
    "brand": PALETTE["brand"],
    "heading": PALETTE["heading"],
    "accent": PALETTE["accent"],
    "strong": PALETTE["strong"],
    "moderate": PALETTE["moderate"],
    "weak": PALETTE["weak"],
    "muted": PALETTE["muted"],
    "rule.line": PALETTE["rule"],
    # Semantic aliases used throughout the CLI.
    "ok": PALETTE["strong"],
    "warn": PALETTE["moderate"],
    "err": PALETTE["weak"],
    "hint": PALETTE["muted"],
    # Tone down rich's built-in Markdown styling, which defaults to bright
    # cyan/magenta headings and a reverse-video code style.
    "markdown.h1": PALETTE["heading"],
    "markdown.h2": PALETTE["heading"],
    "markdown.h3": PALETTE["brand"],
    "markdown.h4": PALETTE["brand"],
    "markdown.code": PALETTE["accent"],
    "markdown.block_quote": PALETTE["muted"],
    "markdown.link": PALETTE["brand"],
})


def build_console() -> Console:
    """Creates the shared console with the resolved theme and a capped width."""
    probe = Console()
    width = min(probe.size.width, MAX_CONTENT_WIDTH) if probe.size.width else MAX_CONTENT_WIDTH
    return Console(theme=THEME, width=width, no_color=(MODE == "mono"))
