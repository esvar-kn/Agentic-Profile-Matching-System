"""Presentation helpers shared by the Markdown report builder and the CLI."""

from typing import Any, Dict, List, Optional

from rich import box
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.theme import CODE_THEME, build_console

console = build_console()


def format_score(score: Any) -> str:
    """
    Renders a match score consistently everywhere it is displayed.

    Scores are carried through the pipeline as floats, so formatting is pinned
    here to stop the report showing '85.0%' where the CLI shows '85%'.
    """
    try:
        return f"{float(score):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def format_rank_delta(delta: Optional[int]) -> str:
    """
    Renders a rank change as a plain arrow, or '-' when the candidate is new or unmoved.

    Used for the Markdown report; the CLI leaderboard applies its own colouring
    via rich markup in render_leaderboard.
    """
    if delta is None or delta == 0:
        return "-"
    if delta > 0:
        return f"▲ +{delta}"
    return f"▼ {delta}"


def score_band(score: Any) -> tuple:
    """
    Returns (style, marker) for a match score.

    The marker means the strength of a match survives without colour -- for
    colour-blind readers, NO_COLOR terminals, and piped output alike. Colour
    alone is never the only carrier of meaning here.
    """
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "muted", " "
    if value >= 75:
        return "strong", "●"
    if value >= 50:
        return "moderate", "◐"
    return "weak", "○"


def render_header(title: str, subtitle: str = ""):
    """Prints a titled panel with a soft border rather than a saturated fill."""
    body = f"[heading]{title}[/heading]"
    if subtitle:
        body += f"\n[muted]{subtitle}[/muted]"
    console.print(Panel(body, box=box.ROUNDED, border_style="brand", padding=(0, 2)))


def render_markdown(markdown_text: str):
    """
    Renders the Markdown match report as formatted terminal output.

    The report has always been Markdown, but printing it raw meant the recruiter
    read literal '|---|---|' separators and '###' hashes instead of tables and
    headings.
    """
    console.print(Markdown(markdown_text, code_theme=CODE_THEME))


# Verdict -> (style, symbol). The symbol keeps the decision legible without
# colour, matching how score bands and rank deltas already behave.
VERDICT_STYLES = {
    "Strong Hire": ("strong", "++"),
    "Hire": ("strong", "+"),
    "Borderline": ("moderate", "~"),
    "No Hire": ("weak", "-"),
}


def render_verdict(recommendation: Any) -> str:
    """Renders a hiring verdict with a colour-independent symbol."""
    if not recommendation:
        return "[muted]—[/muted]"
    style, symbol = VERDICT_STYLES.get(str(recommendation), ("muted", "?"))
    return f"[{style}]{symbol} {recommendation}[/{style}]"


def render_leaderboard(candidates: List[Dict[str, Any]]):
    """Renders the ranked shortlist as an aligned table with rank-change markers."""
    if not candidates:
        console.print("[warn]No candidates to display.[/warn]")
        return

    # SIMPLE_HEAD draws a single rule under the header instead of boxing every
    # cell, so the eye follows the data rather than the grid.
    table = Table(
        box=box.SIMPLE_HEAD,
        header_style="heading",
        border_style="rule.line",
        padding=(0, 1),
        pad_edge=False,
        expand=False,
    )
    table.add_column("#", justify="right", width=2)
    table.add_column("", width=1)  # score band marker
    table.add_column("Candidate", style="brand", no_wrap=True)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Δ", justify="left", width=5)
    table.add_column("Verdict", width=12)
    table.add_column("Top Strengths")
    table.add_column("Key Gaps", style="muted")

    for cand in candidates:
        delta = cand.get("rank_delta")
        if delta is None or delta == 0:
            change = "[muted]—[/muted]"
        elif delta > 0:
            change = f"[strong]▲ +{delta}[/strong]"
        else:
            change = f"[weak]▼ {delta}[/weak]"

        score = cand.get("overall_score", 0)
        style, marker = score_band(score)

        table.add_row(
            str(cand.get("rank", "?")),
            f"[{style}]{marker}[/{style}]",
            cand.get("name", "Unknown"),
            f"[{style}]{format_score(score)}[/{style}]",
            change,
            render_verdict(cand.get("recommendation")),
            ", ".join(cand.get("strengths", [])[:3]) or "[muted]none identified[/muted]",
            ", ".join(cand.get("gaps", [])[:2]) or "none",
        )

    console.print(table)
    console.print("[muted]● strong match  ◐ partial  ○ weak   ▲/▼ rank change   "
                  "++ strong hire  + hire  ~ borderline  - no hire[/muted]")


def render_pool_search(results: List[Dict[str, Any]], query: str):
    """Renders a direct semantic search over the resume pool."""
    if not results:
        console.print(f"[warn]No matches for {query!r}.[/warn]")
        return

    table = Table(
        title=f"Pool search: {query}", title_style="heading",
        box=box.SIMPLE_HEAD, header_style="heading",
        border_style="rule.line", padding=(0, 1), pad_edge=False,
    )
    table.add_column("#", justify="right", width=3)
    table.add_column("Candidate", style="brand", no_wrap=True)
    table.add_column("Similarity", justify="right", width=10)
    table.add_column("Matched excerpt", style="muted")

    for i, hit in enumerate(results, start=1):
        chunks = hit.get("matching_chunks") or [""]
        excerpt = " ".join(chunks[0].split())[:70]
        style, _ = score_band(hit.get("score", 0) * 100)
        table.add_row(
            str(i),
            hit["candidate_id"].replace("_resume", "").replace("_", " ").title(),
            f"[{style}]{hit.get('score', 0):.3f}[/{style}]",
            excerpt + ("..." if len(excerpt) >= 70 else ""),
        )
    console.print(table)
    console.print("[muted]Similarity is cosine on resume text — no LLM call, no API quota.[/muted]")


def render_resume(name: str, candidate_id: str, text: str, notes=None):
    """Renders a candidate's full resume, plus any recruiter notes."""
    render_header(f"{name}", candidate_id)
    if not text.strip():
        console.print("[warn]Resume text could not be extracted "
                      "(scanned PDF with no text layer?).[/warn]\n")
    else:
        console.print(Panel(text.strip(), box=box.ROUNDED, border_style="rule.line",
                            padding=(1, 2)))
    if notes:
        console.print()
        console.print("[heading]Your notes[/heading]")
        for note in notes:
            console.print(f"  [muted]{note['timestamp'][:16]}[/muted]  {note['text']}")
    console.print()


def render_requirements(must_have: List[str], nice_to_have: List[str]):
    """Renders the extracted criteria as a two-column table."""
    table = Table(
        box=box.SIMPLE_HEAD,
        header_style="heading",
        border_style="rule.line",
        padding=(0, 1),
        pad_edge=False,
    )
    table.add_column("Must-Have", style="strong")
    table.add_column("Nice-to-Have", style="brand")

    for i in range(max(len(must_have), len(nice_to_have), 1)):
        table.add_row(
            must_have[i] if i < len(must_have) else "",
            nice_to_have[i] if i < len(nice_to_have) else "",
        )
    console.print(table)
