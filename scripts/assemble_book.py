"""Build a continuous Markdown edition from the same sources as the web book."""

import re
from collections import Counter
from pathlib import Path

from activation_atlas import markdown_matrix, markdown_readings
from activation_reference import markdown_reference
from interactive_figures import FIGURES as INTERACTIVE
from reading_nav import heading_id
from river_table import markdown_river
from loop_figures import signed_markdown, chord_markdown, mass_markdown
from svg_figures import FIGURES

BOOK = Path(__file__).resolve().parents[1] / "book"
BASE = "https://localsymmetry.github.io/hidden-information-book/"


def figure(match: re.Match) -> str:
    kind, key = match.groups()
    fig = FIGURES[key] if kind == "FIG" else INTERACTIVE[key]
    chapter = int(fig.number.split(".")[0])
    url = f"{BASE}ch{chapter:02d}.html#fig-{key}"
    if kind == "FIG":
        description = fig.setup or fig.question
        caption = fig.takeaway
    else:
        description = fig.question
        caption = fig.example
    label = f'<a id="figure-{key}"></a>\n\n**[Figure {fig.number} · {fig.question}]({url})**'
    image = f"![{description}](figures/{key}.png)"
    caption = caption.replace("$", r"\$")
    if key in {"signed_writes", "probability_chord", "mass_room"}:
        rows = {"signed_writes": signed_markdown, "probability_chord": chord_markdown, "mass_room": mass_markdown}[key]()
        return (f"{label}\n\n{image}\n\n{caption}\n\n<details>\n"
                f"<summary>Read the measurements as text</summary>\n\n{rows}\n\n</details>")
    if key == "activation_reference":
        return (
            f"{label}\n\n{image}\n\n{caption}\n\n<details>\n"
            "<summary>Read the table as text</summary>\n\n"
            f"{description}\n\n{markdown_reference()}\n\n</details>"
        )
    if key == "river_table":
        return (
            f"{label}\n\n{image}\n\n{caption}\n\n<details>\n"
            "<summary>Read the table as text</summary>\n\n"
            f"{description}\n\n{markdown_river()}\n\n</details>"
        )
    if key == "activation_atlas":
        # Keep the actual comparisons selectable, copyable and screen-readable.
        return (
            f"{label}\n\n{image}\n\n{caption}\n\n<details>\n"
            "<summary>Read the table as text</summary>\n\n"
            f"{description}\n\n{markdown_matrix()}\n\n</details>\n\n"
            "<details>\n<summary>Check the sums for all five patterns</summary>\n\n"
            f"{markdown_readings()}\n\n</details>"
        )
    return f"{label}\n\n{image}\n\n{caption}"


def render_markdown_directives(text: str) -> str:
    text = re.sub(r"<!--\s*(FIG|EXPLORE):(\w+)\s*-->", figure, text)

    def drawer(m: re.Match) -> str:
        title = m.group(1).strip()
        return f"<details>\n<summary><strong>{title}</strong></summary>\n"

    text = re.sub(r"<!--\s*(?:PROOF|SOLUTION)_START:\s*(.*?)\s*-->", drawer, text)
    text = re.sub(r"<!--\s*(?:PROOF|SOLUTION)_END\s*-->", "\n</details>", text)

    def problem(m: re.Match) -> str:
        pid, difficulty, title = [s.strip() for s in m.group(1).split("|")]
        key = "problem-" + pid.replace(".", "-")
        return f'<a id="{key}"></a>\n\n#### Problem {pid} ({difficulty}) · {title}\n'

    text = re.sub(r"<!--\s*PROBLEM_START:\s*(.*?)\s*-->", problem, text)
    text = re.sub(r"<!--\s*PROBLEM_END\s*-->", "", text)
    return text


def local_links(full: str) -> str:
    """Go to the chapter text first, then to the matching local web edition.

    Explicit anchors keep long section links stable when a Markdown viewer
    generates different slugs for punctuation or inline math.
    """
    full = re.sub(
        r"\]\(" + re.escape(BASE) + r"part[1-6]-problems\.html#(problem-\d-\d)\)", r"](#\1)", full
    )
    title = re.compile(r"^(#{2,5}) (.+)$", re.M)
    ids = Counter(heading_id(m[2]) for m in title.finditer(full))
    internal = re.compile(
        r"\]\("
        + re.escape(BASE)
        + r"(?:ch\d\d|appendix|theorems|sources|evidence|negative-results)\.html#([-\w]+)\)"
    )
    targets = {m[1] for m in internal.finditer(full) if ids[m[1]] == 1}

    def linked(m):
        key = heading_id(m[2])
        return f'<a id="section-{key}"></a>\n\n{m[0]}' if key in targets else m[0]

    full = title.sub(linked, full)
    full = internal.sub(lambda m: f"](#section-{m[1]})" if m[1] in targets else m[0], full)
    return full.replace(f"]({BASE}", "](../docs/")


def main() -> None:
    files = [
        BOOK / "00_PREFACE_AND_TOC.md",
        *sorted(BOOK.glob("PART_*.md")),
        BOOK / "APPENDIX_TOOLKIT_AND_GLOSSARY.md",
        BOOK / "SOURCES.md",
        *(
            BOOK / "reference" / filename
            for filename in ("THEOREMS.md", "NEGATIVE_RESULTS.md", "EVIDENCE.md")
        ),
    ]
    chunks = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        text = re.sub(r"\]\(" + re.escape(BASE) + r"ch\d+\.html#fig-([\w-]+)\)", r"](#figure-\1)", text)
        chunks.append(render_markdown_directives(text))
    full = "\n\n---\n\n".join(chunks)
    # Chapter and exercise links work in the standalone file. Links into a
    # live experiment or a glossary still open the corresponding web page.
    full = re.sub(r"^(## Chapter (\d+) · .*)$", r'<a id="chapter-\2"></a>\n\n\1', full, flags=re.M)
    full = re.sub(
        r"^(## Part ([IVX]+) Practice Problems.*)$",
        lambda m: f'<a id="practice-{m[2].lower()}"></a>\n\n{m[1]}',
        full,
        flags=re.M,
    )
    full = re.sub(
        r"\]\(" + re.escape(BASE) + r"ch(\d\d).html\)", lambda m: f"](#chapter-{int(m[1])})", full
    )
    full = re.sub(
        r"\]\(" + re.escape(BASE) + r"part([1-6])-problems.html\)",
        lambda m: "](#practice-" + ("i", "ii", "iii", "iv", "v", "vi")[int(m[1]) - 1] + ")",
        full,
    )
    full = re.sub(
        r"^> \*\*Theorem (\d+)\.(\d+)\b",
        r'<a id="theorem-\1-\2"></a>\n\n> **Theorem \1.\2',
        full,
        flags=re.M,
    )
    full = re.sub(r"\]\(" + re.escape(BASE) + r"ch\d\d\.html#(theorem-\d+-\d+)\)", r"](#\1)", full)
    full = full.replace(f"]({BASE}evidence.json)", "](../docs/evidence.json)")
    letters = iter("abcdefghi")
    full = re.sub(
        r"^```python$", lambda _: f'<a id="lab-{next(letters)}"></a>\n\n```python', full, flags=re.M
    )
    full = re.sub(r"\]\(" + re.escape(BASE) + r"ch\d\d\.html#(lab-[a-i])\)", r"](#\1)", full)
    for filename, heading, key in (
        ("appendix", "# Appendix ·", "appendix"),
        ("sources", "# Sources & Contributions", "sources"),
        ("theorems", "# Theorems and proof checks", "theorems"),
        ("negative-results", "# Failed predictions and counterexamples", "failed-predictions"),
        ("evidence", "# Experiments and measurements", "measurements"),
    ):
        full = full.replace(f"\n{heading}", f'\n<a id="{key}"></a>\n\n{heading}', 1)
        full = full.replace(f"]({BASE}{filename}.html)", f"](#{key})")
    full = local_links(full)
    (BOOK / "BOOK_HIDDEN_INFORMATION_COMPLETE.md").write_bytes((full + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
