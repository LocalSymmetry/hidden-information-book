"""Build a continuous Markdown edition from the same sources as the web book."""

import re
from collections import Counter
from pathlib import Path

import editions
from visual_tables import worked_markdown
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
    key_url = f"ch{chapter:02d}.html#fig-{key}"
    url = BASE + editions.BOOKMARKS.get(key_url, key_url)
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

    text = re.sub(r"<!--\s*WORKED:(\w+)\s*-->", lambda m: worked_markdown(m[1]), text)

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


MANUAL = "BOOK_HIDDEN_INFORMATION_COMPLETE.md"
RESEARCH = "RESEARCH_COMPANION.md"
HUBS = {
    "index": ("# Hidden Information", "preface"),
    "appendix": ("# Appendix ·", "appendix"),
    "sources": ("# Sources & Contributions", "sources"),
    "theorems": ("# Theorems and proof checks", "theorems"),
    "negative-results": ("# Failed predictions and counterexamples", "failed-predictions"),
    "evidence": ("# Experiments and measurements", "measurements"),
    "companion": ("# Research companion", "companion"),
}


def volume(files, *, research):
    chunks = []
    for f in files:
        text = f.read_text(encoding="utf8").strip()
        if f.name == "00_PREFACE_AND_TOC.md":
            # GitHub scrolls to a fragment before equations in the long companion
            # finish rendering. Open the individual study at its top instead.
            text = text.replace(f"]({BASE}companion.html)", f"]({RESEARCH})")
            text = re.sub(
                r"\]\(" + re.escape(BASE) + r"study(\d{2})\.html\)",
                r"](companion/\1.md)",
                text,
            )
        chunks.append(render_markdown_directives(text))
    full = "\n\n---\n\n".join(chunks)
    full = re.sub(r"^(## Chapter (\d+) · .*)$", r'<a id="chapter-\2"></a>\n\n\1', full, flags=re.M)
    full = re.sub(r"^(# Study (\d+) · .*)$", r'<a id="study-\2"></a>\n\n\1', full, flags=re.M)
    full = re.sub(
        r"^(## Part ([IVX]+) Practice Problems.*)$",
        lambda m: f'<a id="practice-{m[2].lower()}"></a>\n\n{m[1]}',
        full,
        flags=re.M,
    )
    full = re.sub(
        r"^> \*\*Theorem (\d+)\.(\d+)\b",
        r'<a id="theorem-\1-\2"></a>\n\n> **Theorem \1.\2',
        full, flags=re.M,
    )
    def status(m):
        label, heading = editions.proof_index()[m[2] or "U.5"]
        return f"{m[0]}\n>\n> [Lean · {label}]({BASE}theorems.html#{heading_id(heading)})"

    full = re.sub(r"^> \*\*(Theorem (\d+\.\d+)\b|The Gaussian family rule)[^\n]*(?:\n>[^\n]*)*",
                  status, full, flags=re.M)
    letters = iter("g" if research else "abcdefhi")
    full = re.sub(
        r"^```python$", lambda _: f'<a id="lab-{next(letters)}"></a>\n\n```python', full, flags=re.M
    )
    for heading, key in HUBS.values():
        full = re.sub(r"^" + re.escape(heading), f'<a id="{key}"></a>\n\n{heading}', full, 1, flags=re.M)
    # GitHub slugs and the site's heading IDs differ for punctuation.
    # Use explicit targets for all unique sections in these manuscripts.
    title = re.compile(r"^(#{2,5}) (.+)$", re.M)
    counts = Counter(heading_id(m[2]) for m in title.finditer(full))
    def linked(m):
        key = heading_id(m[2])
        return f'<a id="section-{key}"></a>\n\n{m[0]}' if key and counts[key] == 1 else m[0]
    return title.sub(linked, full)


def main() -> None:
    files = [
        BOOK / "00_PREFACE_AND_TOC.md",
        *sorted(BOOK.glob("PART_*.md")),
        BOOK / "APPENDIX_TOOLKIT_AND_GLOSSARY.md",
        BOOK / "SOURCES.md",
        *(BOOK / "reference" / f for f in ("THEOREMS.md", "NEGATIVE_RESULTS.md", "EVIDENCE.md")),
    ]
    texts = {
        MANUAL: volume(files, research=False),
        RESEARCH: volume(sorted((BOOK / "companion").glob("*.md")), research=True),
    }
    anchors = {f: set(re.findall(r'<a id="([^"]+)"', md)) for f, md in texts.items()}
    for filename, text in texts.items():
        def link(m):
            url = editions.BOOKMARKS.get(m[1], m[1])
            page, _, key = url.partition("#")
            where = RESEARCH if page == "companion.html" or page.startswith("study") else MANUAL
            if page.endswith(".html") and page.split(".")[0] in HUBS:
                target = HUBS[page.split(".")[0]][1]
            elif hit := re.fullmatch(r"(ch|study)(\d\d)\.html", page):
                target = ("chapter" if hit[1] == "ch" else "study") + "-" + str(int(hit[2]))
            elif hit := re.fullmatch(r"part([1-6])-problems.html", page):
                target = "practice-" + ("i", "ii", "iii", "iv", "v", "vi")[int(hit[1]) - 1]
            else:
                target = ""
            if target and key:
                target = key.replace("fig-", "figure-", 1) if key.startswith("fig-") else key
                if target not in anchors[where]:
                    target = "section-" + key
            if target in anchors[where]:
                dest = "" if where == filename else where
                return f"]({dest}#{target})"
            return f"](../docs/{url})"

        text = re.sub(r"\]\(" + re.escape(BASE) + r"([^)]*)\)", link, text)
        # Same-page Markdown links also work in the continuous edition.
        def local(m):
            key = m[1]
            if key in anchors[filename]:
                return m[0]
            if "section-" + key in anchors[filename]:
                return "](#section-" + key + ")"
            return m[0]
        text = re.sub(r"\]\(#([-\w]+)\)", local, text)
        (BOOK / filename).write_text(text + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
