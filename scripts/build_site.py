#!/usr/bin/env python3
"""build_github_io_site.py · Generate the Gnomon 'Square Tetrad' GitHub Pages static web book."""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from activation_atlas import markdown_readings
from static_examples import paper_example
from reading_nav import figure_directory, heading_id, is_interactive, list_figures, outline, river_illustration, reading_tracks
from chapter_guides import directory, load_guides
from interactive_figures import FIGURES as INTERACTIVE, PART_FIGURES
from comparison_plates import cover_drawing
from svg_figures import FIGURES, roadmap

import editions
from visual_tables import worked_html

ROOT = Path(__file__).resolve().parent.parent
BOOK_DIR = ROOT / "book"
SITE_DIR = ROOT / "docs"
ASSETS_DIR = SITE_DIR / "assets"

PART_FILES = [
    (1, "Part I", "When Your Data Contains an Answer Your Model Cannot See", "PART_1_DATA_MODELS.md"),
    (2, "Part II", "Enough Information Is Not the Same as Reliable Information", "PART_2_RELIABLE_INFORMATION.md"),
    (3, "Part III", "Why Neural Activations See Different Shapes", "PART_3_ACTIVATION_GEOMETRY.md"),
    (4, "Part IV", "How Neural Networks Learn Hidden Information", "PART_4_NEURAL_LEARNING.md"),
    (5, "Part V", "How to Change a Neural Network Without Losing What Matters", "PART_5_HIDDEN_SYMMETRIES.md"),
    (6, "Part VI", "What a Smaller Transformer Cache Can Lose", "PART_6_KV_CACHE_REDUCTION.md"),
]

# Gnomon Certainty Ladder badge mapping (Rules R1–R4: tier word always travels with fill;
# red-orange REFUTED off-ladder always carries cross ✕; yellow is fill under ink ONLY).
# Status fills belong to ladder statuses only; anything else (method notes, counts,
# unknown words) wears the neutral NOTE_BADGE class.
NOTE_BADGE = "badge-note"
BADGE_META = {
    "PROVED": ("badge-proved", "PROVED"),
    "NUMERICALLY CHECKED": ("badge-checked", "NUMERICALLY CHECKED"),
    "PREREGISTERED": (NOTE_BADGE, "PREREGISTERED"),
    "EMPIRICAL": (NOTE_BADGE, "EMPIRICAL"),
    "OPEN": ("badge-open", "OPEN"),
    "OPEN / EMPIRICAL": ("badge-open", "OPEN / EMPIRICAL"),
    "COUNTEREXAMPLE": ("badge-refuted", "✕ COUNTEREXAMPLE"),
    "FAILED GATE": ("badge-refuted", "✕ FAILED GATE"),
}

MINI_GNOMON_ICON = (
    '<svg class="brand-mark" width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">'
    '<rect x="1.5" y="1.5" width="21" height="21" fill="var(--green)" stroke="currentColor" stroke-width="1.6"/>'
    '<rect x="1.5" y="9.5" width="13" height="13" fill="var(--paper)" stroke="currentColor" stroke-width="1.6"/>'
    '<rect x="1.5" y="15.5" width="7" height="7" fill="currentColor"/>'
    '</svg>'
)


# ---------------------------------------------------------------------------
# Lightweight, math-safe Markdown -> HTML renderer
# ---------------------------------------------------------------------------

def _table_cells(line: str) -> list[str]:
    """Read only top-level pipes as delimiters. Math and code can contain bars."""
    body = line.strip().removeprefix("|").removesuffix("|")
    cells = [""]
    for token in re.findall(r"\x60[^\x60]*\x60|\\[|$]|\$(?:\\.|[^$\\])+\$|[^|\x60$\\]+|.", body):
        if token == "|":
            cells.append("")
        else:
            cells[-1] += "|" if token == r"\|" else token
    return [cell.strip() for cell in cells]


def _inline_md(text: str) -> str:
    """Convert inline Markdown while keeping KaTeX math ($...$, $$...$$) 100% untouched.

    Fixes nested bold+italic (**... *italic* ...**) cleanly by matching non-greedy bold
    spans before single-asterisk italics after code and math tokens are stashed.
    """
    tokens: list[str] = []

    def stash(raw_html: str) -> str:
        idx = len(tokens)
        tokens.append(raw_html)
        return f"\x00TOK{idx}\x00"

    # 1. Escape literal currency \$ BEFORE math detection so KaTeX never triggers on prose prices
    text = text.replace(r"\$", "\x01DOLLAR\x01")

    # 2. Stash inline code `...`
    def repl_code(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", "$")
        return stash(f"<code>{html.escape(inner)}</code>")
    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 3. Stash display math $$...$$ and inline math $...$ (restore \$ inside math for KaTeX)
    def repl_dmath(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", r"\$")
        return stash(f'<span class="math-display">$${html.escape(inner)}$$</span>')
    text = re.sub(r"\$\$(.+?)\$\$", repl_dmath, text, flags=re.DOTALL)

    def repl_imath(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", r"\$")
        return stash(f'<span class="math-inline">${html.escape(inner)}$</span>')
    text = re.sub(r"\$(?!\s)([^\$\n]+?)(?<!\s)\$", repl_imath, text)

    # 4. Escape HTML in remaining prose
    text = html.escape(text)
    text = text.replace("\x01DOLLAR\x01", "&#36;")

    # Use local links when the printed manuscript cites the web edition.
    text = text.replace("](https://localsymmetry.github.io/hidden-information-book/", "](")

    # 5. Links [label](url)
    def repl_link(m: re.Match) -> str:
        lbl, url = m.group(1), m.group(2)
        ext = ' target="_blank" rel="noopener"' if url.startswith("http") else ""
        return stash(f'<a href="{url}"{ext}>{lbl}</a>')
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 6. Bold & italic (non-greedy outer bold first so **... *italic* ...** parses cleanly!)
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", text)

    # 7. Restore stashed tokens
    for i, val in reversed(list(enumerate(tokens))):
        text = text.replace(f"\x00TOK{i}\x00", val)
    return text


def _render_badges_from_line(line: str) -> str:
    """Evidence labels for the block that follows them."""
    found = re.findall(r"`\[([^\]]+)\]`", line)
    if not found:
        return ""
    pills = []
    for b in found:
        cls, lbl = BADGE_META.get(b.upper(), (NOTE_BADGE, b.upper()))
        pills.append(f'<span class="badge {cls}">{html.escape(lbl)}</span>')
    return '<div class="badge-bar" role="group" aria-label="Evidence for the next item">' + "".join(pills) + "</div>"


_THEOREM_NO_RE = re.compile(r"^(<p><strong>)((?:Theorem|Lemma|Proposition|Corollary|Definition) [0-9.]+)")


def _mark_theorem_number(box_html: str) -> str:
    """Wrap the leading 'Theorem n.m' of a theorem box in span.thm-no (text unchanged).

    The number is author-typed inside the opening bold run, so it is located in the
    box's own rendered first paragraph, anchored at the start of the box.
    """
    return _THEOREM_NO_RE.sub(r'\1<span class="thm-no">\2</span>', box_html, count=1)


# ---------------------------------------------------------------------------
# Chapter-opening quarter-dial (inline SVG)
# ---------------------------------------------------------------------------
# Chapter n of N sits at n * 90 / (N + 1) degrees from the vertical rod, so neither
# the first nor the last chapter lies on an axis. Ticks are 8 units long, 17 at the
# last chapter of each part; part numerals sit inside the arc at each part's middle.

DIAL_R, DIAL_PX, DIAL_PY = 132.0, 170.0, 160.0  # arc radius and the rod's foot (pivot), SVG units


def _dial_pt(deg: float, r: float) -> tuple[float, float]:
    a = math.radians(deg)
    return DIAL_PX - r * math.sin(a), DIAL_PY - r * math.cos(a)


def _dial_line(d: float, r0: float, r1: float, cls: str) -> str:
    (x0, y0), (x1, y1) = _dial_pt(d, r0), _dial_pt(d, r1)
    return f'<line class="{cls}" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}"/>'


def part_spans(chapters: list[dict]) -> list[tuple[int, int]]:
    """(first, last) chapter number of each part, in PART_FILES order."""
    spans = []
    for pidx, _, _, _ in PART_FILES:
        nums = [c["num"] for c in chapters if c["part_idx"] == pidx]
        spans.append((min(nums), max(nums)))
    return spans


def part_roman(part_num: str) -> str:
    """'Part IV' -> 'IV'."""
    return part_num.split(" ", 1)[1]


def dial_svg(spans: list[tuple[int, int]], romans: list[str], n_total: int,
             chapter: int | None = None, part: int | None = None) -> str:
    """Quarter-dial SVG. chapter: this chapter's number (shadow + numeral).
    part: part index 0..5 for a practice page (band under the part's ticks + shadow)."""
    R, PX, PY = DIAL_R, DIAL_PX, DIAL_PY
    step = 90.0 / (n_total + 1)
    ends = {b for _, b in spans}
    out = [f'<line class="d-ground" x1="{PX - R - 6:.1f}" y1="{PY}" x2="{PX}" y2="{PY}"/>']
    x0, y0 = _dial_pt(0, R)
    x1, y1 = _dial_pt(90, R)
    out.append(f'<path class="d-arc" d="M{x0:.1f} {y0:.1f} A{R} {R} 0 0 0 {x1:.1f} {y1:.1f}"/>')
    if part is not None:  # the part's span: a thin band under the ticks
        a, b = spans[part]
        d0, d1 = (a - .5) * step, (b + .5) * step
        (ax, ay), (bx, by) = _dial_pt(d0, R), _dial_pt(d1, R)
        (cx, cy), (dx, dy) = _dial_pt(d1, R - 8), _dial_pt(d0, R - 8)
        out.append(f'<path class="d-band" d="M{ax:.1f} {ay:.1f} A{R} {R} 0 0 0 {bx:.1f} {by:.1f} '
                   f'L{cx:.1f} {cy:.1f} A{R - 8} {R - 8} 0 0 1 {dx:.1f} {dy:.1f} Z"/>')
    for n in range(1, n_total + 1):
        out.append(_dial_line(n * step, R, R - (17 if n in ends else 8),
                              "d-tick" + (" d-tick-part" if n in ends else "")))
    tip = chapter if chapter else (spans[part][1] if part is not None else None)
    if tip:
        out.append(_dial_line(tip * step, 0, R + 5, "d-shadow"))
    for i, (a, b) in enumerate(spans):
        x, y = _dial_pt((a + b) / 2 * step, R - 30)
        cur = " d-part-cur" if (part == i or (chapter and a <= chapter <= b)) else ""
        out.append(f'<text class="d-part{cur}" x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle">{romans[i]}</text>')
    if chapter:
        x, y = _dial_pt(chapter * step, R + 15)
        out.append(f'<text class="d-ch" x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle">{chapter}</text>')
    out.append(f'<line class="d-rod" x1="{PX}" y1="{PY}" x2="{PX}" y2="{PY - R - 12:.1f}"/>')
    out.append(f'<circle class="d-foot" cx="{PX}" cy="{PY}" r="2.5"/>')
    return ('<svg class="dial-svg" viewBox="0 0 180 170" aria-hidden="true" focusable="false">'
            + "".join(out) + "</svg>")


def dial_html(chapters: list[dict], *, chapter: int | None = None, part: int | None = None) -> str:
    """The dial block for a chapter page (chapter number) or a practice page (part index 0..5)."""
    spans = part_spans(chapters)
    romans = [part_roman(pnum) for _, pnum, _, _ in PART_FILES]
    n_total = len(chapters)
    if chapter is not None:
        pidx = next(i for i, (a, b) in enumerate(spans) if a <= chapter <= b)
        label = f"Chapter {chapter} of {n_total}, Part {romans[pidx]}"
    else:
        a, b = spans[part]
        label = f"Practice for Part {romans[part]}, chapters {a} to {b} of {n_total}"
    return (f'<div class="dial" role="img" aria-label="{label}">'
            + dial_svg(spans, romans, n_total, chapter=chapter, part=part) + "</div>")


def recorded_data(key: str) -> list | None:
    """Use the actual rows in the companion records, including their leading spaces."""
    here = ROOT / "labs" / "recordings"
    if key == "drawers":
        lab = (here / "feature-role.html").read_text(encoding="utf8")
        data = json.JSONDecoder().raw_decode(lab.split("const data=", 1)[1])[0]["pair"]
        assert [row["letter"] for row in data] == ["K", "H"]
    elif key == "signs":
        tests = json.loads((here / "glimmer.json").read_bytes())
        row = dict(zip(tests["fields"], tests["rows"][0], strict=True))
        assert (row["a"], row["b"], row["c"], row["donor_a"], row["donor_b"]) == (125, 421, 189, 484, 229)
        data = [row[name] for name in ("native", "K", "V", "KV")]
    else:
        return None
    return data


def md_to_html(md: str) -> str:
    """Convert structured chapter, practice-problem, or appendix Markdown to Gnomon HTML."""
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        if worked := re.fullmatch(r"<!--\s*WORKED:(\w+)\s*-->", stripped):
            out.append(worked_html(worked[1]))
            i += 1
            continue

        # A responsive figure has HTML labels even when its marks are SVG.
        m_fig = re.match(r"^<!--\s*FIG:([a-zA-Z0-9_]+)\s*-->$", stripped)
        if m_fig:
            key = m_fig.group(1)
            diagram = FIGURES[key]
            out.append(
                f'<figure class="book-figure" id="fig-{key}" aria-labelledby="{key}-title">'
                f'<figcaption><span class="track-tag">Figure {diagram.number}</span>'
                f'<strong id="{key}-title">{html.escape(diagram.question)}</strong></figcaption>'
                f'<div class="drawing">{diagram.body}</div>'
                f'<p class="takeaway">{html.escape(diagram.takeaway)}</p></figure>'
            )
            if key == "activation_atlas":
                out.append(
                    '<details class="proof-drawer" id="activation-readings">'
                    '<summary>A set of readings for Figure 8.3</summary><div class="proof-body">'
                    + md_to_html(markdown_readings()) + '</div></details>'
                )
            i += 1
            continue

        # Progressive enhancement. Keep the worked example for print and no-script readers.
        experiment = re.fullmatch(r"<!--\s*EXPLORE:(\w+)\s*-->", stripped)
        if experiment:
            key = experiment.group(1)
            fig = INTERACTIVE[key]
            data = recorded_data(key)
            reading = f' data-readings="{html.escape(json.dumps(data))}"' if data is not None else ""
            diagram = paper_example(key, data)
            out.append(
                f'<figure class="experiment" id="fig-{key}" data-experiment="{key}"{reading} aria-labelledby="{key}-title">'
                f'<figcaption><span class="track-tag">Figure {fig.number}</span>'
                f'<strong id="{key}-title">{html.escape(fig.question)}</strong></figcaption>'
                f'{diagram}<p class="static-example">{html.escape(fig.example)}</p></figure>'
            )
            i += 1
            continue

        # Practice Problem Card <!-- PROBLEM_START: ID | DIFF | TITLE -->
        m_prob = re.match(r"^<!--\s*PROBLEM_START:\s*(.*?)\s*-->$", stripped)
        if m_prob:
            meta_parts = [p.strip() for p in m_prob.group(1).split("|")]
            pid = meta_parts[0] if len(meta_parts) >= 1 else ""
            pdiff = meta_parts[1] if len(meta_parts) >= 2 else ""
            ptitle = meta_parts[2] if len(meta_parts) >= 3 else m_prob.group(1)
            slug = re.sub(r"[^a-z0-9]+", "-", f"problem-{pid}".lower()).strip("-")
            i += 1
            buf = []
            while i < n and not re.match(r"^<!--\s*PROBLEM_END\s*-->$", lines[i].strip()):
                buf.append(lines[i])
                i += 1
            i += 1  # consume PROBLEM_END
            inner_html = md_to_html("\n".join(buf))
            out.append(
                f'<section class="problem-card" id="{slug}">'
                f'<div class="problem-head">'
                f'<div class="problem-meta">'
                f'<span class="problem-id">PROBLEM {html.escape(pid)}</span>'
                f'<span class="problem-diff">{html.escape(pdiff)}</span>'
                f'</div>'
                f'<h3 class="problem-title">{_inline_md(ptitle)}</h3>'
                f'</div>'
                f'<div class="problem-body">{inner_html}</div>'
                f'</section>'
            )
            continue

        # Collapsible worked solution drawer <!-- SOLUTION_START: title -->
        m_sol = re.match(r"^<!--\s*SOLUTION_START:\s*(.*?)\s*-->$", stripped)
        if m_sol:
            title = m_sol.group(1)
            i += 1
            buf = []
            while i < n and not re.match(r"^<!--\s*SOLUTION_END\s*-->$", lines[i].strip()):
                buf.append(lines[i])
                i += 1
            i += 1  # consume SOLUTION_END
            inner_html = md_to_html("\n".join(buf))
            out.append(
                f'<details class="solution-drawer"><summary>{_inline_md(title)}</summary>'
                f'<div class="solution-body">{inner_html}</div></details>'
            )
            continue

        # Collapsible proof / research drawer <!-- PROOF_START: title -->
        m_pf = re.match(r"^<!--\s*PROOF_START:\s*(.*?)\s*-->$", stripped)
        if m_pf:
            title = m_pf.group(1)
            i += 1
            buf = []
            while i < n and not re.match(r"^<!--\s*PROOF_END\s*-->$", lines[i].strip()):
                buf.append(lines[i])
                i += 1
            i += 1  # consume PROOF_END
            inner_html = md_to_html("\n".join(buf))
            out.append(
                f'<details class="proof-drawer"><summary>{_inline_md(title)}</summary>'
                f'<div class="proof-body">{inner_html}</div></details>'
            )
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "text"
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_str = "\n".join(code_lines)
            label = {"python": "Python · Executable NumPy Lab", "sql": "SQL", "yaml": "YAML", "text": "Text"}.get(lang, lang.upper())
            out.append(
                f'<div class="code-wrap"><div class="code-head">'
                f'<span class="code-lang">{html.escape(label)}</span>'
                f'<button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button></div>'
                f'<pre><code class="language-{html.escape(lang)}">{html.escape(code_str)}</code></pre></div>'
            )
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2]
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                math_body = "\n".join(math_lines)
            out.append(f'<div class="math-block">$${html.escape(math_body)}$$</div>')
            continue

        # Headings
        m_h = re.match(r"^(#{1,5})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            slug = heading_id(htxt)
            out.append(f'<h{lvl} id="{slug}">{_inline_md(htxt)}</h{lvl}>')
            i += 1
            continue

        # Render the named mathematical environments in blockquotes.
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            first = q_lines[0] if q_lines else ""
            if first.startswith("**Badges:**"):
                out.append(_render_badges_from_line(first))
            elif first.startswith(("**Theorem ", "**The Gaussian family rule")):
                inner = _mark_theorem_number(md_to_html("\n".join(q_lines)))
                number = re.match(r"\*\*Theorem (\d+\.\d+)\b", first)
                ident = f' id="theorem-{number[1].replace(".", "-")}"' if number else ''
                key = number[1] if number else "U.5"
                label, heading = editions.proof_index()[key]
                link = f'theorems.html#{heading_id(heading)}'
                check = (f'<a class="proof-status" href="{link}" data-result="{key}">'
                         f'Lean · {label}</a>')
                out.append(f'<div class="theorem-box"{ident}>{inner}{check}</div>')
            elif first.startswith("**Sidebar"):
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<aside class="sidebar-note">{inner}</aside>')
            elif first.startswith("**Example"):
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<aside class="example-box">{inner}</aside>')
            elif first.startswith(("**Warning", "**Caution", "**Pitfall")):
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<aside class="warning-box">{inner}</aside>')
            else:
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<blockquote class="callout">{inner}</blockquote>')
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            hdr_cells = _table_cells(stripped)
            align_cells = _table_cells(lines[i + 1])
            aligns = []
            for ac in align_cells:
                if ac.endswith(":") and ac.startswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows_html = []
            while i < n and lines[i].strip().startswith("|"):
                cells = _table_cells(lines[i])
                if len(cells) != len(hdr_cells):
                    raise ValueError(f"Ragged table under {hdr_cells!r} on line {i + 1}: {lines[i]}")
                tds = []
                for idx_c, cell in enumerate(cells):
                    al = aligns[idx_c] if idx_c < len(aligns) else "left"
                    tds.append(f'<td style="text-align:{al}">{_inline_md(cell)}</td>')
                rows_html.append("<tr>" + "".join(tds) + "</tr>")
                i += 1
            ths = "".join(
                f'<th scope="col" style="text-align:{aligns[k] if k < len(aligns) else "left"}">{_inline_md(h)}</th>'
                for k, h in enumerate(hdr_cells)
            )
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead>'
                f'<tbody>{"".join(rows_html)}</tbody></table></div>'
            )
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and (re.match(r"^[-*]\s+", lines[i].strip()) or (lines[i].startswith("  ") and items)):
                if re.match(r"^[-*]\s+", lines[i].strip()):
                    items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            lis = "".join(f"<li>{_inline_md(it)}</li>" for it in items)
            out.append(f"<ul>{lis}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and (re.match(r"^\d+\.\s+", lines[i].strip()) or (lines[i].startswith("   ") and items)):
                if re.match(r"^\d+\.\s+", lines[i].strip()):
                    items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            lis = "".join(f"<li>{_inline_md(it)}</li>" for it in items)
            out.append(f"<ol>{lis}</ol>")
            continue

        # Paragraph (collect consecutive non-special lines; honor Markdown trailing 2-space hard line breaks!)
        p_raw = [ln]
        i += 1
        while i < n:
            nxt_raw = lines[i]
            nxt = nxt_raw.strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt.startswith("<!--")
                or nxt.startswith("|")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            p_raw.append(nxt_raw)
            i += 1
        rendered_chunks = []
        for idx_p, raw_ln in enumerate(p_raw):
            hard_br = raw_ln.endswith("  ") and idx_p < len(p_raw) - 1
            rendered_chunks.append(_inline_md(raw_ln.strip()) + ("<br>" if hard_br else (" " if idx_p < len(p_raw) - 1 else "")))
        out.append(f"<p>{''.join(rendered_chunks)}</p>")

    return "\n".join(out)


def strip_plain_text(md: str) -> str:
    txt = re.sub(r"```.*?```", " ", md, flags=re.DOTALL)
    txt = re.sub(r"<!--.*?-->", " ", txt)
    txt = re.sub(r"[#*_`>|]", " ", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()


# ---------------------------------------------------------------------------
# Parse Chapters & Part Practice Problem Sets from PART_*.md
# ---------------------------------------------------------------------------

def parse_all_parts() -> tuple[list[dict], list[dict]]:
    chapters: list[dict] = []
    problem_sets: list[dict] = []

    for part_idx, part_num, part_title, fname in PART_FILES:
        raw = (BOOK_DIR / fname).read_text(encoding="utf-8")

        # Separate trailing "## Part X Practice Problems & Worked Solutions" cleanly
        prob_match = re.search(r"(?=^## Part [IVX]+ Practice Problems\b)", raw, flags=re.MULTILINE)
        if prob_match:
            ch_section = raw[:prob_match.start()].strip()
            prob_section = raw[prob_match.start():].strip()
            p_lines = prob_section.splitlines()
            p_title = re.sub(r"^##\s+", "", p_lines[0].strip())
            p_sub = ""
            p_start = 1
            if len(p_lines) > 1 and p_lines[1].strip().startswith("### "):
                p_sub = p_lines[1].strip()[4:].strip().strip("*")
                p_start = 2
            p_body = "\n".join(p_lines[p_start:]).strip()
            p_words = len(p_body.split())
            problem_sets.append({
                "part_idx": part_idx,
                "part_num": part_num,
                "part_title": part_title,
                "slug": f"part{part_idx}-problems.html",
                "title": p_title,
                "subtitle": p_sub,
                "body_md": p_body,
                "words": p_words,
                "read_min": max(4, math.ceil(p_words / 180)),
            })
        else:
            ch_section = raw.strip()

        # Split chapters on "## Chapter N · ..."
        splits = re.split(r"(?=^## Chapter \d+\s+·)", ch_section, flags=re.MULTILINE)
        part_intro = splits[0].strip()
        for idx_s, chunk in enumerate(splits[1:]):
            lines = chunk.strip().splitlines()
            m_hdr = re.match(r"^## Chapter (\d+)\s+·\s+(.*)$", lines[0].strip())
            if not m_hdr:
                continue
            ch_num = int(m_hdr.group(1))
            ch_title = m_hdr.group(2).strip()
            ch_sub = ""
            body_start = 1
            if len(lines) > 1 and lines[1].strip().startswith("### "):
                ch_sub = lines[1].strip()[4:].strip().strip("*")
                body_start = 2
            body_md = "\n".join(lines[body_start:]).strip()
            body_md = re.sub(r"\n---\s*$", "", body_md).strip()
            words = len(body_md.split())
            read_min = max(3, math.ceil(words / 210))
            chapters.append({
                "num": ch_num,
                "slug": f"ch{ch_num:02d}.html",
                "part_idx": part_idx,
                "part_num": part_num,
                "part_title": part_title,
                "part_intro": part_intro if idx_s == 0 else "",
                "title": ch_title,
                "subtitle": ch_sub,
                "body_md": body_md,
                "words": words,
                "read_min": read_min,
            })

    chapters.sort(key=lambda c: c["num"])
    problem_sets.sort(key=lambda p: p["part_idx"])
    assert len(chapters) == 21, f"Expected 21 chapters, found {len(chapters)}"
    assert len(problem_sets) == 6, f"Expected 6 practice problem sets, found {len(problem_sets)}"
    return chapters, problem_sets


# ---------------------------------------------------------------------------
# Reference Builders (Theorems, Negative Results, Evidence)
# ---------------------------------------------------------------------------

REFERENCE_DIR = BOOK_DIR / "reference"


def reference_page(name: str) -> str:
    """Use the same Markdown for print, the reader and repository previews."""
    return (REFERENCE_DIR / name).read_text(encoding="utf-8")


def build_evidence_md_and_json() -> tuple[str, dict]:
    manifest = json.loads(reference_page("measurements.json"))
    notes = ROOT / "labs" / "recordings"
    manifest["claims"].extend(json.loads((notes / "summary.json").read_bytes()))
    for claim in manifest["claims"]:
        claim["section"] = editions.BOOKMARKS.get(claim["section"], claim["section"])
    return reference_page("EVIDENCE.md"), manifest


# ---------------------------------------------------------------------------
# Page Shell · Gnomon Square Tetrad
# ---------------------------------------------------------------------------

def build_sidebar_html(chapters: list[dict], problem_sets: list[dict], active_slug: str) -> str:
    by_part: dict[int, list[dict]] = {}
    for ch in chapters:
        by_part.setdefault(ch["part_idx"], []).append(ch)
    prob_by_part = {ps["part_idx"]: ps for ps in problem_sets}

    parts_html = []
    home_cls = "nav-link active" if active_slug == "index.html" else "nav-link"
    parts_html.append(f'<a class="{home_cls}" href="index.html"><strong>Preface &amp; Reading Tracks</strong></a>')
    fig_cls = "nav-link active" if active_slug == "figures.html" else "nav-link"
    parts_html.append(f'<a class="{fig_cls}" href="figures.html"><strong>Figures by chapter</strong></a>')
    guide_cls = "nav-link active" if active_slug.startswith(("glossary", "guide")) else "nav-link"
    parts_html.append(f'<a class="{guide_cls}" href="glossary.html"><strong>Illustrated glossary</strong></a>')

    research = editions.in_companion(active_slug)
    parts_html.append(editions.study_nav(active_slug))
    for pidx, pnum, ptitle, _ in (() if research else PART_FILES):
        items = []
        for ch in by_part[pidx]:
            cls = "nav-link active" if ch["slug"] == active_slug else "nav-link"
            items.append(
                f'<li><a class="{cls}" href="{ch["slug"]}">'
                f'<span class="ch-num">{ch["num"]}.</span> {html.escape(ch["title"])}</a></li>'
            )
        ps = prob_by_part.get(pidx)
        if ps:
            pcls = "nav-link nav-prob active" if ps["slug"] == active_slug else "nav-link nav-prob"
            items.append(
                f'<li><a class="{pcls}" href="{ps["slug"]}">'
                f'<span class="prob-tag">EX</span> {html.escape(pnum)} Practice Problems</a></li>'
            )
        parts_html.append(
            f'<div class="nav-part">'
            f'<div class="nav-part-title">{html.escape(pnum)} · {html.escape(ptitle)}</div>'
            f'<ul>{"".join(items)}</ul></div>'
        )

    hubs = [
        ("appendix.html", "Appendix · Tools and notation"),
        ("sources.html", "Sources and contributions"),
        ("theorems.html", "Theorems and proof checks"),
        ("negative-results.html", "Failed predictions and counterexamples"),
        ("evidence.html", "Experiments and measurements"),
    ]
    if research:
        hubs = [("feature-roles.html", "Research note on feature roles"),
                ("records.html", "Recorded experiments"), *hubs]
    hub_lis = []
    for slug, lbl in hubs:
        cls = "nav-link active" if slug == active_slug else "nav-link"
        hub_lis.append(f'<li><a class="{cls}" href="{slug}">{html.escape(lbl)}</a></li>')
    parts_html.append(f'<div class="nav-part"><div class="nav-part-title">Reference</div><ul>{"".join(hub_lis)}</ul></div>')
    return "\n".join(parts_html)


def render_page(
    *,
    title: str,
    meta_desc: str,
    active_slug: str,
    chapters: list[dict],
    problem_sets: list[dict],
    body_html: str,
    prev_link: tuple[str, str] | None = None,
    next_link: tuple[str, str] | None = None,
    kicker: str = "",
    read_min: int | None = None,
    dial: str = "",
    opening_html: str = "",
) -> str:
    """dial: the chapter-opening dial block (chapter and practice pages only). When given,
    the kicker, reading meta and opening_html (title, subtitle) are wrapped in
    header.ch-open with the dial first; body_html follows the header."""
    sidebar = build_sidebar_html(chapters, problem_sets, active_slug)
    body_html = editions.legacy_links(active_slug) + body_html
    prev_html = (
        f'<a class="pager-card prev" href="{prev_link[0]}"><span class="pager-dir">← Previous</span>'
        f'<span class="pager-title">{html.escape(prev_link[1])}</span></a>'
        if prev_link else "<div></div>"
    )
    next_html = (
        f'<a class="pager-card next" href="{next_link[0]}"><span class="pager-dir">Next →</span>'
        f'<span class="pager-title">{html.escape(next_link[1])}</span></a>'
        if next_link else "<div></div>"
    )
    kicker_html = f'<div class="page-kicker">{html.escape(kicker)}</div>' if kicker else ""
    read_html = f'<div class="read-meta">About {read_min} minutes</div>' if read_min else ""
    open_tag = f'<header class="ch-open">{dial}' if dial else ""
    close_tag = "</header>" if dial else ""
    home = active_slug == "index.html"
    menu = '<button type="button" class="icon-btn" id="menu-toggle" aria-label="Toggle table of contents">☰</button>'
    nav = f'''    <aside class="sidebar" id="sidebar" aria-label="Table of Contents">
      <div class="sidebar-inner">
        {sidebar}
      </div>
    </aside>'''
    quick_links = ""
    figure_assets = ""
    if '<figure ' in body_html:
        figure_assets = '\n  <link rel="stylesheet" href="assets/figures.css">'
    if any(mark in body_html for mark in ('data-visual=', 'class="vt-', 'class="geo-key')):
        figure_assets += '\n  <link rel="stylesheet" href="assets/visual_tables.css">'
    if 'data-visual=' in body_html:
        figure_assets += '\n  <script defer src="assets/visual_tables.js"></script>'
    if 'class="loop-example"' in body_html:
        figure_assets += '\n  <link rel="stylesheet" href="assets/loop_figures.css">'
        figure_assets += '\n  <script defer src="assets/loop_figures.js"></script>'
    if 'data-experiment="' in body_html:
        figure_assets += '\n  <script defer src="assets/figures.js"></script>'
    if active_slug.startswith(("ch", "guide", "glossary", "study")):
        figure_assets += '\n  <link rel="stylesheet" href="assets/guides.css">'
        figure_assets += '\n  <script defer src="assets/guides.js"></script>'

    if home:
        # Keep all chapter links within reach, even without scripts.
        menu = f'''<details class="home-contents">
        <summary id="menu-toggle"><span aria-hidden="true">☰</span> Contents</summary>
        {nav}
      </details>'''
        nav = ""
        quick_links = '<a href="figures.html">Figures</a><a href="glossary.html">Glossary</a>'
        figure_assets += '\n  <link rel="stylesheet" href="assets/preface.css">'
        figure_assets += '\n  <script defer src="assets/preface.js"></script>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light" data-font="serif">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} · Hidden Information</title>
  <meta name="description" content="{html.escape(meta_desc)}">
  <link rel="stylesheet" href="assets/vendor/type/type.css">
  <link rel="stylesheet" href="assets/style.css">{figure_assets}
  <link rel="stylesheet" href="assets/companion.css">
  <link rel="stylesheet" href="assets/vendor/katex/katex.min.css">
  <script defer src="assets/vendor/katex/katex.min.js"></script>
  <script defer src="assets/book.js"></script>
</head>
<body{' class="home"' if home else ''}>
  <header class="topbar">
    <div class="topbar-left">
      {menu}
      <a class="brand" href="index.html" aria-label="Hidden Information home">{MINI_GNOMON_ICON}<span class="brand-text">Hidden Information</span><span class="brand-ed">2ND ED.</span></a>
    </div>
    <div class="topbar-right">{quick_links}
      <div class="search-box">
        <input type="search" id="search-input" placeholder="Search… (/)" aria-label="Search book">
        <div id="search-results" class="search-results" hidden></div>
      </div>
      <button type="button" class="icon-btn" id="font-toggle" title="Toggle STIX serif / sans typography">Aa</button>
      <button type="button" class="icon-btn" id="theme-toggle" title="Toggle light / dark theme">◐</button>
    </div>
  </header>

  <div class="layout">
{nav}

    <main class="content">
      <article class="prose">
        {open_tag}{kicker_html}
{read_html}
        {opening_html}{close_tag}{body_html}
      </article>
      <nav class="pager" aria-label="Chapter navigation">
        {prev_html}
        {next_html}
      </nav>
      <footer class="site-footer">
        <div><strong>Hidden Information</strong> · LocalSymmetry / Gnomon Research Series (Second Edition, Dec 2026)</div>
        <div><a href="companion.html">Research companion</a> · <a href="theorems.html">Theorem Index</a> · <a href="negative-results.html">Negative Results</a> · <a href="evidence.html">Evidence Ledger</a> · <a href="appendix.html">Appendix</a></div>
      </footer>
    </main>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CSS & JS Assets · Official Gnomon 'Square Tetrad'
# ---------------------------------------------------------------------------

STYLE_CSS = """/* Hidden Information · Gnomon 'Square Tetrad' Open-Web Textbook Stylesheet.
   One seam: the only curve in the book is the quarter-dial at a chapter opening (rod, ground, arc, 21 ticks,
   one shadow). Everything else is straight: radius 0, two rule weights, one label style, labels hung in a
   margin column when the column has room. */
:root {
  --paper: #FFFFFF;
  --mist: #F1F7F7;
  --ink: #001A20;
  --slate: #4C5B5F;
  --rule: #D1DBDD;

  --pencil-1: #9ABAB7;
  --pencil-2: #83A7A3;
  --pencil-3: #6B9490;
  --petrol-1: #0B6963;
  --petrol-2: #085550;
  --petrol-3: #00403C;

  --green: #085550;
  --violet: #7A4FB5;
  --violet-tint: #F1EBFE;
  --violet-hatch: #C9B8E6;
  --red-orange: #B33A0C;
  --red-orange-fill: #B33A0C;
  --red-orange-tint: #FDEFE9;
  --yellow: #E2B500;
  --yellow-tint: #FBF2CC;

  --open: var(--yellow);
  --refuted: var(--red-orange-fill);
  --theirs: var(--violet);
  --ours: var(--green);
  --example-bg: var(--yellow-tint);
  --example-rule: var(--yellow);
  --warning: var(--red-orange);
  --warning-bg: var(--red-orange-tint);

  --bg: var(--paper);
  --surface: var(--paper);
  --raised: var(--mist);
  --code-bg: var(--mist);
  --border: var(--rule);

  --font-serif: "STIX Two Text", "STIX Two", Georgia, Cambria, "Times New Roman", serif;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: "Atkinson Hyperlegible Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;

  /* Grid: a 14 px half-module, two rule weights, one label style */
  --m: 28px;
  --hair: 1px;           /* separation: table rows, drawers, pager, sidebar */
  --firm: 2px;           /* emphasis: the dial's rod and the top of a statement only */
  --margin-col: 12rem;   /* hung labels and the dial live here when the column has room */
  --gap-col: 1.5rem;
  --text-col: 40rem;
}

[data-theme="dark"] {
  --paper: #001318;
  --mist: #062128;
  --ink: #E9F2F3;
  --slate: #9ABAB7;
  --rule: #173840;
  --bg: var(--paper);
  --surface: var(--paper);
  --raised: var(--mist);
  --code-bg: #07262E;
  --border: var(--rule);
  --green: #84C6BF;
  --violet: #AF85F0;
  --violet-tint: #281E38;
  --red-orange: #F2744D;
  --red-orange-tint: #381B12;
  --yellow-tint: #2D2301;
}

[data-font="sans"] body { font-family: var(--font-sans); font-size: 16.5px; }
[data-font="serif"] body { font-family: var(--font-serif); font-size: 18px; }

* { box-sizing: border-box; }
html { scroll-behavior: smooth; overflow-x: clip; max-width: 100%; }
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
}
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--font-serif); font-size: 18px; line-height: 1.62;
  -webkit-font-smoothing: antialiased; overflow-x: clip; max-width: 100%;
}

/* THE LABEL STYLE: one voice for every small label. The text face in small capitals, slate, lightly tracked.
   all-small-caps calms the labels that are typed in capitals (badges, PROBLEM 1.1) as well as the mixed-case ones. */
.page-kicker, .badge, .problem-id, .problem-diff, thead th,
.proof-drawer summary, .solution-drawer summary, .nav-part-title, .pager-dir,
.track-tag, h5, .brand-ed, .prob-tag, .code-head {
  font-family: var(--font-serif);
  font-variant-caps: all-small-caps;
  font-variant-numeric: lining-nums;
  letter-spacing: 0.06em;
  font-weight: 400;
  text-transform: none;
}
[data-font="sans"] :is(.page-kicker, .badge, .problem-id, .problem-diff, thead th,
.proof-drawer summary, .solution-drawer summary, .nav-part-title, .pager-dir, .track-tag, h5, .brand-ed,
.prob-tag, .code-head) { font-family: var(--font-sans); }

/* Top bar */
.topbar {
  position: sticky; top: 0; z-index: 50;
  height: 56px; padding: 0 16px;
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  background: var(--paper); border-bottom: var(--hair) solid var(--rule);
}
.topbar-left, .topbar-right { display: flex; align-items: center; gap: 8px; min-width: 0; }
.topbar-left { flex: 1 1 auto; overflow: hidden; }
.topbar-right { flex: 0 0 auto; }
.brand {
  display: inline-flex; align-items: center; gap: 8px;
  text-decoration: none; color: var(--ink);
  font-weight: 600; font-size: 17px; letter-spacing: -0.01em;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0;
}
.brand-mark { flex-shrink: 0; display: block; }
.brand-text { overflow: hidden; text-overflow: ellipsis; }
.brand-ed { flex-shrink: 0; font-size: 15px; color: var(--slate); padding: 0 2px; }
.icon-btn {
  background: var(--paper); color: var(--ink); border: var(--hair) solid var(--rule);
  border-radius: 0; padding: 4px 9px; height: 32px;
  font-family: var(--font-sans); font-size: 13px; cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.icon-btn:hover { border-color: var(--ink); }

/* Search */
.search-box { position: relative; }
#search-input {
  width: 210px; height: 32px; padding: 4px 10px; border-radius: 0;
  border: var(--hair) solid var(--rule); background: var(--paper); color: var(--ink);
  font-family: var(--font-serif); font-size: 15px;
  transition: width 0.15s ease, border-color 0.15s ease;
}
#search-input:focus { outline: none; border-color: var(--ink); }
.search-results {
  position: absolute; right: 0; top: 38px; width: 380px; max-height: 420px; overflow-y: auto;
  background: var(--paper); border: var(--hair) solid var(--ink); border-radius: 0;
  box-shadow: 0 8px 24px rgba(0, 26, 32, 0.14); padding: 4px; z-index: 100;
}
.search-item { display: block; padding: 8px 10px; text-decoration: none; color: var(--ink); border-bottom: var(--hair) solid var(--rule); }
.search-item:last-child { border-bottom: none; }
.search-item:hover { background: var(--mist); }
.search-item-title { font-weight: 600; font-size: 15px; color: var(--ink); }
.search-item-snip { font-size: 13px; color: var(--slate); margin-top: 2px; }

/* Layout */
.layout { display: flex; min-height: calc(100vh - 56px); max-width: 100%; }
.sidebar {
  width: 304px; flex-shrink: 0; background: var(--mist);
  border-right: var(--hair) solid var(--rule);
  position: sticky; top: 56px; height: calc(100vh - 56px); overflow-y: auto;
  transition: margin-left 0.2s ease;
}
.sidebar.collapsed { margin-left: -304px; }
.sidebar-inner { padding: 16px 14px 44px; }
.nav-part { margin-top: 18px; }
.nav-part-title { font-size: 15px; color: var(--slate); padding: 0 8px 4px; line-height: 1.3; margin-bottom: 4px; }
.sidebar ul { list-style: none; margin: 0; padding: 0; }
.nav-link {
  display: block; padding: 4px 8px 4px 10px; border-radius: 0; text-decoration: none;
  color: var(--ink); font-size: 14.5px; line-height: 1.38;
}
.nav-link:hover { background: var(--paper); }
.nav-link.active { background: var(--paper); color: var(--ink); font-weight: 600; box-shadow: inset var(--firm) 0 0 var(--ink); }
.nav-link.active .ch-num { color: var(--ink); }
.nav-link.nav-prob { font-size: 14px; color: var(--slate); }
.nav-link.nav-prob.active { color: var(--ink); }
.prob-tag {
  display: inline-block; font-size: 13px; line-height: 1.25;
  padding: 0 4px; border-radius: 0; margin-right: 4px;
  background: var(--yellow); color: #001A20;
}
.ch-num { font-variant-numeric: tabular-nums; font-size: 14px; color: var(--slate); margin-right: 3px; }

/* Main content: a flush-left grid. A margin column for hung labels opens when the column has room
   (a container query, so it answers to the text column, not to the window). */
.content { flex: 1; min-width: 0; max-width: 100%; padding: 36px 28px 64px; container-type: inline-size; }
.prose { max-width: var(--text-col); margin: 0 auto; min-width: 0; }
.page-kicker { font-size: 16px; color: var(--green); line-height: 1.35; margin-bottom: 2px; }
.read-meta { font-size: 15px; font-style: italic; color: var(--slate); margin-bottom: 14px; line-height: 1.4; }

h1 { font-weight: 400; font-size: 2.5rem; line-height: 1.12; margin: 0 0 10px; letter-spacing: -0.015em; color: var(--ink); }
h2 { font-weight: 400; font-size: 1.5rem; line-height: 1.25; margin: calc(2 * var(--m)) 0 calc(0.5 * var(--m)); color: var(--ink); }
h3 { font-weight: 600; font-size: 1.125rem; line-height: 1.4; margin: var(--m) 0 calc(0.5 * var(--m)); color: var(--ink); }
h4 { font-weight: 600; font-size: 1.125rem; font-style: italic; margin: var(--m) 0 calc(0.25 * var(--m)); color: var(--ink); }
h5 { font-size: 1.05rem; margin: var(--m) 0 calc(0.25 * var(--m)); color: var(--slate); }
a { color: var(--ink); text-decoration-thickness: 1px; text-underline-offset: 3px; }
a:hover { text-decoration-thickness: 2px; }
hr { border: none; border-top: var(--hair) solid var(--rule); margin: calc(1.5 * var(--m)) 0; }
p, li { overflow-wrap: break-word; }

/* ---------- THE CHAPTER OPENING AND ITS DIAL (the one curve in the book) ---------- */
.ch-open {
  display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 16px;
  margin-bottom: var(--m);
}
.ch-open > * { grid-column: 1 / -1; }
.ch-open > .page-kicker, .ch-open > .read-meta { grid-column: 1; }
.ch-open > .read-meta { margin-bottom: 0; }
.ch-open > h1, .page-kicker + h1, .read-meta + h1 { margin-top: 14px; }
.ch-open > h3 { font-weight: 400; font-size: 1.125rem; color: var(--slate); margin: 0 0 4px; }
.ch-open > .badge-bar { margin: 14px 0 0; }
.dial { grid-column: 2; grid-row: 1 / span 2; width: 124px; align-self: start; color: var(--ink); }
.dial-svg { display: block; width: 100%; height: auto; overflow: visible; }
.dial-svg line, .dial-svg path, .dial-svg circle { vector-effect: non-scaling-stroke; fill: none; }
.d-ground { stroke: var(--rule); stroke-width: 1; }
.d-arc { stroke: var(--slate); stroke-width: 0.75; }
.d-tick { stroke: currentColor; stroke-width: 1; }
.d-tick-part { stroke-width: 1.25; }
.d-rod { stroke: currentColor; stroke-width: var(--firm); stroke-linecap: square; }
.dial-svg .d-foot { fill: currentColor; }
.d-shadow { stroke: var(--green); stroke-width: 2; stroke-linecap: butt; }
.dial-svg .d-band { fill: var(--yellow); stroke: currentColor; stroke-width: 0.75; }
.d-part, .d-ch { paint-order: stroke; stroke: var(--paper); stroke-width: 4px; stroke-linejoin: round; }
.d-part { fill: var(--slate); font-family: var(--font-serif); font-size: 12px; letter-spacing: 0.02em; }
.d-part-cur { fill: var(--green); font-size: 15px; font-weight: 600; }
.d-ch { fill: var(--green); font-family: var(--font-serif); font-size: 15px; font-weight: 600; font-variant-numeric: lining-nums; }

/* Status badges: the fill and the word travel together; no slab of letterspaced capitals.
   Each row labels the theorem, table or paragraph right below it, so it sits close to that block. */
.badge-bar { display: flex; flex-wrap: wrap; gap: 6px 8px; margin: 26px 0 8px; }
.badge-bar + :is(p, .theorem-box, .table-wrap) { margin-top: 0; }
.badge {
  display: inline-block; font-size: 16px; line-height: 1.3;
  padding: 1px 8px 2px; border-radius: 0; white-space: nowrap;
}
.badge-proved  { background: var(--petrol-1); color: #FFFFFF; }
.badge-checked { background: var(--petrol-2); color: #FFFFFF; }
.badge-open    { background: var(--yellow); color: #001A20; }
.badge-refuted { background: var(--red-orange-fill); color: #FFFFFF; }
.badge-theirs  { background: var(--paper); color: var(--violet); box-shadow: inset 0 0 0 var(--hair) var(--violet); }
/* Not a status: counts, scope and notes wear a neutral label, never a ladder fill */
.badge-note    { background: var(--mist); color: var(--slate); }

.table-wrap, .math-block, .math-display, .katex-display, pre, .code-wrap { position: relative; }
.theorem-box {
  scroll-margin-top: 76px;
  background: transparent; border: 0; border-top: var(--firm) solid var(--ink); border-radius: 0;
  padding: 12px 0 2px; margin: calc(1.5 * var(--m)) 0; min-width: 0; max-width: 100%;
}
.theorem-box > p:first-child { margin-top: 0; }
.thm-no { font-weight: 600; }
.sidebar-note {
  background: var(--mist); border: 0; border-radius: 0;
  padding: 12px 20px; margin: var(--m) 0; font-size: 16.5px;
}
.callout {
  margin: var(--m) 0; padding: 2px 0 2px 18px; border-left: var(--hair) solid var(--ink);
  background: transparent; border-radius: 0;
}
.example-box {
  margin: var(--m) 0; padding: 12px 20px; border: 0;
  background: var(--example-bg); color: var(--ink); border-radius: 0;
}
.example-box > p:first-child > strong:first-child { color: var(--ink); }
.warning-box {
  margin: var(--m) 0; padding: 12px 20px; border: 0; border-top: var(--hair) solid var(--warning);
  background: var(--warning-bg); color: var(--ink); border-radius: 0;
}
.warning-box > p:first-child > strong:first-child { color: var(--warning); }
.example-box > p, .warning-box > p, .sidebar-note > p { margin: 0.4em 0; }

/* Practice problems: no box, no slab. A hairline over the problem, the head on the yellow tint. */
.problem-card {
  margin: calc(2 * var(--m)) 0; border: 0; border-top: var(--hair) solid var(--ink); border-radius: 0;
  background: transparent; min-width: 0; max-width: 100%;
}
.problem-head { background: var(--example-bg); color: var(--ink); padding: 12px 20px 14px; border: 0; }
.problem-meta { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 14px; margin-bottom: 2px; }
.problem-id { font-size: 16px; color: var(--ink); background: none; padding: 0; border-radius: 0; font-weight: 600; }
.problem-diff { font-size: 16px; color: var(--ink); }
.problem-title { margin: 2px 0 0; font-size: 1.5rem; font-weight: 400; color: var(--ink); line-height: 1.25; }
.problem-head code { background: rgba(0, 26, 32, 0.08); color: var(--ink); }
[data-theme="dark"] .problem-head code { background: rgba(233, 242, 243, 0.10); }
.problem-body { padding: 18px 0 0; min-width: 0; max-width: 100%; }
.problem-body > :first-child { margin-top: 0; }
.problem-body > :last-child { margin-bottom: 0; }

/* Proof and solution drawers: a hairline above and below, the label in the label style */
.proof-drawer, .solution-drawer {
  margin: var(--m) 0 4px; border: 0; border-top: var(--hair) solid var(--rule); border-bottom: var(--hair) solid var(--rule);
  border-radius: 0; background: transparent; min-width: 0; max-width: 100%;
}
.proof-drawer summary, .solution-drawer summary {
  padding: 8px 0; cursor: pointer; font-size: 17px; color: var(--ink); background: transparent; list-style: none;
}
.proof-drawer summary::-webkit-details-marker,
.solution-drawer summary::-webkit-details-marker { display: none; }
.proof-drawer summary::before, .solution-drawer summary::before {
  content: "▸"; display: inline-block; width: 1.1em; font-variant-caps: normal; color: var(--slate);
}
.proof-drawer[open] summary::before, .solution-drawer[open] summary::before { content: "▾"; }
.proof-body, .solution-body {
  padding: 4px 0 14px 1.1em; border: 0; font-size: 17px; min-width: 0; max-width: 100%;
}
.solution-body > :first-child, .proof-body > :first-child { margin-top: 0; }

/* Tables */
.table-wrap { overflow-x: auto; margin: var(--m) 0; -webkit-overflow-scrolling: touch; max-width: 100%; }
table { width: 100%; border-collapse: collapse; font-size: 15.5px; background: transparent; }
th, td { padding: 7px 10px 7px 0; border-bottom: var(--hair) solid var(--rule); vertical-align: top; text-align: left; }
thead th { background: transparent; font-size: 16px; color: var(--slate); border-bottom: var(--hair) solid var(--ink); }
tbody tr:hover { background: var(--mist); }

.column-label { display: none; }
.table-choice {
  color: var(--green); background: var(--paper); border: 1px solid var(--rule);
  font: inherit; font-size: .94rem; padding: 6px 10px; margin: 0; cursor: pointer;
}
.table-choice:hover, .table-choice:focus-visible { border-color: var(--green); }
.table-choice:not([hidden]) + .table-wrap { margin-top: 8px; }
@media screen {
  .prose .table-wrap .tight-table :is(th, td) {
    font-size: .9rem; padding-right: 4px; line-height: 1.4;
  }
  .row-view, .row-view tbody, .row-view tr { display: block; width: 100%; }
  .row-view thead { position: absolute; width: 1px; height: 1px; clip-path: inset(50%); overflow: hidden; }
  .row-view tr { border-top: 1px solid var(--ink); }
  .row-view tr + tr { margin-top: 14px; }
  .prose .table-wrap table.row-view td {
    display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); align-items: center; gap: 12px;
    text-align: left !important; padding: 6px 8px; font-size: .955rem; overflow-wrap: anywhere;
  }
  .row-view td:first-child { background: var(--mist); font-weight: 600; }
  .row-view .column-label { display: block; color: var(--slate); font-size: .9rem; font-weight: 400; }
  .row-view .column-label:empty { display: none; }
  .row-view .column-label:empty + .column-value { grid-column: 1 / -1; }
}
@media print { .table-choice { display: none; } }

/* Code */
.code-wrap { margin: var(--m) 0; border: 0; border-radius: 0; overflow: hidden; background: var(--code-bg); max-width: 100%; }
.code-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 4px 14px; background: transparent; border-bottom: var(--hair) solid var(--rule);
  font-size: 14px; color: var(--slate);
}
.copy-btn {
  background: transparent; color: var(--ink); border: var(--hair) solid var(--rule);
  border-radius: 0; padding: 0 8px; font-family: var(--font-serif); font-size: 14px; cursor: pointer;
}
.copy-btn:hover { border-color: var(--ink); }
pre { margin: 0; padding: 14px 16px; overflow-x: auto; font-family: var(--font-mono); font-size: 13.5px; line-height: 1.52; }
code { font-family: var(--font-mono); font-size: 0.82em; background: var(--code-bg); padding: 1px 4px; border-radius: 0; }
pre code { background: transparent; padding: 0; font-size: inherit; }

/* Mathematics: overflow rules kept exactly */
.math-block, .math-display {
  display: block; max-width: 100%; overflow-x: auto; overflow-y: hidden;
  -webkit-overflow-scrolling: touch; padding: 6px 2px; text-align: center;
}
.katex-display {
  display: block !important; max-width: 100% !important; overflow-x: auto; overflow-y: hidden;
  -webkit-overflow-scrolling: touch; margin: 0.7em 0 !important; padding: 4px 2px;
}
/* KaTeX groups terms into unbreakable bases at permitted line breaks.
   Balance whole bases when a formula runs past the measure. */
.prose .katex-display > .katex { max-width: none; white-space: normal; text-wrap: balance; }
.katex-display .base { margin-block: .13em; }
.prose .katex-display { margin: .36em 0 !important; }
.math-inline { overflow-wrap: normal; }

.track-tag { font-size: 16px; color: var(--slate); }

/* Navigation belongs to the page margin and never obscures the calculation. */
.prose :is(h2, h3, h4, h5, .code-wrap)[id] { scroll-margin-top: 76px; }
.part-intro { margin-top: 12px; font-style: italic; }
.part-intro p { margin: 0; }
.figure-parts { display: flex; align-items: baseline; gap: 6px 26px; flex-wrap: wrap; }
.figure-parts a, .outline a { color: var(--green); font-size: 1.02rem; }
.figure-index ul, .outline ol { padding: 0; list-style: none; margin: 0; }
.figure-index li { border-bottom: var(--hair) solid var(--rule); margin: 0; }
.figure-index a {
  display: grid; grid-template-columns: 76px 1fr; align-items: center; gap: 28px;
  padding: 13px 0; text-decoration: none; font-size: 1.13rem; line-height: 1.3;
}
.figure-index svg { color: var(--green); width: 100%; }
.figure-index .track-tag { display: block; color: var(--green); margin-bottom: 2px; }
.figure-index a:hover, .figure-index a:focus-visible { background: var(--mist); }
.figure-index a:hover > span, .figure-index a:focus-visible > span { text-decoration: underline; }
.outline { border-top: var(--hair) solid var(--rule); line-height: 1.36; }
.outline summary { font-size: 1rem; font-weight: 600; cursor: pointer; padding: 10px 0; }
.outline summary:hover { color: var(--green); }
.outline nav { padding: 0 0 12px 18px; }
.outline li { margin: 0; }
.outline a { display: block; padding-block: 4px; text-decoration: none; }
.outline a:hover, .outline a:focus-visible { text-decoration: underline; }
.outline li.sub { padding-left: 1em; }
.outline .sub a { color: var(--ink); font-size: .95rem; }
.outline .outline-figures { margin: 0 0 6px; border-bottom: var(--hair) solid var(--rule); padding: 0 0 8px; }
.outline-figures a { display: grid; grid-template-columns: 2.4em 1fr; }
.outline-figures b { font-variant-numeric: lining-nums tabular-nums; margin-right: .4em; }
@media (max-width: 600px) {
  .figure-parts { gap: 6px 16px; }
  .figure-index a { grid-template-columns: 64px 1fr; gap: 16px; font-size: 1.05rem; }
}
@media print {
  .outline, .figure-parts { display: none !important; }
  .figure-index li { break-inside: avoid; }
}

@media (max-width: 428px) {
  .brand-text { position: absolute; clip-path: inset(50%); width: 1px; height: 1px; }
  .topbar-right { flex: 1 1 auto; }
  .topbar-left { flex: 0 0 auto; }
  .topbar .search-box { flex: 1; min-width: 0; }
  #search-input, #search-input:focus { width: 100%; }
}
table code { overflow-wrap: anywhere; }
.prose .table-wrap thead th { font-variant-caps: normal; letter-spacing: 0; font-weight: 600; font-size: .95rem; }
@media (max-width: 540px) {
  .table-wrap :is(th, td) { padding-right: 6px; }
}
@media print {
  .table-wrap { overflow: visible; }
}

/* Pager and footer */
.pager {
  max-width: var(--text-col); margin: calc(2 * var(--m)) auto 0; padding-top: 14px;
  border-top: var(--hair) solid var(--rule); display: grid; grid-template-columns: 1fr 1fr; gap: 20px;
}
.pager-card {
  display: flex; flex-direction: column; padding: 4px 0; border-radius: 0; border: 0;
  background: transparent; text-decoration: none; color: var(--ink);
}
.pager-card:hover .pager-title { text-decoration: underline; text-underline-offset: 3px; }
.pager-card.next { text-align: right; }
.pager-dir { font-size: 16px; color: var(--slate); }
.pager-title { font-size: 16.5px; font-weight: 600; color: var(--ink); margin-top: 1px; }
.site-footer {
  max-width: var(--text-col); margin: var(--m) auto 0; padding-top: 14px; border-top: var(--hair) solid var(--rule);
  font-size: 14px; color: var(--slate); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
}

/* ---------- THE MARGIN COLUMN: opens only when the text column truly has room ---------- */
@container (min-width: 840px) {
  .prose, .pager, .site-footer {
    max-width: calc(var(--margin-col) + var(--gap-col) + var(--text-col));
    padding-left: calc(var(--margin-col) + var(--gap-col));
    margin-left: 0; margin-right: auto;
  }
  .ch-open {
    grid-template-columns: var(--margin-col) minmax(0, 1fr); column-gap: var(--gap-col);
    margin-left: calc(-1 * (var(--margin-col) + var(--gap-col)));
  }
  .ch-open > * { grid-column: 2; }
  .ch-open > .page-kicker, .ch-open > .read-meta { grid-column: 2; }
  /* the dial hangs in the margin; its rod stands one gap from the text's left edge, its foot level with the title */
  .dial { grid-column: 1; grid-row: 1 / span 3; width: var(--margin-col); align-self: end; margin-bottom: 6px; }

  .theorem-box, .problem-card { position: relative; }
  .problem-meta {
    position: absolute; left: calc(-1 * (var(--margin-col) + var(--gap-col))); width: var(--margin-col);
    text-align: right;
  }
  .problem-meta { top: 12px; flex-direction: column; align-items: flex-end; gap: 0; }
  .thm-no {
    position: absolute; left: calc(-1 * (var(--margin-col) + var(--gap-col))); width: var(--margin-col);
    text-align: right; font-variant-caps: all-small-caps; letter-spacing: 0.06em; font-size: 1.15em;
  }
  .problem-card { border-top: 0; }
  .problem-head { padding-top: 12px; }
}

@media (max-width: 920px) {
  .sidebar { position: fixed; left: 0; top: 56px; z-index: 45; margin-left: -304px; box-shadow: 4px 0 20px rgba(0, 26, 32, 0.18); }
  .sidebar:not(.open) { visibility: hidden; box-shadow: none; }
  .sidebar.open { margin-left: 0; }
  .sidebar.collapsed { margin-left: -304px; }
  #search-input { width: 148px; }
  .content { padding: 22px 16px 48px; }
}

@media (max-width: 600px) {
  [data-font="serif"] body { font-size: 16.5px; }
  .topbar { height: 52px; padding: 0 10px; gap: 6px; }
  .sidebar { top: 52px; height: calc(100vh - 52px); }
  .brand { font-size: 15px; gap: 6px; }
  .brand-ed { display: none; }
  .icon-btn { padding: 3px 7px; height: 30px; font-size: 12.5px; }
  #search-input { width: 102px; height: 30px; font-size: 13px; padding: 3px 7px; }
  #search-input:focus { width: 148px; }
  .search-results { position: fixed; left: 10px; right: 10px; top: 56px; width: auto; }
  .content { padding: 18px 14px 44px; }
  h1 { font-size: 1.9rem; }
  h2 { font-size: 1.35rem; }
  .ch-open { column-gap: 12px; }
  .dial { width: 112px; }
  .d-part { display: none; }
  .d-part.d-part-cur { display: inline; font-size: 21px; }
  .d-ch { font-size: 26px; }
  .sidebar-note, .example-box, .warning-box { padding-left: 14px; padding-right: 14px; }
  .problem-head { padding: 10px 14px 12px; }
  .problem-title { font-size: 1.3rem; }
  .pager { grid-template-columns: 1fr; gap: 8px; }
  .pager-card.next { text-align: left; }
  .katex-display { font-size: 0.90em; }
  .katex { font-size: 1.02em; }
}

@media print {
  .topbar, .sidebar, .pager, .copy-btn { display: none !important; }
  .content { padding: 0; container-type: normal; }
  .prose { max-width: 100%; padding-left: 0; }
  h2, h3, h4, summary, .problem-head, .code-head { break-after: avoid; }
  tr, .math-block, .math-display { break-inside: avoid; }
  .ch-open { break-inside: avoid; }
  .dial { width: 1.25in; }
  .d-shadow { stroke: #001A20; }
  .d-ch { fill: #001A20; }
  .dial-svg .d-band { fill: #E2B500; stroke: #001A20; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
}
"""

BOOK_JS = """// Hidden Information · Gnomon Static Book UX (KaTeX, Theme/Font, Sidebar, Client Search, Copy Code)
(function () {
  const htmlEl = document.documentElement;
  // Private browsing and a downloaded reader may have no storage at all.
  const prefs = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, val) { try { localStorage.setItem(key, val); } catch {} }
  };
  const savedTheme = prefs.get("hi-theme");
  const savedFont = prefs.get("hi-font");
  if (savedTheme) htmlEl.setAttribute("data-theme", savedTheme);
  if (savedFont) htmlEl.setAttribute("data-font", savedFont);

  document.addEventListener("DOMContentLoaded", function () {
    // Old bookmarks may now belong to a different volume. The offline
    // reader handles these anchors in its iframe navigation instead.
    function followBookmark() {
      const a = document.getElementById(location.hash.slice(1));
      if (a?.matches("a.moved-heading") && location.protocol !== "about:") {
        location.replace(a.href);
      }
    }
    window.addEventListener("hashchange", followBookmark);
    followBookmark();
    // The Markdown parser has already located every equation. Scanning the
    // entire page again would turn currency and code samples into math.
    if (window.katex) {
      for (const node of document.querySelectorAll(".math-inline, .math-block, .math-display")) {
        const displayMode = !node.classList.contains("math-inline");
        const n = displayMode ? 2 : 1;
        // A closing comma or period belongs on the same line as the last
        // term. TeX can keep them together when the inline formula wraps.
        let tex = node.textContent.slice(n, -n);
        const after = node.nextSibling;
        if (!displayMode && after?.nodeType === Node.TEXT_NODE) {
          const punctuation = after.data.match(/^[.,;:?!]+(?=\\s|$)/);
          if (punctuation) {
            tex += "\\\\text{" + punctuation[0] + "}";
            after.deleteData(0, punctuation[0].length);
          }
        }
        katex.render(tex, node, {
          displayMode, throwOnError: false, strict: false
        });
      }
    }

    // 2. Theme & Font toggles
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        htmlEl.setAttribute("data-theme", nxt);
        prefs.set("hi-theme", nxt);
      });
    }
    const fontBtn = document.getElementById("font-toggle");
    if (fontBtn) {
      fontBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-font") === "sans" ? "serif" : "sans";
        htmlEl.setAttribute("data-font", nxt);
        prefs.set("hi-font", nxt);
      });
    }

    // If a comparison is wider than the text column, offer both ways to
    // read it. One row at a time is the default only when columns won't fit.
    const wrappers = [...document.querySelectorAll(".table-wrap")];
    const prepared = new WeakMap();
    function sizeTable(wrap, force) {
      const width = wrap.clientWidth;
      if (!width) return;
      const table = wrap.querySelector("table");
      let state = prepared.get(wrap);
      if (!force && state?.width === width) return;
      table.classList.remove("row-view", "tight-table");
      if (table.scrollWidth > width + 1) table.classList.add("tight-table");
      const needsRows = table.scrollWidth > width + 1;
      if (!state && !needsRows) return;
      if (!state) {
        const th = [...table.tHead.rows[0].cells];
        for (const row of table.tBodies[0].rows) {
          for (const cell of row.cells) {
            const key = document.createElement("span");
            key.className = "column-label";
            key.setAttribute("aria-hidden", "true");
            key.innerHTML = th[cell.cellIndex].innerHTML;
            const val = document.createElement("span");
            val.className = "column-value";
            val.append(...cell.childNodes);
            cell.replaceChildren(key, val);
          }
        }
        const choice = document.createElement("button");
        choice.type = "button";
        choice.className = "table-choice";
        // Keep the toggle outside the scrollable element so it cannot be lost.
        wrap.before(choice);
        state = { row: true, choice, width };
        prepared.set(wrap, state);
        choice.addEventListener("click", () => {
          state.row = !state.row;
          wrap.scrollLeft = 0;
          sizeTable(wrap, true);
        });
      }
      state.width = width;
      state.choice.hidden = !needsRows;
      table.classList.toggle("row-view", needsRows && state.row);
      state.choice.textContent = state.row ? "Compare columns" : "Read one row at a time";
      if (needsRows && !state.row) wrap.tabIndex = 0;
      else wrap.removeAttribute("tabindex");
    }
    function reflow() { for (const wrap of wrappers) sizeTable(wrap, true); }
    if (wrappers.length && window.ResizeObserver) {
      const sizing = new ResizeObserver(changes => {
        for (const change of changes) sizeTable(change.target, false);
      });
      for (const wrap of wrappers) sizing.observe(wrap);
      document.fonts.ready.then(reflow);
      document.fonts.addEventListener("loadingdone", reflow);
      document.getElementById("font-toggle")?.addEventListener("click", () => requestAnimationFrame(reflow));
    }

    // 3. Sidebar toggle (and auto-close on outside click on mobile)
    const menuBtn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    if (menuBtn && sidebar && menuBtn.tagName === "BUTTON") {
      menuBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        if (window.innerWidth <= 920) {
          sidebar.classList.toggle("open");
        } else {
          sidebar.classList.toggle("collapsed");
        }
      });
      document.addEventListener("click", function (ev) {
        if (window.innerWidth <= 920 && sidebar.classList.contains("open") && !sidebar.contains(ev.target)) {
          sidebar.classList.remove("open");
        }
      });
    }

    // 4. Instant client-side search
    const searchInput = document.getElementById("search-input");
    const searchBox = document.getElementById("search-results");
    let indexCache = null;

    async function loadIndex() {
      if (indexCache) return indexCache;
      if (window.localBookIndex) return window.localBookIndex;
      if (location.protocol === "file:") {
        return new Promise(resolve => {
          const script = document.createElement("script");
          script.src = "assets/local-index.js";
          script.onload = () => { indexCache = window.localBookIndex; resolve(indexCache); };
          script.onerror = () => resolve([]);
          document.head.appendChild(script);
        });
      }
      try {
        const resp = await fetch("search-index.json");
        indexCache = await resp.json();
      } catch (e) {
        indexCache = [];
      }
      return indexCache;
    }

    if (searchInput && searchBox) {
      searchInput.addEventListener("keydown", ev => {
        if (!searchBox.hidden && (ev.key === "Enter" || ev.key === "ArrowDown")) {
          const hit = searchBox.querySelector(".search-item[href]");
          if (hit) {
            ev.preventDefault();
            if (ev.key === "Enter") hit.click();
            else hit.focus();
          }
        }
      });
      searchBox.addEventListener("click", ev => {
        if (ev.target.closest("a")) searchBox.hidden = true;
      });
      searchInput.addEventListener("input", async function () {
        const q = searchInput.value.trim().toLowerCase();
        if (q.length < 2) {
          searchBox.hidden = true;
          searchBox.innerHTML = "";
          return;
        }
        const docs = await loadIndex();
        if (searchInput.value.trim().toLowerCase() !== q) return;
        const terms = q.split(/\\s+/).filter(Boolean);
        const hits = [];
        for (const d of docs) {
          const hay = ([d.title, d.subtitle, d.text, ...(d.aliases || [])].join(" ")).toLowerCase();
          if (terms.every(t => hay.includes(t))) {
            const pos = d.text.toLowerCase().indexOf(terms[0]);
            const start = Math.max(0, pos - 45);
            const snip = (start > 0 ? "…" : "") + d.text.slice(start, start + 130) + "…";
            const title = d.title.toLowerCase();
            const alias = (d.aliases || []).some(name => name.toLowerCase() === q);
            const priority = title.startsWith(q + " ·") || alias ? 2 : title.includes(q) ? 1 : 0;
            hits.push({ d, snip, priority });
          }
        }
        hits.sort((a,b) => b.priority - a.priority);
        if (hits.length === 0) {
          searchBox.innerHTML = '<div class="search-item"><span class="search-item-snip">No matching sections found.</span></div>';
        } else {
          searchBox.replaceChildren(...hits.slice(0, 10).map(h => {
            const a = document.createElement("a");
            a.href = h.d.slug;
            a.className = "search-item";
            for (const [cls,value] of [["title",h.d.title],["snip",h.snip]]) {
              const el = document.createElement("div");
              el.className = "search-item-" + cls;
              el.textContent = value;
              a.append(el);
            }
            return a;
          }));
        }
        searchBox.hidden = false;
      });

      document.addEventListener("click", function (ev) {
        if (!searchBox.contains(ev.target) && ev.target !== searchInput) {
          searchBox.hidden = true;
        }
      });

      document.addEventListener("keydown", function (ev) {
        if (ev.key === "/" && document.activeElement !== searchInput && document.activeElement.tagName !== "INPUT") {
          ev.preventDefault();
          searchInput.focus();
        } else if (ev.key === "Escape") {
          searchBox.hidden = true;
          searchInput.blur();
        }
      });
    }
  });

  // Include proof and solution text in print, leaving raw data collapsed.
  let drawers = [];
  window.addEventListener("beforeprint", () => {
    drawers = [...document.querySelectorAll(".proof-drawer:not([open]), .solution-drawer:not([open])")];
    for (const node of drawers) node.open = true;
  });
  window.addEventListener("afterprint", () => {
    for (const node of drawers) node.open = false;
    drawers = [];
  });

  window.copyCode = function (btn) {
    const code = btn.closest(".code-wrap").querySelector("code").innerText;
    navigator.clipboard.writeText(code).then(function () {
      const old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function () { btn.innerText = old; }, 1400);
    });
  };
})();
"""

BIBTEX = """@book{localsymmetry2026hiddeninfo,
  title     = {Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See},
  author    = {{LocalSymmetry / Gnomon Research Series}},
  edition   = {2nd, revision 2.2.0},
  year      = {2026},
  month     = {December},
  url       = {https://localsymmetry.github.io/hidden-information-book/}
}"""

CITATION_CFF = """cff-version: 1.2.0
message: "If you cite this open-web book or its accompanying laboratories, please use the metadata below."
title: "Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See"
authors:
  - name: "LocalSymmetry / Gnomon Research Series"
version: "2.2.0"
date-released: "2026-12-22"
url: "https://localsymmetry.github.io/hidden-information-book/"
keywords:
  - hidden information
  - neural network activations
  - quantization
  - attention sinks
  - looped transformers
  - kv cache compression
  - data modeling
"""

def main() -> None:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "scripts" / "vendor", ASSETS_DIR / "vendor", dirs_exist_ok=True)
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8", newline="\n")
    (ASSETS_DIR / "style.css").write_text(STYLE_CSS, encoding="utf-8", newline="\n")
    (ASSETS_DIR / "book.js").write_text(BOOK_JS, encoding="utf-8", newline="\n")
    for filename in ("companion.css", "preface.css", "preface.js", "figures.css", "figures.js", "visual_tables.css", "visual_tables.js", "loop_figures.css", "loop_figures.js", "labs.css", "guides.css", "guides.js"):
        shutil.copyfile(ROOT / "scripts" / filename, ASSETS_DIR / filename)
    lab_dir = SITE_DIR / "labs"
    lab_dir.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "labs" / "atlas" / "index.html", SITE_DIR / editions.ATLAS)
    shutil.copyfile(ROOT / "labs" / "recordings" / "loop-returns.html", lab_dir / "loop-returns.html")
    shutil.copyfile(ROOT / "labs" / "recordings" / "feature-role.html", lab_dir / "feature-role.html")
    shutil.copyfile(ROOT / "labs" / "decoder_bridge" / "decoder-bridge.html", lab_dir / "decoder-bridge.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "one-division.html", lab_dir / "one-division.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "head-gain.html", lab_dir / "head-gain.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "composition.html", lab_dir / "composition.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "selectivity.html", lab_dir / "selectivity.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "overlap.html", lab_dir / "overlap.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "cells.html", lab_dir / "cells.html")
    shutil.copyfile(ROOT / "labs" / "boundary" / "probes.html", lab_dir / "probes.html")
    subprocess.run(
        [sys.executable, "render.py", "--output", str(lab_dir / "two-boxes.html")],
        cwd=ROOT / "labs" / "boundary", check=True,
    )
    (ROOT / "CITATION.cff").write_text(CITATION_CFF, encoding="utf-8", newline="\n")

    chapters, problem_sets = parse_all_parts()
    guides = load_guides(BOOK_DIR / "guides", chapters)
    search_docs: list[dict] = []

    # Build linear reading sequence across all chapters + Part I–VI Practice Problems
    prob_by_part = {ps["part_idx"]: ps for ps in problem_sets}
    linear_seq: list[tuple[str, str]] = [("index.html", "Preface and reading tracks")]
    for pidx, _, _, _ in PART_FILES:
        for ch in [c for c in chapters if c["part_idx"] == pidx]:
            linear_seq.append((ch["slug"], f"Chapter {ch['num']} · {ch['title']}"))
        ps = prob_by_part[pidx]
        linear_seq.append((ps["slug"], ps["title"]))
    linear_seq.extend([
        ("appendix.html", "Appendix · Tools and notation"),
        ("sources.html", "Sources and contributions"),
        ("theorems.html", "Theorems and proof checks"),
        ("negative-results.html", "Failed predictions and counterexamples"),
        ("evidence.html", "Experiments and measurements"),
    ])
    seq_pos = {slug: i for i, (slug, _) in enumerate(linear_seq)}

    def prev_next(slug: str) -> tuple[tuple[str, str] | None, tuple[str, str] | None]:
        idx = seq_pos[slug]
        pv = linear_seq[idx - 1] if idx > 0 else None
        nx = linear_seq[idx + 1] if idx + 1 < len(linear_seq) else ("index.html", "Back to the preface")
        return pv, nx

    # Use the manuscript for the opening, the examples and all four routes.
    preface_raw = (BOOK_DIR / "00_PREFACE_AND_TOC.md").read_text(encoding="utf-8")
    preface_part = preface_raw.split("## Table of Contents")[0].strip()
    title, subtitle = preface_part.splitlines()[:2]
    # Keep the section titles editable in Markdown. Older bookmarks for
    # the preface and the reading tracks still need stable destinations.
    intro = preface_part.split("## Preface\n", 1)[1].strip()
    opening, routes, how, example, questions = re.split(r"^## ", intro, flags=re.M)
    why_title, why = opening.removeprefix("### ").split("\n", 1)
    tracks_title, tracks = routes.split("\n", 1)
    gauge_title, problem = example.split("\n", 1)
    leading = md_to_html(why.strip())
    tracks_html = reading_tracks(tracks.strip(), _table_cells, _inline_md, md_to_html)
    how_html = md_to_html("## " + how)
    gauge_html = river_illustration(problem.strip(), _table_cells, md_to_html)
    practice_html = md_to_html("## " + questions)
    index_body = f"""
    <header class="mast" id="preface" aria-label="Preface">
      <div class="mast-grid">
        <div class="mast-title">
          <p class="page-kicker">{len(chapters)} chapters · {len(editions.studies())} research studies <span>· Second edition</span></p>
          <h1>{html.escape(title.removeprefix("# "))}</h1>
          <p class="mast-lede">{html.escape(subtitle.removeprefix("## "))}</p>
        </div>
        <div class="mast-copy">
          <h2 id="why-this-book-exists"><span id="preface-why-this-book-exists">{html.escape(why_title)}</span></h2>
          {leading}
        </div>
        <figure class="cover-geometry">
          <a href="ch07.html#fig-turn_triangles" aria-label="Turn the axis through the two triangles in Figure 7.4">
            {cover_drawing()}
          </a>
          <figcaption>
            <span>Can a neuron tell these triangles apart?</span>
            <a href="ch08.html#fig-activation_atlas">Compare activations</a>
          </figcaption>
        </figure>
        <nav class="begin" aria-label="Ways into the book">
          <a href="ch01.html">Chapter 1 <span aria-hidden="true">→</span></a>
          <a class="begin-research" href="companion.html">Research companion <span aria-hidden="true">→</span></a>
          <a href="#reading-tracks">Reading guide</a>
          <a href="#river-gauge">River gauge</a>
        </nav>
      </div>
    </header>

{editions.research_entry()}

    <section class="reading-paths" aria-labelledby="reading-tracks">
      <h2 id="reading-tracks"><span id="four-reading-tracks-start-where-your-problem-lives">{html.escape(tracks_title)}</span></h2>
      {tracks_html}
    </section>

    <section class="practice-intro" aria-labelledby="{heading_id(how.splitlines()[0])}">
      {how_html}
      <h2 id="river-gauge">{html.escape(gauge_title)}</h2>
      {gauge_html}
      {practice_html}
    </section>

    <h2 id="interactive-figures">One experiment from each part</h2>
    {roadmap(PART_FIGURES, part_spans(chapters))}
    <p><a href="figures.html">Browse all {len(FIGURES) + len(INTERACTIVE)} figures</a></p>

    <h2 id="recorded-labs">Experiments by chapter</h2>

    <h3><a href="ch14.html#can-we-read-a-decoder-s-intermediate-answer">Chapter 14 · Following a letter</a></h3>
    <p><a href="labs/decoder-bridge.html">Swap an intermediate letter</a> between two problems.
    Then <a href="labs/two-boxes.html">change one fact</a> and check whether the comparison follows.
    <a href="labs/probes.html">Identify two hidden switches</a> or
    <a href="ch14.html#fig-drawers">try the same neuron setting on two different answers</a>.</p>

    <h3><a href="ch15.html#what-does-one-division-buy">Chapter 15 · Editing a memory</a></h3>
    <p><a href="labs/one-division.html">Write a zero into two memories</a> that give the same answer.
    <a href="labs/head-gain.html">Flip a bit and vary the noise</a> in three attention circuits.
    Then <a href="labs/composition.html">move an error through a stack</a> that computes the identity.</p>

    <h3><a href="ch15.html#what-should-a-network-keep">Chapter 15 · Which connections does the task force?</a></h3>
    <p><a href="labs/selectivity.html">Change the noise and find the best tree.</a>
    <a href="labs/overlap.html">Try a third command</a> on two machines that agreed on the first two.
    Then <a href="labs/cells.html">choose a star, a chain or a triangle</a> to answer a question in two reads.</p>

    <h3><a href="ch18.html#what-must-stay-available-until-the-sign-arrives">Chapter 18 · Before the sign arrives</a></h3>
    <p><a href="ch18.html#fig-signs">Borrow the keys, the values or both.</a>
    Which change survives when the decoder must be ready to add or subtract?</p>

    <h3><a href="ch18.html#what-should-we-measure-on-each-pass">Chapter 18 · What survives two resets?</a></h3>
    <p><a href="labs/loop-returns.html">Put both probabilities back on passes two and three.</a>
    Can you tell which answer Ouro will give on pass four? Then
    <a href="ch18.html#fig-signed_writes">read the response of every token</a>.</p>

    <h2 id="cite">Cite This Book</h2>
    <div class="code-wrap">
      <div class="code-head"><span class="code-lang">BibTeX</span><button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button></div>
      <pre><code>{html.escape(BIBTEX)}</code></pre>
    </div>
    """

    pv, nx = prev_next("index.html")
    index_html = render_page(
        title="Home and preface",
        meta_desc="Read the practitioner book or explore the Research companion, a compendium of 14 studies with proofs, experimental controls and research records.",
        active_slug="index.html",
        chapters=chapters,
        problem_sets=problem_sets,
        body_html=index_body,
        prev_link=pv,
        next_link=nx,
    )
    (SITE_DIR / "index.html").write_text(index_html, encoding="utf-8", newline="\n")
    search_docs.append({
        "slug": "index.html",
        "title": "Preface and reading tracks",
        "subtitle": "Four reading tracks for practitioners and a research companion with 14 studies",
        "text": strip_plain_text(preface_part),
    })

    search_docs.extend([
        {"slug": editions.ATLAS, "title": "What survives? A reconstruction atlas",
         "subtitle": "OpenAI mathematics and selected collaborations · 31 December 2026",
         "aliases": ["reconstruction atlas", "atlas", "OpenAI math", "Anthropic", "Golden Library"],
         "text": "Which observations separate two explanations? Browse 821 manuscripts in 386 families, "
                 "arithmetic tensor geometry, the curve series, Jordan and the Golden Library, "
                 "and the limits of formal verification."},
        {"slug": "labs/probes.html", "title": "What does the signal carry?",
         "subtitle": "Chapter 14 · Switchboard lab",
         "text": "Separating questions, copying, address or answer, switchboard, cross-partner transfer, a shared codebook and dormant paths."},
        {"slug": "labs/cells.html", "title": "Which two cells would you read?",
         "subtitle": "Chapter 15 · Memory lab",
         "text": "Read budget, a star, a chain, a triangle, delayed sign, observable updates, cells and storage noise."},
        {"slug": "labs/overlap.html", "title": "Can a task force a residual stream?",
         "subtitle": "Chapter 15 · Shared paths lab",
         "text": "Three commands, overlapping paths, address selection, identity skips, tied updates, attention heads and noise."},
        {"slug": "labs/selectivity.html", "title": "What should a network keep?",
         "subtitle": "Chapter 15 · Architecture lab",
         "text": "Wiring, noise, matched pairs, bilinear trees, sibling test, shared keys and attention log odds."},
        {"slug": "labs/composition.html", "title": "Same blocks, different order",
         "subtitle": "Chapter 15 · Residual network lab",
         "text": "ResNet, composition, shortcuts, sensitivity, training curvature and attention."},
        {"slug": "labs/head-gain.html", "title": "How fragile is one layer?",
         "subtitle": "Chapter 15 · Attention lab",
         "text": "Parity, shared settings, output gain, sensitivity, softmax and a routed binary tree."},
        {"slug": "labs/one-division.html", "title": "What does one division buy?",
         "subtitle": "Chapter 15 · Fourteen-bit lab",
         "text": "Write to two memories. Compare exact linear readout, division and a sampled approximation."},
        {"slug": "labs/decoder-bridge.html", "title": "The letter in the middle",
         "subtitle": "Chapter 14 · Recorded decoder lab",
         "text": "Swap intermediate messages, reverse the lookup order and bound the probability of a correct answer."},
        {"slug": "labs/two-boxes.html", "title": "Can you change one fact?",
         "subtitle": "Chapter 14 · Recorded two-box lab",
         "text": "Two boxes, seven switches. Inspect all 128 edits of the keys and values for each original pair."},
    ])

    figure_page = render_page(
        title="Figures by chapter",
        meta_desc="All the drawings, comparison tables and interactive experiments in chapter order.",
        active_slug="figures.html", chapters=chapters, problem_sets=problem_sets,
        body_html=figure_directory(list(editions.reading_units(chapters))), kicker="Hidden Information · Visual index",
        prev_link=("index.html", "Preface"), next_link=("ch01.html", chapters[0]["title"]),
    )
    (SITE_DIR / "figures.html").write_text(figure_page, encoding="utf-8", newline="\n")
    search_docs.append(dict(slug="figures.html", title="Figures by chapter",
                            subtitle="Visual index", text="Drawings, interactive figures and tables of comparisons"))

    # Lab G moved with its worked example. Keep all nine stable URLs.
    main_letters = iter("ABCDEFHI")

    def label_lab(match):
        letter = next(lab_letters)
        prefix = f'<div id="lab-{letter.lower()}" class="code-wrap"><div class="code-head">'
        return prefix + f'<span class="code-lang">Lab {letter} · Python</span>'

    front = render_page(
        title="Research companion", meta_desc="Fourteen studies in measurement, memory and repeated computation.",
        active_slug=editions.CONTENTS, chapters=chapters, problem_sets=problem_sets,
        body_html=editions.companion_intro(md_to_html), kicker="Hidden Information · Second volume",
        prev_link=("index.html", "Practitioner book"), next_link=("study01.html", "Study 1 · Sensor budgets"),
    )
    (SITE_DIR / editions.CONTENTS).write_text(front, encoding="utf8")
    search_docs.append(dict(slug=editions.CONTENTS, title="Research companion",
                            subtitle="A compendium of 14 studies for researchers",
                            aliases=["compendium", "research compendium", "researcher compendium",
                                     "compendium for researchers", "researchers", "14 studies", "volume II"],
                            text=strip_plain_text(editions.FRONT.read_text(encoding="utf8"))))

    # The two reading orders share one search, glossary and figure directory.
    for ch in editions.reading_units(chapters):
        study = ch.get("study")
        lab_letters = iter("G") if study == 11 else (iter(()) if study else main_letters)
        pv, nx = editions.study_neighbors(study) if study else prev_next(ch["slug"])
        heading = f"Study {study}" if study else f"Chapter {ch['num']}"
        part_banner = ""
        if ch["part_intro"]:
            intro_lines = [l for l in ch["part_intro"].splitlines() if not l.startswith("# ") and l.strip() != "---"]
            if any(l.strip() for l in intro_lines):
                part_banner = f'<aside class="part-intro">{md_to_html(chr(10).join(intro_lines))}</aside>'

        # The opening block (part banner, title, subtitle) goes in the chapter-opening
        # header; the rest of the chapter follows it. The outline also links to the source notes.
        rest_md = ch["body_md"].lstrip()
        rest_md = re.sub(r"^\[Sources and contributions\]\(#sources-and-contributions-for-chapter-\d+\)\s*", "", rest_md)
        rest_html = md_to_html(rest_md)
        rest_html = re.sub('<div class="code-wrap"><div class="code-head">'
                           '<span class="code-lang">Python · Executable NumPy Lab</span>',
                           label_lab, rest_html)
        # A theorem number should take a reader straight to the statement.
        for match in re.finditer(r"^> \*\*Theorem (\d+\.\d+)\b(.*?)\*\*(.*)$", rest_md, re.M):
            number, name, line = match.groups()
            name = re.sub(r"\$[^$]*\$", "", name)
            search_docs.append({
                "slug": ch["slug"] + "#theorem-" + number.replace(".", "-"),
                "title": "Theorem " + number + " · " + strip_plain_text(name.strip(" ·().")),
                "subtitle": ch["title"], "text": strip_plain_text(line)[:360],
            })
        for title in re.findall(r"^#{3,4} (.*)$", rest_md, re.M):
            if title.startswith("Sources and contributions"):
                continue
            slug = heading_id(title)
            search_docs.append({"slug": ch["slug"] + "#" + slug, "title": title,
                                "subtitle": heading, "text": ch["title"]})
        ch_opening = (
            f"<h1>{heading} · {html.escape(ch['title'])}</h1>"
            f"<h3>{_inline_md(ch['subtitle'])}</h3>"
            f"{part_banner}"
        )
        guide = editions.local_guide(guides[ch["num"]], study)
        terms = guide.heading() if guide.terms else ""
        definitions = guide.chapter_glossary(_inline_md, heading) if guide.terms else ""
        ch_html_body = (outline(ch, _inline_md) + terms + editions.bridge(ch)
                        + '<div class="chapter-text">' + rest_html + '</div>' + definitions)
        if study:
            spans = [(ns[0], ns[-1]) for _, _, _, ns in editions.GROUPS]
            romans = [g[1] for g in editions.GROUPS]
            dial = (f'<div class="dial" role="img" aria-label="Study {study} of 14, Part {ch["roman"]}">'
                    + dial_svg(spans, romans, len(editions.studies()), chapter=study) + "</div>")
            kicker = f"Research companion · {ch['roman']} · {ch['group_title']}"
        else:
            dial = dial_html(chapters, chapter=ch["num"])
            kicker = f"{ch['part_num']} · {ch['part_title']}"
        page_html = render_page(
            title=f"{heading} · {ch['title']}",
            meta_desc=f"{ch['title']} · {ch['subtitle']}",
            active_slug=ch["slug"],
            chapters=chapters,
            problem_sets=problem_sets,
            body_html=ch_html_body,
            prev_link=pv,
            next_link=nx,
            kicker=kicker,
            read_min=ch["read_min"],
            dial=dial,
            opening_html=ch_opening,
        )
        (SITE_DIR / ch["slug"]).write_text(page_html, encoding="utf-8", newline="\n")
        # Give matches their own target, even when two figures share a chapter.
        for key, fig in list_figures(ch["body_md"]):
            search_docs.append({
                "slug": f"{ch['slug']}#fig-{key}",
                "title": f"Figure {fig.number} · {fig.question}",
                "subtitle": "Interactive figure" if is_interactive(key) else "Diagram",
                "text": " ".join((fig.setup, fig.takeaway)) if key in FIGURES else fig.example,
                "aliases": [fig.number] + {
                    "activation_atlas": ["activation atlas", "activation table", "what sees what"],
                    "activation_reference": ["geometric table", "blind spots", "activation geometry"],
                    "river_table": ["river gauge", "fibers"],
                }.get(key, []),
            })
        search_docs.append({
            "slug": ch["slug"],
            "title": f"{heading} · {ch['title']}",
            "subtitle": ch["subtitle"],
            "text": strip_plain_text(ch["body_md"]),
        })

    # 3. Build All 6 Part Practice Problems & Worked Solutions Pages
    for ps in problem_sets:
        pv, nx = prev_next(ps["slug"])
        ps_opening = (
            f"<h1>{html.escape(ps['title'])}</h1>"
            f"<h3>{_inline_md(ps['subtitle'])}</h3>"
            f'<div class="badge-bar">'
            f'<span class="badge {NOTE_BADGE}">Four problems · ★ to ★★★★</span>'
            f'</div>'
        )
        ps_body = md_to_html(ps["body_md"])
        page_html = render_page(
            title=ps["title"],
            meta_desc=f"{ps['title']} · {ps['subtitle']}",
            active_slug=ps["slug"],
            chapters=chapters,
            problem_sets=problem_sets,
            body_html=ps_body,
            prev_link=pv,
            next_link=nx,
            kicker=f"{ps['part_num']} · Practice Problem Set",
            read_min=ps["read_min"],
            dial=dial_html(chapters, part=ps["part_idx"] - 1),
            opening_html=ps_opening,
        )
        (SITE_DIR / ps["slug"]).write_text(page_html, encoding="utf-8", newline="\n")
        search_docs.append({
            "slug": ps["slug"],
            "title": ps["title"],
            "subtitle": ps["subtitle"],
            "text": strip_plain_text(ps["body_md"]),
        })

    assert next(lab_letters, None) is None, "Missing Python lab"

    # 4. Build 5 Reference (Appendix, Sources, Theorems, Negative Results, Evidence)
    app_md = (BOOK_DIR / "APPENDIX_TOOLKIT_AND_GLOSSARY.md").read_text(encoding="utf-8")
    thm_md = reference_page("THEOREMS.md")
    neg_md = reference_page("NEGATIVE_RESULTS.md")
    ev_md, ev_manifest = build_evidence_md_and_json()
    (SITE_DIR / "evidence.json").write_text(json.dumps(ev_manifest, indent=2), encoding="utf-8", newline="\n")

    hubs = [
        ("appendix.html", "Appendix · Tools and notation", app_md),
        ("sources.html", "Sources and contributions", (BOOK_DIR / "SOURCES.md").read_text(encoding="utf-8")),
        ("theorems.html", "Theorems and proof checks", thm_md),
        ("negative-results.html", "Failed predictions and counterexamples", neg_md),
        ("evidence.html", "Experiments and measurements", ev_md),
    ]
    for slug, title, md_txt in hubs:
        pv, nx = prev_next(slug)
        pg = render_page(
            title=title,
            meta_desc=title,
            active_slug=slug,
            chapters=chapters,
            problem_sets=problem_sets,
            body_html=md_to_html(md_txt),
            prev_link=pv,
            next_link=nx,
            kicker="Reference",
        )
        (SITE_DIR / slug).write_text(pg, encoding="utf-8", newline="\n")
        search_docs.append({
            "slug": slug,
            "title": title,
            "subtitle": "Reference",
            "text": strip_plain_text(md_txt),
        })

    notes = ROOT / "labs" / "recordings"
    detail = (notes / "Feature-Roles.md").read_text(encoding="utf8")
    lean = (notes / "Lean-scope.md").read_text(encoding="utf8")
    lean = lean.replace("(Role.lean)", "(#lean-source)")
    proof_source = html.escape((notes / "Role.lean").read_text(encoding="utf8"))
    role_page = render_page(title="Feature roles", meta_desc="Five Qwen samples and a finite recovery theorem",
        active_slug="feature-roles.html", chapters=chapters, problem_sets=problem_sets,
        body_html='<nav><a href="study04.html#the-letter-and-its-spelling">Study 4</a> · <a href="labs/feature-role.html">Drawer experiment</a></nav>'
                  + md_to_html(detail) + md_to_html(lean.replace("# A Lean check", "## A Lean check", 1))
                  + f'<details id="lean-source"><summary>Read the Lean source</summary><pre><code>{proof_source}</code></pre></details>',
        prev_link=("study04.html#the-letter-and-its-spelling","Study 4"), next_link=("records.html","Recorded experiments"), kicker="Research companion · Study 4")
    (SITE_DIR / "feature-roles.html").write_bytes(role_page.encode())
    search_docs.extend([
        dict(slug="feature-roles.html", title="Which part of the answer?", subtitle="Qwen · full study", text=strip_plain_text(detail)),
        dict(slug="labs/loop-returns.html", title="What comes back on the next pass?", subtitle="Ouro · four recorded passes", text="Directional derivatives, shared LoRA, signed responses, resets, one answer key, endpoint mixtures and the aligned clean average."),
        dict(slug="labs/feature-role.html", title="What did the neuron change?", subtitle="Recorded drawer experiment", text="Qwen whitespace, spelling, letter identity and a four-row matching exercise.")
    ])


    records = (notes / "README.md").read_text(encoding="utf8")
    filenames = {
        "Qwen and the four-row problem": "qwen.json",
        "Three finite commands": "cube.json",
        "Glimmer before the sign": "glimmer.json",
        "Ouro in four passes": "ouro.json",
    }
    intro, *sections = records.split("\n## ")
    record_html = md_to_html(intro)
    for section in sections:
        heading = section.splitlines()[0]
        record_html += md_to_html("## " + section)
        filename = filenames[heading]
        values = html.escape((notes / filename).read_text(encoding="utf8"))
        record_html += (f'<details><summary>Inspect {filename}</summary>'
                        f'<pre><code>{values}</code></pre></details>')
    record_page = render_page(title="Recorded experiments", meta_desc="Qwen, finite commands, Glimmer and Ouro",
        active_slug="records.html", chapters=chapters, problem_sets=problem_sets, body_html=record_html,
        prev_link=("feature-roles.html", "Feature roles"), next_link=("evidence.html", "Evidence ledger"), kicker="Data notes")
    (SITE_DIR / "records.html").write_bytes(record_page.encode())
    search_docs.append(dict(slug="records.html", title="Recorded experiments", subtitle="Data notes",
                            text=strip_plain_text(records)))

    # Glossaries have their own reading order. Keep the book's chapter sequence intact.
    index = render_page(title="Illustrated glossary", meta_desc="Definitions, worked examples and credits by chapter",
                        active_slug="glossary.html", chapters=chapters, problem_sets=problem_sets,
                        body_html=directory(guides, chapters), kicker="Hidden Information · Reader’s guides",
                        next_link=(guides[1].slug, guides[1].title))
    (SITE_DIR / "glossary.html").write_text(index, encoding="utf-8", newline="\n")
    search_docs.append({"slug": "glossary.html", "title": "Illustrated glossary", "subtitle": "All chapters",
                        "text": "Chapter guides, definitions, plots, worked examples and credits"})
    for n, guide in guides.items():
        def neighbor(i):
            if i not in guides:
                return ("glossary.html", "All glossary guides")
            return (guides[i].slug, guides[i].title)
        page = render_page(title=guide.title, meta_desc=guide.intro, active_slug=guide.slug,
                           chapters=chapters, problem_sets=problem_sets, body_html=guide.page(_inline_md),
                           prev_link=neighbor(n-1), next_link=neighbor(n+1),
                           kicker=f"Illustrated glossary · Chapter {n}")
        (SITE_DIR / guide.slug).write_text(page, encoding="utf-8", newline="\n")
        search_docs.extend(guide.search())

    # Rewrite links from the older guide and laboratory sources at build time.
    for path in (SITE_DIR / "labs").glob("*.html"):
        raw = path.read_text(encoding="utf8")
        updated = editions.lab_links(raw)
        if updated != raw:
            path.write_text(updated, encoding="utf8")
    for path in SITE_DIR.glob("*.html"):
        raw = path.read_text(encoding="utf8")
        updated = editions.canonical_html(raw, path.name)
        if updated != raw:
            path.write_text(updated, encoding="utf8")
    for item in search_docs:
        item["slug"] = editions.BOOKMARKS.get(item["slug"], item["slug"])
    index_data = json.dumps(search_docs, ensure_ascii=False)
    (SITE_DIR / "search-index.json").write_bytes(index_data.encode())
    (ASSETS_DIR / "local-index.js").write_bytes(("window.localBookIndex=" + index_data + ";\n").encode())
    lab_count = len(list(lab_dir.glob("*.html")))
    total_pages = len(list(SITE_DIR.rglob("*.html")))
    print(f"BUILT GNOMON STATIC GITHUB.IO SITE: {SITE_DIR}")
    print(f"Pages: {total_pages} HTML files ({len(chapters)} chapters, {len(guides)} guides, glossary, "
          f"{len(problem_sets)} practice sets, 14 studies, companion, 9 other pages and {lab_count} labs) | search-index: {len(search_docs)} docs")


if __name__ == "__main__":
    main()
