#!/usr/bin/env python3
"""build_github_io_site.py — Generate the Gnomon 'Square Tetrad' GitHub Pages static web book."""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from activation_geometry import probe_patterns
from chapter_guides import directory, load_guides
from interactive_figures import FIGURES as INTERACTIVE, PART_FIGURES
from svg_figures import FIGURES, masthead, roadmap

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
    (6, "Part VI", "Why Transformer KV Caches Can Be Much Smaller", "PART_6_KV_CACHE_REDUCTION.md"),
]

# Gnomon Certainty Ladder badge mapping (Rules R1–R4: tier word always travels with fill;
# red-orange REFUTED off-ladder always carries cross ✕; yellow is fill under ink ONLY).
# Status fills belong to ladder statuses only; anything else (method notes, counts,
# unknown words) wears the neutral NOTE_BADGE class.
NOTE_BADGE = "badge-note"
BADGE_META = {
    "FORMALIZED": ("badge-formal", "FORMALIZED"),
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
    found = re.findall(r"`\[([^\]]+)\]`", line)
    if not found:
        return ""
    pills = []
    for b in found:
        cls, lbl = BADGE_META.get(b.upper(), (NOTE_BADGE, b.upper()))
        pills.append(f'<span class="badge {cls}">{html.escape(lbl)}</span>')
    return '<div class="badge-bar" aria-label="Evidence status">' + "".join(pills) + "</div>"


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


def split_leading_badges(md: str) -> tuple[str, str]:
    """Split a leading '> **Badges:**' blockquote off a chapter body.

    Returns (badges_md, rest_md); badges_md is "" when the body does not open with one.
    md_to_html(badges_md) + "\\n" + md_to_html(rest_md) equals md_to_html(md).
    """
    lines = md.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    j = i
    while j < len(lines) and lines[j].strip().startswith(">"):
        j += 1
    if j == i or not re.sub(r"^>\s?", "", lines[i].strip()).startswith("**Badges:**"):
        return "", md
    return "\n".join(lines[i:j]), "\n".join(lines[j:])


def recorded_data(key: str) -> str:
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
        return ""
    return f' data-readings="{html.escape(json.dumps(data))}"'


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
            i += 1
            continue

        # Progressive enhancement. Keep the worked example for print and no-script readers.
        experiment = re.fullmatch(r"<!--\s*EXPLORE:(\w+)\s*-->", stripped)
        if experiment:
            key = experiment.group(1)
            fig = INTERACTIVE[key]
            diagram = probe_patterns() if key == "cancellation" else ""
            out.append(
                f'<figure class="experiment" id="fig-{key}" data-experiment="{key}"{recorded_data(key)} aria-labelledby="{key}-title">'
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
            slug = re.sub(r"[^a-z0-9]+", "-", htxt.lower()).strip("-")[:60]
            out.append(f'<h{lvl} id="{slug}">{_inline_md(htxt)}</h{lvl}>')
            i += 1
            continue

        # Blockquotes (Badges, TL;DR Diagnostic Card, Theorem Box, Sidebar, or normal quote)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            first = q_lines[0] if q_lines else ""
            if first.startswith("**Badges:**"):
                out.append(_render_badges_from_line(first))
            elif "TL;DR" in first or "Diagnostic Card" in first:
                inner = md_to_html("\n".join(q_lines[1:]))
                out.append(f'<aside class="tldr-card"><div class="card-kicker">TL;DR · Diagnostic Card</div>{inner}</aside>')
            elif first.startswith("**Theorem "):
                inner = _mark_theorem_number(md_to_html("\n".join(q_lines)))
                number = re.match(r"\*\*Theorem (\d+\.\d+)\b", first)
                ident = f' id="theorem-{number[1].replace(".", "-")}"' if number else ''
                out.append(f'<div class="theorem-box"{ident}>{inner}</div>')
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
            hdr_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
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
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = []
                for idx_c, cell in enumerate(cells):
                    al = aligns[idx_c] if idx_c < len(aligns) else "left"
                    tds.append(f'<td style="text-align:{al}">{_inline_md(cell)}</td>')
                rows_html.append("<tr>" + "".join(tds) + "</tr>")
                i += 1
            ths = "".join(
                f'<th style="text-align:{aligns[k] if k < len(aligns) else "left"}">{_inline_md(h)}</th>'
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

        # Split chapters on "## Chapter N — ..."
        splits = re.split(r"(?=^## Chapter \d+\s+—)", ch_section, flags=re.MULTILINE)
        part_intro = splits[0].strip()
        for idx_s, chunk in enumerate(splits[1:]):
            lines = chunk.strip().splitlines()
            m_hdr = re.match(r"^## Chapter (\d+)\s+—\s+(.*)$", lines[0].strip())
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
# Reference Hub Builders (Theorems, Negative Results, Evidence)
# ---------------------------------------------------------------------------

def build_theorems_md() -> str:
    return r"""# Formal Theorem & Machine-Verification Index
### *Exact Assumptions, Proof Status, Lean 4.33 Correspondence, and Cross-Domain Seams*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]`

This selection links the main claims to their evidence. A formal badge covers the named step only. Read [Appendix E](appendix.html#appendix-e-what-the-lean-files-establish) for the declaration and [Sources and contributions](sources.html) for the earlier literature.

---

## 1. Master Theorem Registry (Pillars I–VIII + Edition 2 Extensions)

| ID | Result Name | Chapter | Status | Formal / Verification Artifact | Honest Scope Boundary |
|---|---|---|---|---|---|
| **`U.1-R`** | Exact Recoverability (`E_M ⊆ E_T`) & First-Loss Breakpoint | Ch. 1 | `[PROVED]` | Factorization and nested fibers on paper | Exact collisions; continuous near-collisions need `U.2-L` |
| **`U.2-R`** | Robust Fiber Obstruction (`≥ ½ d_Y` floor) | Ch. 1, 5 | `[PROVED]` | Elementary triangle inequality | Universal lower bound; not always tight in high-D |
| **`U.2`** | Transportation Cycles (`rank(P_I C P_J)`), Temporal $R_{\mathrm{ord}}$, Post-Pooling Floor, Shannon Supermodularity | Ch. 2–4 | `[PROVED]` `[NUMERICALLY CHECKED]` | Labs A–B, `REL-NEURAL-05` | Nonnegativity/FDs can shrink continuous cycle space |
| **`CODE.U1`** | Exact Fault-Tolerant Probe Classification (`d_T ≥ 2t + s + 1`) | Ch. 5 | `[PROVED]` | `Signs.lean` for the example, `Recovery.lean` for deletion, Lab C | Discrete alphabets; > t faults can mis-correct |
| **`CODE.U2-A`** | Joint Agreement Union Bound & Proximity-Gap Meaning | Ch. 5 | `[PROVED]` | Union bound | Plain-language bridge; specialized RS proofs live in research archive |
| **`CODE.U3-A`** | Factorial-Free Hasse Derivatives (`D^[j] f`, mod-2 $X^2$) | Ch. 5 | `[PROVED]` | Binomial identity | Elementary identity, not a proximity-gap security proof |
| **`U.2-L`** | Linear Target-Recovery Minimax (`R_ε* = ε ‖B A⁺‖_2`) | Ch. 6 | `[PROVED]` | Exact 5-line proof | Unrestricted $x$, bounded $\ell_2$ noise |
| **`U.5`** | Gaussian family cut budgets, target stability and 30/35/40 example | Ch. 6 | Project result · `[EMPIRICAL]` | Gnomon treatises §3.2 and §2.3, Lab D | Independent nondegenerate Gaussian rows. Positive private cuts only. Partition formula assumes essential families. |
| **`ACT.1`** | Exact Activation Quotient (Parity Decoupling & Finite Ridge Cancellation) | Ch. 7–8 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (`silent_parity_decouple`) | Finite set $V$, unrestricted weights $w \in \mathbb{R}^d$ |
| **`ACT.1g+`** | One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.ORDINARY`) | Ch. 8 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (contraction steps) and FP64 | Requires complete expansion at $0^+$; fails for log-periodic `ACT.1d/1e` |
| **`ACT.2a–2g`** | Affine Lift, Gating Pullback (`P ↔ D`), Deep Bias-Free ReLU Ray Wall | Ch. 9 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (`silent_gate_iff`, `pos_homog_ray_blind`) | Homogeneity stops when biases or RMSNorm enter |
| **`ACT.3–4`** | Normalized Probe Gram $C_\phi$, 3-Pt Identities, `199×` Limiting Squared-Correlation Ratio, Small-Bias $\Theta(b)$, Radon/Hermite/Walsh | Ch. 10–11 | `[PROVED]` `[FORMALIZED]` `[NUMERICALLY CHECKED]` | `ActivationStructure.lean` (`three_point_identities`), Lab E | No globally dominant activation; requires pairing to data geometry |
| **`U.6`** | Fixed features, gated correlation, independent logistic modes, environment agreement and screening | Ch. 12–14 | `[PROVED]` `[EMPIRICAL]` | See the source notes in Chapters 12–14 for Riccati and leap precedents | Fidelity debt $\alpha_{\mathrm{eff}}^{-2}$; the agreement penalty vanishes for constant correlations |
| **`RANK.1`** | Exact KL cost of losing specified ranks in disjoint groups | Ch. 14, Theorem 14.1 | `[PROVED]` `[NUMERICALLY CHECKED]` | Rival exchange and pooling | Positive finite distributions, ties count |
| **`ORDER.1`** | Two orders and the sharp error in a score difference | Ch. 14, Theorem 14.2 | `[PROVED]` `[NUMERICALLY CHECKED]` | Integrate cyclic differences | Additive content and position, bounded errors |
| **`PROBE.4`** | Deletion responses can agree on every mask and disagree on a transplant | Ch. 14, Can the same neurons explain and move an answer? | `[PROVED]` `[NUMERICALLY CHECKED]` | `labs/community/Transfer.md` and `separation.py` | Fixed group, reader has access to recipient context |
| **`PROBE.3`** | Neuron communities, conditional reselection and transfer | Ch. 14, Can the same neurons explain and move an answer? | `[EMPIRICAL]` | `labs/community/recount.py` checks four sets of records | One Qwen checkpoint and a restricted layer range. Neither refinement cleared the improvement threshold |
| **`PROBE.1`** | A common codebook and transfer to new partners | Ch. 14, Theorem 14.4 | `[PROVED]` `[NUMERICALLY CHECKED]` | Proof and finite examples in `check_probes.py` | Fixed alphabet, no bypass, anonymous reader, uniform path triples |
| **`PROBE.2`** | Identical cut responses with different routes | Ch. 14, What can no question settle? | `[PROVED]` `[NUMERICALLY CHECKED]` | Algebra and finite examples | Explicit graphs and a named internal clamp |
| **`MESSAGE.1`** | Near-exact finite messages and a sharp encoder bound | Ch. 14, Theorem 14.3 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and `message_bound.py` | Fixed context, row-stochastic factors, no bypass. The rigidity conclusion requires equal alphabet sizes. |
| **`EDIT.1`** | Minimum dimension of the error span for a fixed linear edit | Ch. 15, Theorem 15.4 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and exact rational examples in `boundary.py` | Full Cartesian grid, fixed linear reader and a possibly oblique projector. No norm guarantee. |
| **`RING.1`** | Count common orthogonal blocks from a connected graph of pairs | Ch. 15, Theorem 15.5 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and `ring.py` | At least three supported external legs. Linear arithmetic for bounded ring dimensions |
| **`WRITE.1`** | Exact width of a normalized Boolean head | Ch. 15, Theorem 15.6 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and `check_writes.py` | Both bit writes, exact linear updates. Readout class specified |
| **`WRITE.2`** | Minimum memory under a polynomial readout | Ch. 15, Theorem 15.7 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof, combinatorial lower bound in `Width.lean` and `check_depth.py` | Both writes, total degree, a nonzero full interaction |
| **`GAIN.1`** | Sharp gain and head count at minimum gain | Ch. 15, Theorem 15.8 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof, `check_gain.py` and `check_tied.py` | Fixed queries, one bit per slot, bounded values and weight changes, free output constant |
| **`STACK.1`** | Recovering a task through a stack | Ch. 15, Theorem 15.9 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and `check_composition.py` | Linear system or local derivatives, Euclidean disturbance budget |
| **`STACK.2`** | Collision under reordered residual updates | Ch. 15, Theorem 15.10 | `[PROVED]` `[NUMERICALLY CHECKED]` | Exact construction, lab and `check_composition.py` | Closed shears, independent coordinate errors |
| **`KEEP.1`** | When to finish a pair | Ch. 15, Theorem 15.11 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof, lab and `check_selectivity.py` | Bilinear trees, independent inputs, fixed clean power and isotropic noise |
| **`KEEP.2`** | The sibling test | Ch. 15, Theorem 15.12 | `[PROVED]` `[NUMERICALLY CHECKED]` | Written proof and `check_selectivity.py` | Exact task, full-support product inputs, independent isotropic perturbations |
| **`KEEP.3`** | The cost of sharing keys | Ch. 15, Theorem 15.13 | `[PROVED]` `[NUMERICALLY CHECKED]` | Factorization, lab and `check_selectivity.py` | Fixed width, common contrast grid and additive noise on queries and key differences |
| **`PATH.1`** | Three commands force the shared computation | Ch. 15, Theorem 15.14 | `[PROVED]` | Written proof and lab | Continuous bottleneck, anchored common path, independent blocks |
| **`PATH.2`** | Overlapping sequences force an update | Ch. 15, Theorem 15.15 | `[PROVED]` `[NUMERICALLY CHECKED]` | Proof and finite walk optimizations | Tied exposed register, all words of fixed length, all real increments |
| **`PATH.3`** | The price of reading an address | Ch. 15, Theorem 15.16 | `[PROVED]` `[NUMERICALLY CHECKED]` | Proof, lab and `check_overlap.py` | Adaptive convex mixtures, bounded ratios, worst-case disturbances after pooling |
| **`CELL.1`** | Two reads force a star | Ch. 15, Theorem 15.17 | `[PROVED]` | Written proof and `Star.lean` for counting | Minimum continuous storage, late sign, two adaptive reads |
| **`CELL.2`** | The cost of avoiding the center | Ch. 15, Theorem 15.18 | `[PROVED]` `[NUMERICALLY CHECKED]` | Proof, lab and `check_cells.py` | Fixed pairs, unit balls, uniform error and a gain bound |
| **`CELL.3`** | One more command | Ch. 15, Theorem 15.19 | `[PROVED]` | Proof and one-length counterexample | Full real domain, matching width, tied updates, common endpoints |
| **`READ.1`** | Exact placement of nested feature banks and hard anchors | Ch. 15, Theorem 15.2 | `[PROVED]` | Adapted row basis and allocation | Simultaneous linear access on fixed examples |
| **`READ.2`** | Minimum energy under two bounded readouts | Ch. 15, Theorem 15.3 | `[PROVED]` `[NUMERICALLY CHECKED]` | Positive spectral part and shortest lift | Shared free space and charged raw bank |
| **`READ.3`** | Best worst-reader relative error at fixed width | Ch. 18, Theorem 18.3 | `[PROVED]` `[NUMERICALLY CHECKED]` | Two-criterion fair PCA | Two readers, no simultaneous power cap |
| **`READ.4`** | Exact one-channel feasibility with two error tolerances | Ch. 18, Theorem 18.4 | `[PROVED]` `[NUMERICALLY CHECKED]` | Angular intervals and a bounded scalar fit | Two scalar score rows with a common energy budget |
| **`Q.3 / Q.3b`** | Optimal $\mathrm{GL}_d$ Hankel Balancing ($H_d M_{\mathrm{bal}}$) & Latent Truncation ($\sum_{j>r}\sigma_j^2$) | Ch. 15, 20 | `[PROVED]` | Paper derivation and related ridge identity in `OperatorQuotientV2.lean` | Continuous surrogate; verify discrete codebooks separately (`Q.DISC-A`) |
| **`Q.2 / Q.2b / Q.8`** | 2D Kronecker-GPTQ Schur Exactness, Compensation-Shadow Inversion, Geometric Mean Decomposition | Ch. 16 | `[PROVED]` `[NUMERICALLY CHECKED]` | `OperatorQuotientV2.lean` for Q.2 and 2D GMD only | Exact for local quadratic surrogate, not end-to-end model KL |
| **`Q.DISC-A`** | Gauge-Equivariant Discrete Projection (`iff C' = G C`) | Ch. 16 | `[PROVED]` `[COUNTEREXAMPLE]` | Exact 4-line proof + 1D counterexample $Q(0.8)/2 \neq Q(0.4)$ | Explains stock native GGML gauge failures vs. PyTorch |
| **`Q.2-PULLBACK / SINK`** | Downstream KL Pullback, Attention-Key Derivative, Trace-Normalized Stratum Weights ($\omega_g^* = L_g / \sum L_j$) | Ch. 17 | `[PROVED]` `[EMPIRICAL]` | Lab F + `Qwen3-4B` v2.1 reported comparisons | `(0.65, 0.25, 0.10)` is an empirical surrogate, not universal optimum |
| **`Q.MARGIN / Q.KL-FLIP / Q.RD`** | Option-Margin Bound, Exact Argmax-Flip KL Threshold, Uniform Surrogate Regret (`+2ε`) | Ch. 17 | `[PROVED]` `[NUMERICALLY CHECKED]` | `verify_edition2_labs.py` (`0.00253` nats flip example) | Explains `IQ3_XXS` `-3.6 pp` failure & MILP `+9.16%` regression |
| **`L.1–L.5 / Q.10`** | Spherical Step, Disjoint-Memory Obstruction, $\chi_{\mathrm{key}}$, Coherent Perturbation $\mathcal{R}_T \in [0, T]$, 2D Stability | Ch. 18 | `[PROVED]` `[EMPIRICAL]` | Written derivations and project experiments | $\mathcal{R}_T > 1$ is the positive-resonance regime, not universal |
| **`S.1–S.6 / U.L1–U.L4`** | Observability Filtration, Frozen-KV Cut (`U.L2`), Paired Codebook 17-Wt Witness (`U.L3`), Finite Horizon $T^\star(\sigma)$ (`U.L4`) | Ch. 18, 20 | `[PROVED]` `[EMPIRICAL]` | Worked construction and Labs G–H | Stage 3 tested `M_9 down_proj`; Stage 2 reasoning remains `[OPEN]` |
| **`KV.U1-E / KV.U1`** | Exponential-Ratio Equality, Sharp TV Chord (`KV.U1a+`), Cubic `MOM.3` ($1/(36\sqrt{3})$), `PA-AM`, Coupled EB, 4-Axis Composition | Ch. 19–21 | `[PROVED]` `[FORMALIZED]` `[EMPIRICAL]` | TV, cubic and composition steps in the book Lean file, Lab I | Architectural seams apply for RoPE, GQA, QK-Norm, causal masks |
| **`KV.U2 / KV.U2-R`** | Metric Covering Floor, $K\log_2 A$ Passkey Floor, Rank-Limited Output Floor (`≥ n - r`), Calibration-Nullspace Minimax | Ch. 21 | `[PROVED]` `[FORMALIZED]` `[NUMERICALLY CHECKED]` | `calibration_nullspace_minimax` and Lab I (0.8648 rounded) | Natural-Context Low-Complexity Hypothesis remains `[OPEN / EMPIRICAL]` |

---

## 2. What was verified

The book’s Lean file has 26 theorem statements and 22 recorded axiom checks. [Appendix E](appendix.html#appendix-e-what-the-lean-files-establish) links to the source, the original build log and specific declarations in the companion archive. Only those statements inherit the formal evidence. Coverage varies by result.

---

## 3. Honest Cross-Domain Seams Table

| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Amplification or distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Often approximate ($\varepsilon\lVert BA^\dagger\rVert_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; KL $\neq$ decision margin; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |
"""


def build_negative_results_md() -> str:
    return r"""# Negative Results, Failed Gates & Counterexamples
### *Why Every Disproven Hypothesis and Failed Preregistered Gate Belongs on Page One*

> **Badges:** `[COUNTEREXAMPLE]` · `[FAILED GATE]` · `[EMPIRICAL]`

Most machine-learning books hide failed experiments and inconvenient counterexamples. This registry places every major failure, disproven shortcut, and negative control discovered across our research directly in plain sight — because **knowing exactly where a clean theory breaks is what makes a book trustworthy in production.**

---

## 1. Failed Preregistered LLM & Benchmark Gates (`[FAILED GATE]`)

| # | Chapter | Experiment / Hypothesis | What Actually Happened (Exact Measurement) | Root Cause & Lesson |
|---:|---|---|---|---|
| **N1** | Ch. 17 | `Gnomon v2.1 IQ3_XXS` vs. Stock `L` (`Qwen3-4B`, `0` byte delta) | Won **`-25.10%` mean KL** (all 5 domains) & `-3.71%` `WT103` PPL, **yet LOST `-3.6 pp` on `MMLU-Pro`** (`30` wins vs `48` losses, two-sided sign test `p = 0.0535`, `-1.17` mean margin nats) — **Guardrail FAILED**. | `Q.KL-FLIP`: average token KL reduction does not guarantee preserving narrow 10-way discrete decision margins (`0.00253` nats suffices to flip a `0.52/0.45` argmax). |
| **N2** | Ch. 17 | `Gnomon-RD` MILP Reallocation vs. Uniform `Gnomon v2.1` (`Qwen3-4B`, `0` byte delta) & `27B` 3-Tier Reallocation | 4B MILP **increased `T` KL by `+9.16%`** (`0.45781 → 0.49972`, $I_{\mathrm{KL}} = -9.16\%$) and lost `-1.2 pp` `MMLU-Pro`; `RD_at_U_UD_IQ3_XXS` lost `-5.6 pp`; 27B 3-tier regressed validation KL **`+16.87%` / `+12.92%`**. | `Q.RD` ($L(\widehat a) \le \min L + 2\epsilon$) + `Q.JOINT`: an optimizer over noisy separable probes selects estimation noise and misses cross-tensor interactions. Better encoding beat reallocation! |
| **N3** | Ch. 16 | Pre-quantization gauges on Stock Native `llama.cpp` IQ (`Qwen3-4B`) | Norm folding **`+288.7%`**, Block Hadamard **`+1362.6%`**, Signed Paley **`+283.3%`**, SwiGLU perm **`+7.84%`** on `IQ2_XS` PPL (`+0.778 GB` untied confound on C–E; `F1` RMS eq neutral `+0.43%`). | `Q.DISC-A`: real-valued functional equivalence does NOT survive fixed discrete vector codebooks (`Q(2·0.4)/2 ≠ Q(0.4)`). Gauge utility is strictly conditional on the encoder! |
| **N4** | Ch. 16 | Continuous `PA-AM` SwiGLU `down_proj` repair + discrete `IQ2_XS` encoding (`Qwen3-4B`) | Degraded `V` KL from `0.35524 → 0.39048` once projected back onto 2-bit GGML superblocks. | Continuous ridge updates do not automatically survive final discrete projection. |
| **N5** | Ch. 18 | Stochastic 3-Bit Antithetic Loop Quantization (`Qwen3.8-27B`, `EXT-14A`) | Beat tied 3-bit (`-81.2%` NLL excess), **yet cost `4.58 bpw` packed and LOST `~4.5×` on KL to single-codebook `TIED_4bit_RTN` (`4.00 bpw`)**. | Iso-bit honesty! Stochastic rounding doubles per-step variance and 2-codebook metadata eats bits; motivated deterministic equal-storage `PQ4` instead. |
| **N6** | Ch. 18 | Stage 2 `Qwen3-4B` Looped Reasoning & Sidecar Ablation (`S_5` register swaps) | `G3` beat equal-param `B3` (`+5.86–11.33 pp`) and sidecar reopened causal cut (`0.0 → 0.496`), **yet NLL stalled at `≈ ln(5)` (active-set filtering), ablating sidecar did NOT hurt accuracy (`23.4%` vs `21.1%`), depth peaked at `T=2`, and `T=4` WT103 drifted `+0.149`**. | **Communication channel ≠ learned reasoning circuit!** Passing information across a causal cut does not prove the downstream predictor learned a multi-hop algorithm. |
| **N7** | Ch. 13 | Stage 2 v1 Register-Tracking Benchmark (`Qwen3-4B`) | Both `B3` and `G3` hit **`100.0%` ID & `100.0%` ShiftFmt** — then crashed to **`0.0%` on `ShiftDepth`**! | Generator bug caused `target_var` to inherit the first printed digit whenever `hops < n_vars`. Caught ONLY because of equal-param `B3` + `ShiftDepth` anti-shortcut gate! |
| **N8** | Ch. 14 | Raw `BF16` Factorial Causal-Cut Measurement (`Qwen3.8-27B`, `EXT-13`) | Raw `BF16` inflated sanity `Gate 3 = 1.34` and faked huge non-additive interaction `I = 1.34`; FP32 core slashed `Gate 3` **`~450×` (`M_9: 0.0030`) / `~890×` (`M_8: 0.0015`)** and `I → 8.3×10⁻⁶`. | `BF16` 1-ULP near unity (`~0.0078125`) + cuBLAS GEMM tiling overwhelmed a `~0.004` single-token suffix signal. |
| **N9** | Ch. 3 | Full Word-Position Recovery Under Shift (`TREC`, `Banking77`, `MNIST`) | Adding `"please"` crashed `TREC` **`424 → 222`** (bag `421 → 419`); `Banking77` lost **`-4.74 pp`** (`p = 1.85e-14`); `MNIST` 1px shift erased clean gain (`926 vs 925`). | Two-Fiber Sandwich (`E_N ⊆ E_M ⊆ E_T`): shrinking blindness while opening nuisance leakage strictly worsens shifted risk. |
| **N10** | Ch. 19 | Single-Anchor Moment-Matched Attention (`MMA`) on Deep Pretrained `GPT-2` | Degraded deep layers `L5` (`-105%` to `-3935%`) and `L10` (`-469%` to `-2899%`) relative to sparse baselines. | Confirmed `MMA.6` boundary: deep heads with large logit span $R_g \gg 8$ operate in the tropical needle regime, NOT the smooth Taylor regime! |
| **N11** | Ch. 18 | `PQ4_MARGINAL` (Paired 4-bit ignoring cross-pass `Q.10` coherence) | **Degraded KL** (`1.0165×` vs `TIED_RTN4` at $\alpha = 1.00$) while cross-pass `PQ4_Q10_ALT` improved KL (`0.9211×`). | Omitting cross-pass interference terms (`Q.JOINT`) causes paired tables to hurt instead of cancel. |

---

## 2. Mathematical Counterexamples & Obstructions (`[COUNTEREXAMPLE]`)

1. **Hartley Max-Fiber Breaks Supermodularity (Ch. 4):** On the 3-row universe $\{(0,0), (1,0), (0,1)\}$, $c_{\mathrm{disc}}(\{1,2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$ (`200/200` violations on random 4-source schemas; Shannon $H_{\mathrm{Sh}}$ has `0/200`).
2. **Infinite Dilation Span $\not\Rightarrow$ DIP (`ACT.1d / 1e`, Ch. 8):** $f(s) = |s|^{1.3}\exp(\cos(2\pi\log_2|s|))$ is continuous with infinite dilation span yet satisfies $f(2s) = 2^{1.3}f(s)$ (`1.60e-15` exact collision); $f_2 + f_3$ has zero pairwise scale symmetries yet obeys a 4-radius collision (`1.52e-15`). No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).
3. **Deep Bias-Free ReLU Ray Wall (`ACT.2f`, Ch. 9):** At arbitrary width and depth (verified 5 layers, `0.0` output), bias-free ReLU is permanently blind to $(+2\text{ at }v,\; -1\text{ at }2v)$.
4. **Small-Bias Grid Collapse (`ACT.3h`, Ch. 10):** Adding positive bias $b > 0$ makes continuous ReLU full-rank `7`, yet on any finite weight grid of step $\Delta$, $0 < b \le \Delta$ suffers exact rank collapse `7 → 5`.
5. **1D Discrete Gauge Counterexample (`Q.DISC-A`, Ch. 16):** On $\mathcal{C} = \{-1, 0, 1\}$, $Q(0.4) = 0$ whereas $Q(2 \cdot 0.4)/2 = 0.5 \neq 0$.
6. **Mod-2 Ordinary Calculus Collapse (`CODE.U3-A`, Ch. 5):** Over $\mathbb{F}_2$, $f(X) = X^2$ has ordinary derivative $f'(X) = 2X \equiv 0$, yet Hasse coefficient $D^{[2]}f = 1$.
7. **Orthogonal-Needle Unbreakable KV Wall (`KV.U2-R`, Ch. 21):** Compressing $K = 32$ orthogonal passkeys at logit scale $s = 10$ into $b = 8$ slots hits an unbreakable RMS error floor of **`0.8648`** (`1e-12` precision).
"""


def build_evidence_md_and_json() -> tuple[str, dict]:
    manifest = {
        "edition": "2.0-public",
        "organization": "LocalSymmetry / Gnomon Research Series",
        "note": "Study status is claim-specific. Inspected panels are historical. New confirmation requires an independent split.",
        "claims": [
            {
                "claim_id": "Q-SINK-IQ2XXS-001",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ2_XXS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ2_XXS (same 32K 5-domain C)",
                "candidate_bytes": 1240664064,
                "comparator_bytes": 1240664064,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 37.962,
                "kl_ci95_pct": [33.033, 42.91],
                "cvar95_improvement_pct": 26.543,
                "wt103_ppl_rel_pct": -20.546,
                "mmlu_pro_dacc_pp": 4.4,
                "mmlu_pro_wins_losses": [43, 21],
                "mmlu_pro_mean_margin_delta_nats": 7.17602,
                "tg128_ratio": 1.0014,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-IQ2XS-002",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ2_XS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ2_XS",
                "candidate_bytes": 1348143104,
                "comparator_bytes": 1348143104,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 24.998,
                "kl_ci95_pct": [23.375, 26.669],
                "cvar95_improvement_pct": 12.614,
                "wt103_ppl_rel_pct": -6.9,
                "mmlu_pro_dacc_pp": 6.6,
                "mmlu_pro_wins_losses": [49, 16],
                "mmlu_pro_mean_margin_delta_nats": 5.30293,
                "tg128_ratio": 1.001,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-Q4KM-003",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-Q4_K_M (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_Q4_K_M",
                "candidate_bytes": 2491323904,
                "comparator_bytes": 2491323904,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 21.467,
                "kl_ci95_pct": [19.001, 23.854],
                "cvar95_improvement_pct": 18.323,
                "wt103_ppl_rel_pct": -4.004,
                "mmlu_pro_dacc_pp": 3.8,
                "mmlu_pro_wins_losses": [25, 6],
                "mmlu_pro_mean_margin_delta_nats": 0.75056,
                "tg128_ratio": 0.9904,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-IQ3XXS-004-FAIL",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ3_XXS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ3_XXS",
                "candidate_bytes": 1664231424,
                "comparator_bytes": 1664231424,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 25.104,
                "kl_ci95_pct": [23.611, 26.608],
                "cvar95_improvement_pct": 19.652,
                "wt103_ppl_rel_pct": -3.71,
                "mmlu_pro_dacc_pp": -3.6,
                "mmlu_pro_wins_losses": [30, 48],
                "mmlu_pro_sign_test_two_sided_p": 0.05354,
                "mmlu_pro_mean_margin_delta_nats": -1.16957,
                "guardrails_pass": False,
                "status": "PREREGISTERED / FAILED GATE (MMLU-Pro guardrail)",
            },
            {
                "claim_id": "Q-RD-MILP-005-FAIL",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-RD MILP at L_IQ2_XS bytes",
                "comparator": "Uniform Gnomon-v2.1-IQ2_XS",
                "candidate_bytes": 1348143104,
                "comparator_bytes": 1348143104,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": -9.155,
                "kl_ci95_pct": [-10.69, -7.615],
                "mmlu_pro_dacc_pp": -1.2,
                "guardrails_pass": False,
                "status": "PREREGISTERED / FAILED GATE (Uniform encoder beat MILP)",
            },
            {
                "claim_id": "LOOP-PQ4-27B-006",
                "chapter": 18,
                "model": "Qwen/Qwen3.8-27B (M_9 down_proj, 356.5M weights)",
                "candidate": "PQ4_Q10_ALT (equal-storage paired 4-bit)",
                "comparator": "TIED_RTN4 & TIED_FIT16",
                "candidate_bytes": 183828768,
                "comparator_bytes": 183828768,
                "delta_bytes": 0,
                "kraft_4bpw_pages_passed": "64/64 (100.0%, 0.0 roundtrip err)",
                "split": "24 unseen WT103 512-token blocks [100, 124)",
                "alpha_030_kl_ratio_vs_rtn4": 0.9249,
                "alpha_100_kl_ratio_vs_rtn4": 0.9211,
                "alpha_100_nll_delta_vs_fit16": -0.00688,
                "alpha_100_wins_vs_fit16": "19/24 (Wilcoxon p=0.00175; 1-sided sign test p=0.00331)",
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS at alpha=1.00 (Gates 3.1-3.2 PASS at alpha=0.30)",
            },
            {
                "claim_id": "KV-EB-VFREEZE-007",
                "chapter": 20,
                "model": "Qwen/Qwen3-4B (32Q:8KV GQA + QK-Norm)",
                "candidate": "eb_coupled_del_vfreeze (+1.56% per-head beta)",
                "comparator": "PA-AM & TopK",
                "split": "WikiText-103/test (24 blocks) & NYU QuALITY (179 MCQs)",
                "wt103_4x_ppl": 11.3444,
                "wt103_8x_ppl": 11.5235,
                "wt103_16x_ppl": 12.0751,
                "wins_vs_pa_am_4x_8x_16x": ["23/24 (p=2.38e-7)", "24/24 (p=1.19e-7)", "21/24 (p=1.67e-6)"],
                "quality_10x_prefill_acc_pct": 59.22,
                "status": "HISTORICAL REANALYSIS / BASELINE PARITY REVIEW",
                "guardrails_pass": None,
                "baseline_parity": {"planned_nll_tolerance": 0.001, "runner_tolerance": 0.01,
                    "observed_abs_nll_difference": 0.0027229786, "met_planned_tolerance": False},
                "analysis": "Paired two-sided Wilcoxon signed-rank on 24 document losses. Prior exposure. QuALITY has 179 questions in 20 records from 12 distinct articles. Treat question-level p-values as descriptive.",
                "prefix_slots": [352, 240, 184],
                "scored_transitions_per_continuation": 127,
            },
            {
                "claim_id": "KV-HYBRID-CUT-008",
                "chapter": 20,
                "model": "Qwen/Qwen3.8-27B (3:1 GatedDeltaNet:FullAttn, FP32 core)",
                "candidate": "3-Way Factorial Causal Cut (D, C, K) at cut=24",
                "split": "24 unseen WT103 blocks [60, 84)",
                "M9_live_D_K_C": [0.839, 0.161, 0.000],
                "M8_live_D_K_C": [0.783, 0.215, 0.001],
                "M9_frozen_kv_t2_D_K_C": [0.9999, 0.0000, 0.0001],
                "frozen_kv_T3_ppl_cost_nats": 0.00247,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS (Gate 3 FP32 max=0.0030)",
            },
        ],
    }

    manifest["claims"].extend([
        {"claim_id": "READ-DIGITS-009", "chapter": 14, "model": "64-32-10 tanh",
         "split": "1200 train, 597 test, same split for ten seeds", "status": "NUMERICALLY CHECKED / RECOVERY PREDICTION MISSED",
         "full_digit_accuracy_pct": 36.35, "full_refit_pct": 78.64, "prediction_pct": 80,
         "frozen_refit_pct": 97.82, "source": "labs/digits_results.json"},
        {"claim_id": "READ-PAIR-010", "chapter": 18, "model": "Glimmer and Qwen fitted linear corrections",
         "split": "One archived fit per model", "status": "MATRIX DIAGNOSTIC ONLY",
         "relative_squared_error_pct_width_32": [1.55024, 0.00314],
         "source": "labs/reader_geometry.json"}
    ])

    manifest["claims"].append({
        "claim_id": "DECODER-MESSAGE-011", "chapter": 14,
        "model": "Frozen Qwen3-4B and 20480 fitted query parameters",
        "split": "64 held-out quartets, eight-letter permutations, one fitted seed",
        "status": "GENERATED TASK / NATIVE TRANSFER GATE MISSED",
        "direct": 41, "same_context_trace": 59, "pooled": 91, "scheduled": 256,
        "n": 256, "native_cross": 40, "scheduled_cross": 256,
        "followup_separate_chat": 177, "symbolic": 256,
        "source": "labs/decoder_bridge/results.json"
    })

    manifest["claims"].append({
        "claim_id": "TWO-BOXES-012", "chapter": 14,
        "model": "Frozen Qwen3-4B",
        "split": "4 letters, 2 display orders, 3 restricted questions, two complete 7-site grids",
        "status": "MATCHED EDIT CONFIRMED / SELECTIVITY FALSIFIED",
        "clean": [96, 96], "first_letter_site": [0, 96], "last_letter_site": [96, 96],
        "mask66_matched_confirmation": [80, 80], "mask66_conflicting": [0, 288],
        "no_successful_subset": [8,16],
        "source": "labs/boundary/README.md"
    })

    md = r"""# Empirical Evidence Ledger
### *Exact Byte Budgets, Splits, Paired Statistical Tests, and Guardrail Verdicts*

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

These are project reports. Preregistration status follows the experiment records. Linked plans and subsequent amendments appear in the [chapter source notes](sources.html). Some historical runs have summary evidence only.

Read each entry with its own study design and status. The [structured manifest](evidence.json) separates prior experiments, historical reanalysis and new checks.

## What remains readable after a model changes?

| Claim ID | Design | Result | Limit |
|---|---|---|---|
| `READ-DIGITS-009` | 10 runs on one handwritten-digit split | After full adaptation the raw reader scored 36.35% and a refit recovered 78.64%. Frozen-trunk refitting recovered 97.82%. | The 80% full-adaptation prediction failed. Grouping the original probabilities won on parity. |
| `READ-PAIR-010` | Two archived pairs of rank-32 reader matrices | Shared width 32 gave 1.55024% and 0.00314% worst relative squared error. | Isotropic linear maps only. No language evaluation. |

[Reproduction code and per-seed results](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs)

---

## 1. Native GGUF Quantization (`Qwen/Qwen3-4B`, Untouched 100K 5-Domain `T` + `MMLU-Pro-500`)

*All `Stock L` comparisons occupy exact identical serialized active bytes (`0` byte delta) calibrated on the exact same `32,768`-token 5-domain stream `C`. All `Unsloth U` comparisons are strictly smaller in serialized bytes.*

| Claim ID | Format | Comparator | Byte Delta | Mean KL Impr. $I_{\mathrm{KL}}$ (95% CI) | `CVaR95` Impr. | `WT103` PPL | `MMLU-Pro` ($\Delta\text{acc}$, Wins–Losses, $\Delta\bar m$) | Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Q-SINK-IQ2XXS-001` | `IQ2_XXS` | Stock `L` (`1.241 GB`) | `0 B` | **`+37.96%`** `[33.0, 42.9]` | `+26.54%` | `-20.55%` | `+4.4 pp` (`43–21`, `+7.18 nats`) | **PASS** |
| `Q-SINK-IQ2XS-002` | `IQ2_XS` | Stock `L` (`1.348 GB`) | `0 B` | **`+25.00%`** `[23.4, 26.7]` | `+12.61%` | `-6.90%` | `+6.6 pp` (`49–16`, `+5.30 nats`) | **PASS** |
| `Q-SINK-Q4KM-003` | `Q4_K_M` | Stock `L` (`2.491 GB`) | `0 B` | **`+21.47%`** `[19.0, 23.9]` | `+18.32%` | `-4.00%` | `+3.8 pp` (`25–6`, `+0.75 nats`) | **PASS** |
| `Q-SINK-IQ3XXS-004` | `IQ3_XXS` | Stock `L` (`1.664 GB`) | `0 B` | **`+25.10%`** `[23.6, 26.6]` | `+19.65%` | `-3.71%` | **`-3.6 pp`** (`30–48`, $p=0.0535$, `-1.17`) | **FAIL** |
| `Q-RD-MILP-005` | `RD MILP` | Uniform `v2.1 IQ2_XS` | `0 B` | **`-9.16%`** `[-10.7, -7.6]` | `-5.88%` | `-5.09%` | `-1.2 pp` (`41–47`, `-4.15 nats`) | **FAIL** |
| `Q-SINK-U-IQ2XXS` | `IQ2_XXS` | Unsloth `UD_IQ2_XXS` | `-8.7 MB` | **`+40.11%`** `[34.8, 45.3]` | `+29.78%` | `-25.92%` | `+3.2 pp` (`55–39`, `+10.73 nats`) | **PASS** |
| `Q-SINK-U-IQ3XXS` | `IQ3_XXS` | Unsloth `UD_IQ3_XXS` | `-4.2 MB` | **`+30.83%`** `[29.5, 32.2]` | `+25.78%` | `-8.96%` | `+1.2 pp` (`29–23`, `+0.71 nats`) | **PASS** |
| `Q-SINK-U-Q4KM` | `Q4_K_M` | Unsloth `UD_Q4_K_XL` | `-49.1 MB` | **`+16.01%`** `[13.3, 18.7]` | `+15.54%` | `-1.83%` | `+1.0 pp` (`18–13`, `+0.52 nats`) | **PASS** |

---

## 2. Looped Transformer Equal-Storage Paired 4-Bit Showdown (`Qwen/Qwen3.8-27B`, `M_9 down_proj`)

*Exact serialized storage across all 7 arms: `183,828,768` bytes (`4.12501 bpw` Track A; `64/64` literal `4.000 bpw` Kraft pages verified with `0.0` roundtrip error). Evaluated on `24` completely unseen 512-token `WT103` blocks `[100, 124)`.*

| Arm (`183,828,768 B` Exact) | Regime $\alpha = 0.30$ KL (Ratio vs `RTN4`) | Regime $\alpha = 1.00$ KL (Ratio vs `RTN4`) | Regime $\alpha = 1.00$ Held-Out NLL ($\Delta$ vs `RTN4`) |
|---|---:|---:|---:|
| `TIED_GPTQ4` | `0.002915` (`1.0441×`) | `0.016159` (`1.0350×`) | `2.842900` (`+0.00139`) |
| `PQ4_MARGINAL` (no `Q.10`) | `0.002801` (`1.0031×`) | `0.015871` (`1.0165×`) | `2.830273` (`-0.01124`) |
| `TIED_RTN4` (baseline) | `0.002792` (`1.0000×`) | `0.015612` (`1.0000×`) | `2.841512` (`0.00000`) |
| `TIED_FIT16` ($v = 0$ exact) | `0.002623` (`0.9394×`) | `0.014727` (`0.9433×`) | `2.841495` (`-0.00002`, `p=0.417`) |
| **`PQ4_Q10_ALT`** | **`0.002582` (`0.9249×`, `p=0.00295`)** | **`0.014381` (`0.9211×`, `p=0.00972`)** | **`2.834613` (`-0.00690`, `p=0.0212`)** |

*Pure $v \neq 0$ isolation (`PQ4_Q10_ALT` vs. `TIED_FIT16` at $\alpha = 1.00$):* `-3.67%` core-exit MSE $E_H$, `-2.35%` KL, `-0.00688` NLL (`19/24` blocks, Wilcoxon `p = 0.00175`; one-sided exact binomial sign test `p = 0.00331`).

---

## 3. KV-Cache Compaction & Hybrid Causal Cuts (`Qwen3-4B` & `Qwen3.8-27B`)

The Attention Matching baseline is the project’s PG2 run. QuALITY question-level tests are descriptive because questions share articles. For uncertainty, resample distinct articles. See [Chapter 20](ch20.html#sources-and-contributions-for-chapter-20) for the methods and project records.

| Claim ID | Model & Task | Reported results | Paired Significance |
|---|---|---|---|
| `KV-EB-VFREEZE-007` | `Qwen3-4B` `WikiText-103/test` (`4× / 8× / 16×`) | PPL **`11.34 / 11.52 / 12.08`** vs `PA-AM` `12.10/12.61/13.06` & `TopK` `11.76/12.28/12.91` | Beats `PA-AM` `23/24`, `24/24`, `21/24` ($p \le 1.67\times 10^{-6}$) |
| `KV-QUALITY-007b` | `Qwen3-4B` NYU `QuALITY` (179 questions, 20 records, 12 distinct articles, `10×` prefill) | Gnomon PG2 run of AM `35.20%` → `PA-AM` `57.54%` → **`eb_coupled_del_vfreeze` `59.22%`** (Full KV `67.60%`) | `PA-AM` vs PG2 $+22.34$ pp ($p = 4.71\times 10^{-6}$) |
| `KV-HYBRID-CUT-008` | `Qwen3.8-27B` `3:1` Hybrid Causal Cut (`cut=24`, FP32 core) | Live `M_9`: **`83.9% D / 16.1% K`** (`M_8`: `78.3% D / 21.5% K`); Frozen `t=2` KV: **`99.99% D / 0.00% K`** at `+0.00247` nats (`+0.25%` PPL) | `D > K` `20/24` (`M_9`), `22/24` (`M_8`); `Gate 3 ≤ 0.0030` |

**Scope of KV-EB-VFREEZE-007 and the 59.22% result.** These were previously inspected panels. The p-values for the perplexity comparisons use two-sided paired Wilcoxon signed-rank tests on 24 document losses. A baseline injection check recorded a 0.002723 nats difference, above the planned 0.001 threshold and below the implemented 0.01 threshold. The combined method used another injection path. See [Chapter 20](ch20.html) for the scoring units and interpretation.

## 4. A finite message in a frozen decoder

[Chapter 14](ch14.html#can-we-read-a-decoder-s-intermediate-answer) reports `DECODER-MESSAGE-011`. The native swap failed the planned transfer test (40/256). A supervised attention head with marked spans solved 256/256, tying exact table lookup. The separate-chat baseline solved 177/256. Reversing the sentences exposed a separate failure. The [run notes](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/decoder_bridge) include that failure, the example-based repair, controls and intervals.

## 5. When both letters are right and the comparison is wrong

[Chapter 14](ch14.html#can-we-change-one-fact) reports `TWO-BOXES-012`. The selected edit passed 80 of 80 held-out interventions with a matched second letter and 0 of 288 with a conflicting second letter. Of 16 conflict cases tested over all 128 whole-position subsets, eight had no successful subset. [Try the recorded edits](https://localsymmetry.github.io/hidden-information-book/labs/two-boxes.html) or [recheck the data](https://github.com/LocalSymmetry/hidden-information-book/tree/main/labs/boundary). The claim concerns restricted first-token choices on one template.

## 6. The letter and its spelling

[Chapter 14](ch14.html#where-was-the-letter) reports `ROLE-014E`. On 512 new prompts, recomputing coordinate 138 with the other 65 at recipient values under suppression took exact first-token hits from 5 to 401. After trimming spaces they went from 459 to 401. The [drawer lab](labs/feature-role.html) and [technical account](feature-roles.html) separate this sample from the swap and recovery tests.

## 7. Two answers from the same cache

[Chapter 18](ch18.html#what-must-stay-available-until-the-sign-arrives) reports `SIGN-018B`. On the fresh addition families, borrowed values produced both target answers in 105/144 cases, compared with 41/144 for a joint key and value edit. The second expression was supplied. [Inspect the original pairs and the scoring rule](records.html#glimmer-before-the-sign).

*Download raw structured manifest:* [`evidence.json`](evidence.json).
"""
    notes = ROOT / "labs" / "recordings"
    manifest["claims"].extend(json.loads((notes / "summary.json").read_bytes()))
    return md, manifest


# ---------------------------------------------------------------------------
# Page Shell — Gnomon Square Tetrad
# ---------------------------------------------------------------------------

def build_sidebar_html(chapters: list[dict], problem_sets: list[dict], active_slug: str) -> str:
    by_part: dict[int, list[dict]] = {}
    for ch in chapters:
        by_part.setdefault(ch["part_idx"], []).append(ch)
    prob_by_part = {ps["part_idx"]: ps for ps in problem_sets}

    parts_html = []
    home_cls = "nav-link active" if active_slug == "index.html" else "nav-link"
    parts_html.append(f'<a class="{home_cls}" href="index.html"><strong>Preface &amp; Reading Tracks</strong></a>')
    guide_cls = "nav-link active" if active_slug.startswith(("glossary", "guide")) else "nav-link"
    parts_html.append(f'<a class="{guide_cls}" href="glossary.html"><strong>Illustrated glossary</strong></a>')

    for pidx, pnum, ptitle, _ in PART_FILES:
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
        ("appendix.html", "Appendix · Toolkit & Glossary"),
        ("sources.html", "Sources & Contributions"),
        ("theorems.html", "Formal Theorem & Lean Index"),
        ("negative-results.html", "Negative Results & Failed Gates"),
        ("evidence.html", "Empirical Evidence Ledger"),
    ]
    hub_lis = []
    for slug, lbl in hubs:
        cls = "nav-link active" if slug == active_slug else "nav-link"
        hub_lis.append(f'<li><a class="{cls}" href="{slug}">{html.escape(lbl)}</a></li>')
    parts_html.append(f'<div class="nav-part"><div class="nav-part-title">Reference Hubs</div><ul>{"".join(hub_lis)}</ul></div>')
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
    the kicker, reading meta and opening_html (title, subtitle, badge row) are wrapped in
    header.ch-open with the dial first; body_html follows the header."""
    sidebar = build_sidebar_html(chapters, problem_sets, active_slug)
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
    read_html = f'<div class="read-meta">Estimated reading time: ~{read_min} min · Second Edition · Gnomon Series</div>' if read_min else ""
    open_tag = f'<header class="ch-open">{dial}' if dial else ""
    close_tag = "</header>" if dial else ""
    figure_assets = ""
    if '<figure ' in body_html:
        figure_assets = '\n  <link rel="stylesheet" href="assets/figures.css">'
    if 'data-experiment="' in body_html:
        figure_assets += '\n  <script defer src="assets/figures.js"></script>'
    if active_slug.startswith(("ch", "guide", "glossary")):
        figure_assets += '\n  <link rel="stylesheet" href="assets/guides.css">'
        figure_assets += '\n  <script defer src="assets/guides.js"></script>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light" data-font="serif">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} — Hidden Information</title>
  <meta name="description" content="{html.escape(meta_desc)}">
  <link rel="stylesheet" href="assets/vendor/type/type.css">
  <link rel="stylesheet" href="assets/style.css">{figure_assets}
  <link rel="stylesheet" href="assets/vendor/katex/katex.min.css">
  <script defer src="assets/vendor/katex/katex.min.js"></script>
  <script defer src="assets/vendor/katex/auto-render.min.js"></script>
  <script defer src="assets/book.js"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="icon-btn" id="menu-toggle" aria-label="Toggle table of contents">☰</button>
      <a class="brand" href="index.html">{MINI_GNOMON_ICON}<span class="brand-text">Hidden Information</span><span class="brand-ed">2ND ED.</span></a>
    </div>
    <div class="topbar-right">
      <div class="search-box">
        <input type="search" id="search-input" placeholder="Search… (/)" aria-label="Search book">
        <div id="search-results" class="search-results" hidden></div>
      </div>
      <button type="button" class="icon-btn" id="font-toggle" title="Toggle STIX serif / sans typography">Aa</button>
      <button type="button" class="icon-btn" id="theme-toggle" title="Toggle light / dark theme">◐</button>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar" id="sidebar" aria-label="Table of Contents">
      <div class="sidebar-inner">
        {sidebar}
      </div>
    </aside>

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
        <div><a href="theorems.html">Theorem Index</a> · <a href="negative-results.html">Negative Results</a> · <a href="evidence.html">Evidence Ledger</a> · <a href="appendix.html">Appendix</a></div>
      </footer>
    </main>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CSS & JS Assets — Official Gnomon 'Square Tetrad'
# ---------------------------------------------------------------------------

STYLE_CSS = """/* Hidden Information — Gnomon 'Square Tetrad' Open-Web Textbook Stylesheet.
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
.page-kicker, .card-kicker, .badge, .problem-id, .problem-diff, thead th,
.proof-drawer summary, .solution-drawer summary, .nav-part-title, .pager-dir,
.track-tag, h5, .brand-ed, .prob-tag, .code-head, .mast-cap {
  font-family: var(--font-serif);
  font-variant-caps: all-small-caps;
  font-variant-numeric: lining-nums;
  letter-spacing: 0.06em;
  font-weight: 400;
  text-transform: none;
}
[data-font="sans"] :is(.page-kicker, .card-kicker, .badge, .problem-id, .problem-diff, thead th,
.proof-drawer summary, .solution-drawer summary, .nav-part-title, .pager-dir, .track-tag, h5, .brand-ed,
.prob-tag, .code-head, .mast-cap) { font-family: var(--font-sans); }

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
.ch-open > .badge-bar { margin-bottom: 0; }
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

/* Masthead on index.html */
.mast { border-bottom: var(--hair) solid var(--rule); padding: 4px 0 var(--m); margin-bottom: var(--m); }
.mast-grid { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(0, 0.85fr); gap: var(--m); align-items: center; }
.mast h1 { font-size: clamp(2.4rem, 5vw, 3.35rem); line-height: 1.02; margin: 8px 0 8px; }
.mast-lede { font-size: 1.18rem; line-height: 1.42; font-style: italic; color: var(--ink); margin: 0 0 12px; }
.mast-desc { font-size: 16px; color: var(--slate); margin: 0 0 14px; }
.mast-fig { margin: 0; }
.mast-fig svg { width: 100%; max-width: 240px; height: auto; display: block; margin: 0 auto; }
.mast-cap { font-size: 14px; color: var(--slate); margin-top: 8px; line-height: 1.45; text-align: center; }

/* Status badges: the fill and the word travel together; no slab of letterspaced capitals */
.badge-bar { display: flex; flex-wrap: wrap; gap: 6px 8px; margin: 14px 0 20px; }
.badge {
  display: inline-block; font-size: 16px; line-height: 1.3;
  padding: 1px 8px 2px; border-radius: 0; white-space: nowrap;
}
.badge-formal  { background: var(--petrol-3); color: #FFFFFF; }
.badge-proved  { background: var(--petrol-1); color: #FFFFFF; }
.badge-checked { background: var(--petrol-2); color: #FFFFFF; }
.badge-open    { background: var(--yellow); color: #001A20; }
.badge-refuted { background: var(--red-orange-fill); color: #FFFFFF; }
.badge-theirs  { background: var(--paper); color: var(--violet); box-shadow: inset 0 0 0 var(--hair) var(--violet); }
/* Not a status: counts, scope and notes wear a neutral label, never a ladder fill */
.badge-note    { background: var(--mist); color: var(--slate); }

/* Cards: fields, not frames */
.tldr-card {
  background: var(--mist); border: 0; border-radius: 0;
  padding: 14px 20px 10px; margin: var(--m) 0; min-width: 0; max-width: 100%;
}
.card-kicker { font-size: 16px; color: var(--ink); margin-bottom: 6px; }
.tldr-card ul { margin: 4px 0 0; padding-left: 18px; }
.tldr-card li { margin-bottom: 6px; font-size: 16.5px; }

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

/* Code: monospace lives here and only here */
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
.katex-display > .katex { max-width: none; white-space: nowrap; }
.math-inline { overflow-wrap: normal; }

/* Track cards on the index: a firm top rule, no box */
.track-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: var(--m) 20px; margin: var(--m) 0; }
.track-card {
  display: block; text-decoration: none; color: var(--ink); background: transparent;
  border: 0; border-top: var(--firm) solid var(--ink); border-radius: 0; padding: 10px 0 4px;
}
.track-card:hover { background: var(--mist); }
.track-tag { font-size: 16px; color: var(--slate); }
.track-card h4 { margin: 4px 0 6px; font-size: 17px; font-style: normal; color: var(--ink); }
.track-card p { margin: 0; font-size: 15px; color: var(--slate); line-height: 1.45; }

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

  .tldr-card, .theorem-box, .problem-card { position: relative; }
  .tldr-card .card-kicker, .problem-meta {
    position: absolute; left: calc(-1 * (var(--margin-col) + var(--gap-col))); width: var(--margin-col);
    text-align: right;
  }
  .tldr-card .card-kicker { top: 14px; }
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
  .sidebar.open { margin-left: 0; }
  .sidebar.collapsed { margin-left: -304px; }
  #search-input { width: 148px; }
  .content { padding: 22px 16px 48px; }
  .mast-grid { grid-template-columns: 1fr; }
  .mast-fig svg { max-width: 200px; }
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
  .tldr-card, .sidebar-note, .example-box, .warning-box { padding-left: 14px; padding-right: 14px; }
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
  .proof-drawer, .solution-drawer, .problem-card { break-inside: avoid; }
  .ch-open { break-inside: avoid; }
  .dial { width: 1.25in; }
  .d-shadow { stroke: #001A20; }
  .d-ch { fill: #001A20; }
  .dial-svg .d-band { fill: #E2B500; stroke: #001A20; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
}
"""

BOOK_JS = """// Hidden Information — Gnomon Static Book UX (KaTeX, Theme/Font, Sidebar, Client Search, Copy Code)
(function () {
  const htmlEl = document.documentElement;
  const savedTheme = localStorage.getItem("hi-theme");
  const savedFont = localStorage.getItem("hi-font");
  if (savedTheme) htmlEl.setAttribute("data-theme", savedTheme);
  if (savedFont) htmlEl.setAttribute("data-font", savedFont);

  document.addEventListener("DOMContentLoaded", function () {
    // 1. Render KaTeX safely
    if (typeof renderMathInElement === "function") {
      renderMathInElement(document.body, {
        ignoredClasses: ["book-figure", "experiment"],
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false,
        strict: false
      });
    }

    // 2. Theme & Font toggles
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        htmlEl.setAttribute("data-theme", nxt);
        localStorage.setItem("hi-theme", nxt);
      });
    }
    const fontBtn = document.getElementById("font-toggle");
    if (fontBtn) {
      fontBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-font") === "sans" ? "serif" : "sans";
        htmlEl.setAttribute("data-font", nxt);
        localStorage.setItem("hi-font", nxt);
      });
    }

    // 3. Sidebar toggle (and auto-close on outside click on mobile)
    const menuBtn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    if (menuBtn && sidebar) {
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
      searchInput.addEventListener("input", async function () {
        const q = searchInput.value.trim().toLowerCase();
        if (q.length < 2) {
          searchBox.hidden = true;
          searchBox.innerHTML = "";
          return;
        }
        const docs = await loadIndex();
        const terms = q.split(/\\s+/).filter(Boolean);
        const hits = [];
        for (const d of docs) {
          const hay = (d.title + " " + d.subtitle + " " + d.text).toLowerCase();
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
  title     = {Hidden Information: What Data, Neural Networks, and Transformers Can See -- and What They Cannot},
  author    = {{LocalSymmetry / Gnomon Research Series}},
  edition   = {2nd, revision 2.1.12},
  year      = {2026},
  month     = {December},
  url       = {https://localsymmetry.github.io/hidden-information-book/}
}"""

CITATION_CFF = """cff-version: 1.2.0
message: "If you cite this open-web book or its accompanying laboratories, please use the metadata below."
title: "Hidden Information: What Data, Neural Networks, and Transformers Can See — and What They Cannot"
authors:
  - name: "LocalSymmetry / Gnomon Research Series"
version: "2.1.12"
date-released: "2026-12-20"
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

DEPLOY_README = """# Deploying *Hidden Information* to GitHub Pages (`github.io`)

This static GitHub Pages release uses Gnomon's *Square Tetrad* system, local KaTeX and fonts, eleven chapter diagrams, eight interactive figures, 24 practice problems with collapsible worked solutions, client-side `search-index.json` and machine-readable `evidence.json`.
"""


def main() -> None:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "scripts" / "vendor", ASSETS_DIR / "vendor", dirs_exist_ok=True)
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8", newline="\n")
    (ASSETS_DIR / "style.css").write_text(STYLE_CSS, encoding="utf-8", newline="\n")
    (ASSETS_DIR / "book.js").write_text(BOOK_JS, encoding="utf-8", newline="\n")
    for filename in ("figures.css", "figures.js", "labs.css", "guides.css", "guides.js"):
        shutil.copyfile(ROOT / "scripts" / filename, ASSETS_DIR / filename)
    lab_dir = SITE_DIR / "labs"
    lab_dir.mkdir(exist_ok=True)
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
    linear_seq: list[tuple[str, str]] = [("index.html", "Preface & Reading Tracks")]
    for pidx, _, _, _ in PART_FILES:
        for ch in [c for c in chapters if c["part_idx"] == pidx]:
            linear_seq.append((ch["slug"], f"Chapter {ch['num']} — {ch['title']}"))
        ps = prob_by_part[pidx]
        linear_seq.append((ps["slug"], ps["title"]))
    linear_seq.extend([
        ("appendix.html", "Appendix — Toolkit & Glossary"),
        ("sources.html", "Sources & Contributions"),
        ("theorems.html", "Formal Theorem & Lean Index"),
        ("negative-results.html", "Negative Results & Failed Gates"),
        ("evidence.html", "Empirical Evidence Ledger"),
    ])
    seq_pos = {slug: i for i, (slug, _) in enumerate(linear_seq)}

    def prev_next(slug: str) -> tuple[tuple[str, str] | None, tuple[str, str] | None]:
        idx = seq_pos[slug]
        pv = linear_seq[idx - 1] if idx > 0 else None
        nx = linear_seq[idx + 1] if idx + 1 < len(linear_seq) else ("index.html", "Back to Book Home")
        return pv, nx

    # 1. Build Index / Landing Page (Gnomon Masthead + 1+3+5+7+9 Mark + Roadmap + Tracks + Preface)
    preface_raw = (BOOK_DIR / "00_PREFACE_AND_TOC.md").read_text(encoding="utf-8")
    preface_part = preface_raw.split("## Table of Contents")[0].strip()
    preface_lines = preface_part.splitlines()
    pref_start = next((idx for idx, l in enumerate(preface_lines) if l.startswith("## Preface")), 0)
    introduction, reading = "\n".join(preface_lines[pref_start:]).split("## Four Reading Tracks", 1)
    preface_body_html = md_to_html(introduction.strip().removesuffix("---").rstrip())
    # The linked cards below cover the same four routes as the manuscript's table.
    how_to_read = md_to_html("## How Every Chapter Works" + reading.split("## How Every Chapter Works", 1)[1])

    index_body = f"""
    <header class="mast">
      <div class="mast-grid">
        <div>
          <div class="page-kicker">LocalSymmetry · Gnomon Research Series · Second Edition</div>
          <h1>Hidden Information</h1>
          <p class="mast-lede">What Data, Neural Networks, and Transformers Can See — and What They Cannot.</p>
          <p class="mast-desc">A free, practitioner-first mathematical guide assuming strictly <strong>linear algebra, calculus, probability, and statistics</strong> — from SQL fibers and fault-tolerant probes to the General Activation Structure Theorem, attention-sink quantization, looped computation, and Transformer KV-cache compression.</p>
          <div class="badge-bar">
            <span class="badge {NOTE_BADGE}">21 CHAPTERS · 6 PARTS</span>
            <span class="badge {NOTE_BADGE}">SELECTED LEAN PROOFS</span>
            <span class="badge {NOTE_BADGE}">24 PRACTICE PROBLEMS</span>
            <span class="badge {NOTE_BADGE}">NEGATIVE RESULTS FIRST</span>
          </div>
        </div>
        <figure class="mast-fig">
          {masthead()}
          <figcaption class="mast-cap">The yellow L adds nine tiles.<br>4² + 9 = 5²</figcaption>
        </figure>
      </div>
    </header>

    <p>Need a reminder? The <a href="glossary.html">illustrated glossary</a> follows all 21 chapters.
    Start with <a href="guide01.html#fiber">a fiber</a> or <a href="guide07.html">compare five activation curves</a>.</p>
    <h2 id="interactive-figures">The Six Parts &amp; Their Interactive Figures</h2>
    {roadmap(PART_FIGURES, part_spans(chapters))}

    {preface_body_html}

    <h2 id="reading-tracks"><span id="four-reading-tracks-start-where-your-problem-lives">Choose Your Reading Track</span></h2>
    <div class="track-grid">
      <a class="track-card" href="ch01.html">
        <div class="track-tag">Track 1 · Data &amp; Analytics</div>
        <h4>Data &amp; Feature Pipelines</h4>
        <p>Chapters 1–6, then 13–14. Fix silent SQL loss, join fanout, distribution shift, coded sensor banks, and noisy design matrices.</p>
      </a>
      <a class="track-card" href="ch07.html">
        <div class="track-tag">Track 2 · Deep Learning</div>
        <h4>Activations &amp; Training</h4>
        <p>Chapters 1, 4, 6–14. Master ReLU vs. Sigmoid vs. GELU vs. SwiGLU, outlier dominance, Riccati dynamics, and 4-gate certification.</p>
      </a>
      <a class="track-card" href="ch15.html">
        <div class="track-tag">Track 3 · LLM Systems</div>
        <h4>Quantization &amp; Loops</h4>
        <p>Chapters 1, 6, 10, 14–18. Gauge falsification, the 0.0004% attention-sink rescue, MILP regret, equal-storage paired codebooks, and finite loop depth.</p>
      </a>
      <a class="track-card" href="ch19.html">
        <div class="track-tag">Track 4 · Full Climax</div>
        <h4>KV-Cache Compression</h4>
        <p>Chapters 1–21 end to end. Smooth virtual slots, prior-anchored dual-ridge, GQA empirical Bayes, 3:1 hybrid cuts, and the exact needle floor.</p>
      </a>
    </div>

    {how_to_read}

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

    <h2 id="cite">Cite This Book</h2>
    <div class="code-wrap">
      <div class="code-head"><span class="code-lang">BibTeX</span><button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button></div>
      <pre><code>{html.escape(BIBTEX)}</code></pre>
    </div>
    """

    pv, nx = prev_next("index.html")
    index_html = render_page(
        title="Home & Preface",
        meta_desc="A practitioner's mathematical guide to hidden information, activation geometry, quantization, looped transformers, and KV-cache compression.",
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
        "title": "Preface & Reading Tracks",
        "subtitle": "Book home, 6-part roadmap, 4 reading tracks, citation",
        "text": strip_plain_text(preface_part)[:2500],
    })

    search_docs.extend([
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

    # 2. Build All 21 Chapter Pages
    for ch in chapters:
        pv, nx = prev_next(ch["slug"])
        part_banner = ""
        if ch["part_intro"]:
            intro_lines = [l for l in ch["part_intro"].splitlines() if not l.startswith("# ") and l.strip() != "---"]
            if intro_lines:
                part_banner = f'<div class="callout"><strong>{html.escape(ch["part_num"])} — {html.escape(ch["part_title"])}:</strong> {md_to_html(chr(10).join(intro_lines))}</div>'

        # The opening block (part banner, title, subtitle, leading badge row) goes in the
        # chapter-opening header; the rest of the chapter follows it.
        badges_md, rest_md = split_leading_badges(ch["body_md"])
        badges_html = md_to_html(badges_md) if badges_md else ""
        rest_html = md_to_html(rest_md)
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
            if not title.endswith("?"):
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
            search_docs.append({"slug": ch["slug"] + "#" + slug, "title": title,
                                "subtitle": "Chapter " + str(ch["num"]), "text": ch["title"]})
        ch_opening = (
            f"{part_banner}"
            f"<h1>Chapter {ch['num']} — {html.escape(ch['title'])}</h1>"
            f"<h3>{_inline_md(ch['subtitle'])}</h3>"
            f"{badges_html}"
        )
        guide = guides[ch["num"]]
        ch_html_body = (guide.heading() + '<div class="chapter-text">' + rest_html + '</div>'
                        + guide.chapter_glossary(_inline_md))
        page_html = render_page(
            title=f"Chapter {ch['num']}: {ch['title']}",
            meta_desc=f"{ch['title']} — {ch['subtitle']}",
            active_slug=ch["slug"],
            chapters=chapters,
            problem_sets=problem_sets,
            body_html=ch_html_body,
            prev_link=pv,
            next_link=nx,
            kicker=f"{ch['part_num']} · {ch['part_title']}",
            read_min=ch["read_min"],
            dial=dial_html(chapters, chapter=ch["num"]),
            opening_html=ch_opening,
        )
        (SITE_DIR / ch["slug"]).write_text(page_html, encoding="utf-8", newline="\n")
        # Give matches their own target, even when two figures share a chapter.
        for kind, key in re.findall(r"<!--\s*(FIG|EXPLORE):(\w+)\s*-->", ch["body_md"]):
            fig = FIGURES[key] if kind == "FIG" else INTERACTIVE[key]
            search_docs.append({
                "slug": f"{ch['slug']}#fig-{key}",
                "title": f"Figure {fig.number} · {fig.question}",
                "subtitle": "Diagram" if kind == "FIG" else "Interactive figure",
                "text": fig.takeaway if kind == "FIG" else fig.example,
            })
        search_docs.append({
            "slug": ch["slug"],
            "title": f"Ch. {ch['num']}: {ch['title']}",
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
            f'<span class="badge {NOTE_BADGE}">4 GRADED PROBLEMS (★ → ★★★★)</span>'
            f'<span class="badge {NOTE_BADGE}">NUMERICALLY VERIFIED SOLUTIONS</span>'
            f'</div>'
        )
        ps_body = md_to_html(ps["body_md"])
        page_html = render_page(
            title=ps["title"],
            meta_desc=f"{ps['title']} — {ps['subtitle']}",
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

    # 4. Build 5 Reference Hubs (Appendix, Sources, Theorems, Negative Results, Evidence)
    app_md = (BOOK_DIR / "APPENDIX_TOOLKIT_AND_GLOSSARY.md").read_text(encoding="utf-8")
    thm_md = re.sub(r"Ch\. (\d+), Theorem \1\.(\d+)\b",
                    lambda m: f"[{m[0]}](ch{int(m[1]):02d}.html#theorem-{m[1]}-{m[2]})",
                    build_theorems_md())
    neg_md = build_negative_results_md()
    ev_md, ev_manifest = build_evidence_md_and_json()
    (SITE_DIR / "evidence.json").write_text(json.dumps(ev_manifest, indent=2), encoding="utf-8", newline="\n")

    hubs = [
        ("appendix.html", "Appendix — Toolkit & Glossary", app_md),
        ("sources.html", "Sources & Contributions", (BOOK_DIR / "SOURCES.md").read_text(encoding="utf-8")),
        ("theorems.html", "Formal Theorem & Lean Index", thm_md),
        ("negative-results.html", "Negative Results & Failed Gates", neg_md),
        ("evidence.html", "Empirical Evidence Ledger", ev_md),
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
            kicker="Reference Hub",
        )
        (SITE_DIR / slug).write_text(pg, encoding="utf-8", newline="\n")
        search_docs.append({
            "slug": slug,
            "title": title,
            "subtitle": "Reference Hub",
            "text": strip_plain_text(md_txt),
        })

    notes = ROOT / "labs" / "recordings"
    detail = (notes / "Feature-Roles.md").read_text(encoding="utf8")
    lean = (notes / "Lean-scope.md").read_text(encoding="utf8")
    lean = lean.replace("(Role.lean)", "(#lean-source)")
    proof_source = html.escape((notes / "Role.lean").read_text(encoding="utf8"))
    role_page = render_page(title="Feature roles", meta_desc="Five Qwen samples and a finite recovery theorem",
        active_slug="feature-roles.html", chapters=chapters, problem_sets=problem_sets,
        body_html='<nav><a href="ch14.html#where-was-the-letter">Chapter 14</a> · <a href="labs/feature-role.html">Drawer experiment</a></nav>'
                  + md_to_html(detail) + md_to_html(lean.replace("# A Lean check", "## A Lean check", 1))
                  + f'<details id="lean-source"><summary>Read the Lean source</summary><pre><code>{proof_source}</code></pre></details>',
        prev_link=("ch14.html#where-was-the-letter","Chapter 14"), next_link=("records.html","Recorded experiments"), kicker="Research note · Chapter 14")
    (SITE_DIR / "feature-roles.html").write_bytes(role_page.encode())
    search_docs.extend([
        dict(slug="feature-roles.html", title="Which part of the answer?", subtitle="Qwen · full study", text=strip_plain_text(detail)),
        dict(slug="labs/feature-role.html", title="What did the neuron change?", subtitle="Recorded drawer experiment", text="Qwen whitespace, spelling, letter identity and a four-row matching exercise.")
    ])


    records = (notes / "README.md").read_text(encoding="utf8")
    filenames = {
        "Qwen and the four-row problem": "qwen.json",
        "Three finite commands": "cube.json",
        "Glimmer before the sign": "glimmer.json",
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
    record_page = render_page(title="Recorded experiments", meta_desc="Qwen, finite commands and Glimmer",
        active_slug="records.html", chapters=chapters, problem_sets=problem_sets, body_html=record_html,
        prev_link=("ch14.html#where-was-the-letter", "Chapter 14"), next_link=("evidence.html", "Evidence ledger"), kicker="Data notes")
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

    index_data = json.dumps(search_docs, ensure_ascii=False)
    (SITE_DIR / "search-index.json").write_bytes(index_data.encode())
    (ASSETS_DIR / "local-index.js").write_bytes(("window.localBookIndex=" + index_data + ";\n").encode())
    lab_count = len(list(lab_dir.glob("*.html")))
    total_pages = len(chapters) + len(problem_sets) + 8 + lab_count + len(guides) + 1
    print(f"BUILT GNOMON STATIC GITHUB.IO SITE: {SITE_DIR}")
    print(f"Pages: {total_pages} HTML files ({len(chapters)} chapters, {len(guides)} guides, glossary, "
          f"{len(problem_sets)} practice sets, 8 home/hubs and {lab_count} labs) | search-index: {len(search_docs)} docs")


if __name__ == "__main__":
    main()
