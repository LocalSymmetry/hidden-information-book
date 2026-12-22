"""Chapter outlines and a visual index, both in manuscript order."""

import re
from html import escape

from activation_atlas import PATTERNS, PROBES
from interactive_figures import FIGURES as EXPERIMENTS
from interactive_figures import PART_FIGURES
from svg_figures import FIGURES, thumbnail


def heading_id(text: str) -> str:
    """Keep the section anchors used by the earlier web edition."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def list_figures(md: str):
    for kind, key in re.findall(r"<!--\s*(FIG|EXPLORE):(\w+)\s*-->", md):
        yield key, FIGURES[key] if kind == "FIG" else EXPERIMENTS[key]


def is_interactive(key: str) -> bool:
    return key in EXPERIMENTS or "data-visual=" in FIGURES[key].body


def outline(ch: dict, inline) -> str:
    md = re.sub(r"```.*?```", "", ch["body_md"], flags=re.DOTALL)
    headings = re.findall(r"^(#{3,4}) (.*)$", md, flags=re.M)
    hierarchy = any(len(depth) == 3 for depth, _ in headings)
    sections = []
    for depth, text in headings:
        sub = ' class="sub"' if hierarchy and len(depth) == 4 else ""
        label = text.split(" for Chapter ")[0] if text.startswith("Sources and contributions") else text
        sections.append(f'<li{sub}><a href="#{heading_id(text)}">{inline(label)}</a></li>')
    figures = "".join(
        f'<li><a href="#fig-{key}"><b>{fig.number}</b> {escape(fig.question)}</a></li>'
        for key, fig in list_figures(md)
    )
    scope = "study" if ch.get("study") else "chapter"
    return f"""<details class="outline"><summary>In this {scope}</summary>
      <nav aria-label="Chapter sections and figures">
        <ol class="outline-figures">{figures}</ol>
        <ol>{"".join(sections)}</ol>
        <a href="part{ch["part_idx"]}-problems.html">{ch["part_num"]} practice problems</a>
      </nav></details>"""


# Each preview uses the proportions and marks of its own drawing. Green is the
# first curve, violet the second. Yellow marks a selected point or a new reading.
def preview(key: str) -> str:
    if key in PART_FIGURES:
        return thumbnail(key)
    paths = {
        "activation_reference": (
            "M2 4H20M2 12H25M2 20H16M2 28H25M2 36H22",
            "M56 20L32 6V34Z M28 20L52 6V34Z",
        ),
        "turn_triangles": ("M50 20L23 4V36Z", "M14 20L41 4V36Z", "M6 35L58 5"),
        "box_grid": ("M19 5L50 36", "M29 5L50 26M19 36h1"),
        "shear_paths": ("M2 36L32 4L62 36", "M2 36L12 26L22 36L32 26L42 36L52 26L62 36", "M2 20H62"),
        "message_trees": (
            "M3 35L9 20L15 35M19 35L25 20L31 35M9 20L17 5L25 20",
            "M39 35L44 26L54 17L61 35M44 26L49 35M54 17L56 35",
        ),
        "read_graphs": ("M3 6L17 20L31 6M17 20V35", "M35 28L43 10L51 28L61 10"),
        "cache_corners": ("M6 5H21V35H6Z", "M44 5L33 35H55Z"),
        "key_projection": ("M6 22H58", "M40 5V35", "M8 34L54 6"),
        "grouped_queries": ("M5 8H14M13 16H22M21 24H30M29 32H38", "M40 7H49M40 14H49M50 24H59M50 31H59"),
        "river_table": ("M4 4L32 32", "M38 16H54V32", "M4 32H32M4 32V4M38 32H61M38 32V8"),
        "fig01_fibers": ("M2 12H28M2 27H5", "M36 12H39M36 27H62"),
        "fig02_sandwich": ("M3 12L61 12", "M3 12L61 32"),
        "order_area": ("M13 35H51V5", "M13 35V5H51", "M13 35L51 5"),
        "parity_readers": ("M15 35L49 5", "", "M15 5H49V35H15Z"),
        "fig03_codes_svd": ("M4 20H28M16 8V32", "M36 20H60M48 8V32"),
        "fig04_activations": ("M3 29H31L58 5", "M3 29C28 29 34 5 58 5", "M31 3V37"),
        "geometry": ("M50 20L23 4V36Z", "M14 20L41 4V36Z"),
        "same_radius": ("M14 20H50", "M32 2V38"),
        "geometry_key": ("M3 28L27 12", "M39 25L56 8M35 29L32 32"),
        "ray_wall": ("M54 3L32 20 54 37", "M14 20L41 4V36Z"),
        "fig05_outliers_rmsnorm": ("M4 20H28V10", "M4 35H56V25"),
        "hinge_sweep": ("M3 34H61", "M16 34L32 5 48 34", "M32 5V34"),
        "learning_modes": ("M3 9C16 9 11 34 28 34H61", "M3 6H38C55 6 45 34 61 34", "M3 4H61"),
        "slow_modes": ("M3 34C22 34 7 5 28 5H61", "M3 34H33C46 34 38 23 61 23"),
        "drawers": ("M4 5H28V35H4ZM4 15H28M4 25H28", "M36 5H60V35H36ZM36 15H60M36 25H60"),
        "reader_angle": ("M10 20L53 4", "M10 20L53 36", "M4 20H60M53 4V36"),
        "quantizer_grid": ("M4 11H60M4 29H60", "M38 5L32 11M45 23L49 29", "M23 4V36M41 4V36"),
        "fig06_attention_sink": ("M4 10H59M4 26H51", "M4 15H49M4 31H56"),
        "fig07_loops_horizon": ("M3 6C9 23 19 31 60 31", "M3 6C13 36 24 37 60 11"),
        "signs": ("M6 13H27M16.5 3V23M37 13H58", "M8 33H55"),
        "signed_writes": ("M3 6H60M3 15H60M3 24H60M48 33H60", "M7 6H24M32 15H48M5 24H18"),
        "probability_chord": ("M4 33L60 22", "M4 33Q30 -18 60 22", "M31 5V28"),
        "mass_room": ("M4 5H59M4 15H40M4 25H20M4 35H7","M49 10V34","M34 19V35"),
        "fig08_kv_axes": ("M5 6L43 20 5 34", "M43 20H60"),
        "cache_swap": ("M4 9H45M4 20H32M4 31H18", "M45 9H60M32 20H60M18 31H60"),
    }
    if key == "activation_atlas":
        marks = "".join(
            f'<rect x="{8 + 10 * c}" y="{2 + 3 * r}" width="8" height="2.3" stroke="none" '
            f'fill="var(--{"rule" if name in probe.cancellations else "green"})"/>'
            for c, name in enumerate(PATTERNS)
            for r, probe in enumerate(PROBES)
        )
    else:
        width = 5 if key in {"fig01_fibers", "cache_swap"} else 2.4
        marks = "".join(
            f'<path d="{d}" stroke="var(--{color})" stroke-width="{width if i < 2 else 1.2}"'
            + (' stroke-dasharray="3 2"' if i == 2 else "")
            + "/>"
            for i, (color, d) in enumerate(zip(("green", "violet", "slate"), paths[key]))
            if d
        )
    if key in {"geometry", "same_radius", "turn_triangles"}:
        marks += '<circle r="18" cx="32" cy="20" stroke-width=".75" stroke="var(--slate)"/>'
    if key == "geometry_key":
        marks += '<circle cx="46" cy="20" r="17"/><circle cx="46" cy="20" r="9"/>'
    dots = {
        "cache_corners": [(6, 5), (21, 5), (6, 35), (21, 35), (44, 5), (33, 35), (55, 35)],
        "key_projection": [(40, 5), (40, 35)],
        "read_graphs": [(3, 6), (17, 20), (31, 6), (17, 35), (35, 28), (43, 10), (51, 28), (61, 10)],
        "fig02_sandwich": [(3, 12), (61, 12), (61, 32)],
        "parity_readers": [(15, 5), (15, 35), (49, 5), (49, 35)],
        "river_table": [(11, 11), (46, 16)],
        "fig03_codes_svd": [(4, 20), (28, 20), (16, 8), (16, 32), (36, 20), (60, 20), (48, 8), (48, 32)],
        "ray_wall": [(50, 20)],
        "fig05_outliers_rmsnorm": [(28, 10), (56, 25)],
        "hinge_sweep": [(24, 19.5)],
        "quantizer_grid": [(32, 11), (49, 29)],
        "reader_angle": [(53, 4), (53, 36)],
        "fig07_loops_horizon": [(25, 27)],
        "fig08_kv_axes": [(5, 6), (5, 34), (43, 20)],
    }
    marks += "".join(
        f'<circle cx="{x}" cy="{y}" r="3" fill="var(--yellow)" stroke="var(--ink)"/>'
        for x, y in dots.get(key, ())
    )
    return f'<svg viewBox="0 0 64 40" fill="none" stroke="var(--green)" aria-hidden="true">{marks}</svg>'


def figure_directory(chapters: list[dict]) -> str:
    parts = {}
    for ch in chapters:
        topic = (ch["part_idx"], ch["part_num"], ch["part_title"])
        for key, fig in list_figures(ch["body_md"]):
            kind = " · Interactive" if is_interactive(key) else ""
            if ch.get("study"):
                kind += f' · Study {ch["study"]}'
            parts.setdefault(topic, []).append(f'''<li><a href="{ch["slug"]}#fig-{key}">
                {preview(key)}<span><span class="track-tag">Figure {fig.number}{kind}</span>
                {escape(fig.question)}</span></a></li>''')
    links = " ".join(f'<a href="#part-{idx}">{name}</a>' for idx, name, _ in parts)
    groups = "".join(
        f'<h2 id="part-{idx}">{name} · {escape(title)}</h2><ul>{"".join(rows)}</ul>'
        for (idx, name, title), rows in parts.items()
    )
    return f"""<h1>Figures by chapter</h1>
    <p>Each drawing opens at its place in the book. To compare the probes on a single pattern,
    start with <a href="ch08.html#fig-activation_atlas">the table in Chapter 8</a>.</p>
    <nav class="figure-parts" aria-label="Skip to a part">{links}</nav>
    <nav class="figure-index" aria-label="Figures">{groups}</nav>"""


def river_illustration(markdown, cells, render) -> str:
    """Read the measurements from the manuscript. Print always shows the full report."""
    before, rest = markdown.split("\n\n|", 1)
    table, after = rest.split("\n\n", 1)
    titles, _, *rows = table.splitlines()
    head = "".join(f'<th scope="col">{escape(title)}</th>' for title in cells(titles))
    body = []
    for row in rows:
        day, mean, rose, readings = cells(row)
        a, b = (int(v) for v in readings.split(" to "))
        color = "green" if b > a else "violet"
        y, z = 44 - 5 * a, 44 - 5 * b
        drawing = f'''<svg class="river-plot" width="90" height="48" viewBox="0 0 90 48" aria-hidden="true">
          <path d="M5 24H85" stroke="var(--slate)" stroke-dasharray="3 3"/>
          <path d="M8 {y}L82 {z}" stroke="var(--{color})" stroke-width="2.5"/>
          <circle cx="8" cy="{y}" r="4" fill="var(--{color})"/>
          <circle cx="82" cy="{z}" r="4" fill="var(--{color})"/></svg>'''
        body.append(f'''<tr>
            <th scope="row">{escape(day)}</th><td>{escape(mean)}</td>
            <td class="river-bit"><span>{escape(rose)}</span></td>
            <td class="river-pair"><span>{a}<span class="inline-head"> to </span>{drawing}{b}</span></td>
          </tr>''')
    return f'''{render(before)}
    <fieldset class="river-view">
      <legend class="inline-head">What does the database keep?</legend>
      <label><input type="radio" name="report" value="mean" checked>Mean only</label>
      <label><input type="radio" name="report" value="bit">Add one bit</label>
      <label><input type="radio" name="report" value="both">Both readings</label>
    </fieldset>
    <div class="table-wrap"><table class="river-log" aria-label="River depth in feet">
      <thead><tr>{head}</tr></thead>
      <tbody>{"".join(body)}</tbody>
    </table></div>
    {render(after)}'''


def reading_tracks(markdown, cells, inline, render) -> str:
    """Give each practical test its own picture from the linked figure."""
    intro, table = markdown.rsplit("\n\n", 1)
    titles, _, *rows = table.splitlines()
    head, check, path = cells(titles)
    items = []
    for row in rows:
        work, experiment, chapters = cells(row)
        key = re.search(r"#fig-(\w+)\)", experiment)[1]
        items.append(f"""<tr role="row">
          <th role="rowheader" scope="row"><span>{preview(key)}{inline(work)}</span></th>
          <td role="cell">{inline(experiment)}</td>
          <td role="cell"><span class="inline-head" aria-hidden="true">{escape(path)} </span>{inline(chapters)}</td>
        </tr>""")
    return f"""{render(intro)}
        <table role="table" class="track-list" aria-labelledby="reading-tracks">
          <thead role="rowgroup"><tr role="row"><th role="columnheader" scope="col">{escape(head)}</th>
          <th role="columnheader" scope="col">{escape(check)}</th><th role="columnheader" scope="col">{escape(path)}</th></tr></thead>
          <tbody role="rowgroup">{''.join(items)}</tbody>
        </table>"""
