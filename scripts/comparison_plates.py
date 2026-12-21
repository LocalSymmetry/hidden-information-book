"""Visual comparisons for projections, interventions, shared reads and memory.

These are also the starting settings in the keyboard and touch versions.
"""

from math import cos, exp, fsum, pi, sin, tanh
from statistics import median

from activation_atlas import PATTERNS, pattern_marks
from visual_tables import plot, slider


def cover_drawing():
    """The six unit points of Figure 7.3, oriented as in the printed book."""
    rings = "".join(
        f'<circle r="{r}" fill="none" stroke="var(--rule)" stroke-width=".9"/>' for r in (42, 84, 98)
    )
    ticks = "".join(f'<path d="M98 0h4" transform="rotate({a})"/>' for a in range(0, 360, 10))
    axes = "".join(f'<path d="M-111 0H111" transform="rotate({a})"/>' for a in (0, 60, 120))
    paths = ""
    for a, color in ((0, "green"), (180, "violet")):
        for pen, weight in (("paper", 5), (color, 1.85)):
            paths += (
                f'<path d="M84 0L-42 -72.746V72.746Z" transform="rotate({a})" '
                f'fill="none" stroke="var(--{pen})" stroke-width="{weight}"/>'
            )
    for i in range(6):
        x, y = 84 * cos(i * pi / 3), 84 * sin(i * pi / 3)
        ink = "violet" if i % 2 else "green"
        paths += (
            f'<g transform="translate({x:.3f} {y:.3f})">'
            f'<circle r="11.5" fill="var(--{ink})" stroke="var(--paper)" stroke-width="2"/>'
            f'<path d="M-4 0H4{"" if i % 2 else "M0 -4V4"}" stroke="var(--paper)" stroke-width="1.7"/></g>'
        )
    return (
        f'<svg viewBox="-113 -105 226 210" role="img" '
        'aria-label="Two opposite triangles with alternating positive and negative vertices on the unit circle.">'
        f'{rings}<g stroke="var(--slate)" stroke-width="1">{ticks}</g>'
        f'<g stroke="var(--rule)" stroke-dasharray="2 2">{axes}</g>{paths}'
        '<circle r="2.7" fill="var(--ink)"/></svg>'
    )


def direction_axis(center, width):
    return (
        f'<g transform="translate({center} {center})"><g data-axis>'
        f'<path d="M-{width} 0H{width}" stroke="var(--paper)" stroke-width="4.5"/>'
        f'<path d="M-{width} 0H{width}" stroke="var(--ink)" stroke-width="2.2"/>'
        f'<path d="M{width - 9} -5L{width + 3} 0L{width - 9} 5Z" class="vt-cursor"/>'
        "</g></g>"
    )


def turn_triangles():
    vertices = PATTERNS["Triangles"]
    pts = [x for x, _, _ in vertices]
    radius = 1.76 * 39
    legs = []
    for i, (x, y, _) in enumerate(vertices):
        u, v = 108 + radius * x, 108 - radius * y
        legs.append(
            f'<line x1="{u}" y1="{v}" x2="{u}" y2="108" class="vt-rule" data-drop="{i}"/>'
            f'<circle cx="{u}" cy="108" r="3.8" class="vt-cursor" data-projection/>'
        )
    shapes = pattern_marks("Triangles", axes=False)
    circle = plot(
        direction_axis(108, 98)
        + "".join(legs)
        + f'<g transform="translate(108 108) scale(1.76)">{shapes}</g>',
        "The axis of projection begins at zero degrees. The positive triangle points right.",
        view="0 0 216 216",
        cls="angle-circle",
    )
    labels = ""
    for i, (color, name) in enumerate((("green", "Positive vertices"), ("violet", "Negative vertices"))):
        y = 65 + 91 * i
        labels += (
            f'<text x="123" y="{y - 42}" fill="var(--{color})">{name}</text>'
            f'<path d="M26 {y}h194m-97 -4v8" class="vt-axis"/>'
        )
        for x, label in [(26, "−1"), (123, "0"), (220, "1")]:
            labels += f'<text x="{x}" y="{y + 18}" font-size="14">{label}</text>'
        for j, v in enumerate(pts[i::2]):
            stack = pts[i::2][:j].count(v)
            cx, cy = 123 + 97 * v, y - 9 - 15 * stack
            labels += (
                f'<circle cx="{cx}" cy="{cy}" r="6.5" fill="var(--{color})" '
                f'stroke="var(--paper)" stroke-width="1" data-vertex="{2 * j + i}"/>'
            )
    traces = plot(
        labels,
        "The horizontal projections are 1, −½, −½ and −1, ½, ½.",
        view="0 0 246 191",
        cls="angle-readings",
    )
    funcs = (
        ("ReLU", lambda x: max(x, 0)),
        ("Squared ReLU", lambda x: max(x, 0) ** 2),
        ("tanh", tanh),
        ("SiLU", lambda x: x / (1 + exp(-x))),
    )
    rows = []
    for name, fn in funcs:
        a, b = (fsum(fn(x) for x in pts[i::2]) for i in (0, 1))
        values = "".join(f"<td>{v:.4f}</td>".replace("-", "−") for v in (a, b, a - b))
        rows.append(f'<tr><th scope="row">{name}</th>{values}</tr>')
    return f"""<div class="tilt" data-visual="tilt">
      <p>Project the six vertices onto the arrow. Apply the activation to each reading.
      Add the three results for each triangle, then subtract the second sum from the first.
      Round only after subtracting.</p>
      <div class="vt-duo projection-diagram"><div>{circle}</div><div>{traces}</div></div>
      {slider("axis-angle", "Angle from the horizontal", 0, 180, 0, 1, [(0, "0°"), (15, "15°"), (30, "30°"), (60, "60°"), (90, "90°")], unit="°")}
      <table class="vt-table totals-table"><thead><tr><th scope="col">Probe</th>
      <th scope="col">Positive</th><th scope="col">Negative</th><th scope="col">Difference</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-answer" role="status">Squaring changes the first sum to 1 and the second to ½. The gap is ½.</p></div>"""


def box_grid():
    """Reproduce the support of the errors from the cyclic-shift control in Chapter 14."""
    letters = "ABCD"
    rows = []
    for i, a in enumerate(letters):
        c = letters[(i + 1) % 4]
        cells = []
        for b in letters:
            old, new = a == b, c == b
            style = "lost-match" if old else "gained-match" if new else ""
            cells.append(
                f'<td class="{style}">{"Yes" if old else "No"} <span>→</span> {"Yes" if new else "No"}</td>'
            )
        rows.append(f'<tr><th scope="row">{a} → {c}</th>{"".join(cells)}</tr>')
    heads = "".join(f'<th scope="col">{b}</th>' for b in letters)
    return f"""<p>Rows replace the first letter. Columns keep the second. Each cell gives the answer
      to “Do they match?” before the change and the answer we need afterward.</p>
      <table class="vt-table matches" aria-label="Changes of equality across the sixteen pairs">
      <thead><tr><th scope="col">First</th>{heads}</tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-caption">The diagonal loses four matches. The next diagonal gains four,
      wrapping from D back to A. On the other eight pairs the answer stays No.</p>"""


def shear_paths():
    """Use the same vertical scale for every order of the 64 shears."""
    rows = []
    for k in (1, 8, 32):
        partial = [0]
        for i in range(64):
            partial.append(partial[-1] + (0.5 if (i // k) % 2 == 0 else -0.5))
        assert partial[-1] == 0
        t = median(partial[1:])
        cost = sum(abs(v - t) for v in partial[1:])
        points = " ".join(f"{4 + 3.5 * i},{90 - 5 * v}" for i, v in enumerate(partial))
        plot_data = (
            f'<path d="M4 10H228M4 50H228M4 90H228" class="vt-grid"/>'
            f'<polyline points="{points}" fill="none" stroke="var(--green)" stroke-width="1.8"/>'
            f'<path d="M4 {90 - 5 * t}H228" stroke="var(--violet)" stroke-width="2.3" stroke-dasharray="5 3"/>'
        )
        chart = plot(
            plot_data, f"Runs of {k}. Height from 0 to {k / 2:g}, median {t:g}.", view="0 0 232 96"
        )
        rows.append(
            f'<tr><th scope="row">{k}</th><td>{chart}</td><td>{t:g}</td>'
            f"<td>{cost:g}</td><td>1/{64 + cost:g}</td></tr>"
        )
    return f"""<p>Start at zero. Take 64 steps of height ½, first up and then down in equal runs.
      The horizontal rules mark 0, 8 and 16. The dashed line marks a median of the 64 heights.</p>
      <table class="vt-table shear-paths"><thead><tr><th scope="col">Run</th>
      <th scope="col">Height after each step</th><th scope="col">Median</th>
      <th scope="col">Distance</th><th scope="col">Limit</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-caption">Distance adds all 64 absolute deviations from the median.
      Add 64 to this distance and take the reciprocal to get the limit.</p>"""


def message_trees():
    rows = []
    leaves = [(20, 111), (70, 111), (120, 111), (170, 111)]
    for kind in ("Pairs", "Chain", "Crossed"):
        if kind == "Chain":
            links = [(0, 1), (4, 2), (5, 3)]
            top = [(45, 75), (83, 46), (129, 11)]
        else:
            links = [(0, 1), (2, 3), (4, 5)]
            top = [(45, 63), (145, 63), (95, 15)]
        labels = ("a", "b", "c", "d") if kind != "Crossed" else ("a", "c", "b", "d")
        coords = leaves + top
        ink = ""
        for j, (u, v) in enumerate(links):
            x, y = top[j]
            a, b = coords[u]
            c, d = coords[v]
            ink += f'<path d="M{a} {b}L{x} {y}L{c} {d}" stroke="var(--slate)" stroke-width="1.8" fill="none"/>'
        for letter, (x, y) in zip(labels, leaves):
            color = "green" if letter in "ab" else "violet"
            ink += (
                f'<circle cx="{x}" cy="{y}" r="13" fill="var(--{color})"/>'
                f'<text x="{x}" y="{y + 5.6}" fill="var(--paper)" font-size="19">{letter}</text>'
            )
        ranks = {"Pairs": (1, 1), "Chain": (1, 2), "Crossed": (4, 4)}[kind]
        for rank, (x, y) in zip(ranks, top[:2]):
            ink += (
                f'<circle cx="{x}" cy="{y}" r="12" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.5"/>'
                f'<text x="{x}" y="{y + 5.5}" fill="var(--ink)" font-size="17.5">{rank}</text>'
            )
        ink += f'<circle cx="{top[2][0]}" cy="{top[2][1]}" r="6" class="vt-cursor"/>'
        tree = plot(
            ink,
            f"{kind}. Leaves {', '.join(labels)}. Internal message ranks {ranks[0]} and {ranks[1]}.",
            view="0 0 190 128",
        )
        scores = []
        for z in (0.1, 0.5):
            q = 1 + 2 * z
            a = q * q + z
            error = {
                "Pairs": a * a - 1,
                "Chain": (a * q + 2 * z) * q - 1,
                "Crossed": (q * q + 4 * z) ** 2 - 1,
            }[kind]
            winner = (kind == "Pairs" and z == 0.1) or (kind == "Chain" and z == 0.5)
            attr = ' class="tree-winner"' if winner else ""
            scores.append(f"<td{attr}>{error:.4f}</td>")
        rows.append(f'<tr><th scope="row">{kind}</th><td>{tree}</td>{"".join(scores)}</tr>')
    return f"""<p>Test whether a = b and c = d. Read each tree from the leaves up.
      Each white circle shows the number of directions the message must carry.
      The top dot gives the answer.</p>
      <table class="vt-table tree-table"><thead><tr><th scope="col">Order</th><th scope="col">Merges</th>
      <th scope="col">z = 0.1</th><th scope="col">z = 0.5</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-caption">The columns give the minimum mean squared error at two noise variances.
      The smaller error in each column is in bold.</p>"""


def read_graphs():
    rows = []
    for name, pts, edges, conclusion in (
        (
            "Star",
            ((81, 68), (19, 25), (143, 25), (81, 131)),
            ((0, 1), (0, 2), (0, 3)),
            "Each edge has its own end. The center stores x.",
        ),
        (
            "Chain",
            ((15, 93), (59, 42), (106, 93), (150, 42)),
            ((0, 1), (1, 2), (2, 3)),
            "Both ends of B also serve a neighbor. Where could b go?",
        ),
        (
            "Triangle",
            ((21, 110), (81, 19), (141, 110), (145, 19)),
            ((0, 1), (1, 2), (0, 2)),
            "Every used cell serves two edges. The fourth cell goes unread.",
        ),
    ):
        ink = ""
        for label, (u, v) in zip("ABC", edges):
            x, y = pts[u]
            a, b = pts[v]
            mx, my = (x + a) / 2, (y + b) / 2
            ink += (
                f'<path d="M{x} {y}L{a} {b}" stroke="var(--ink)" stroke-width="2.2"/>'
                f'<circle cx="{mx}" cy="{my}" r="11.5" fill="var(--paper)"/>'
                f'<text x="{mx}" y="{my + 5.6}" font-size="17">{label}</text>'
            )
        for i, (x, y) in enumerate(pts):
            degree = sum(i in pair for pair in edges)
            if degree > 1:
                ink += f'<circle cx="{x}" cy="{y}" r="12" stroke="var(--violet)" stroke-width="2" fill="var(--paper)"/>'
            style = (
                'fill="var(--violet)"'
                if degree > 1
                else 'fill="var(--green)"'
                if degree
                else 'fill="none" stroke="var(--slate)" stroke-dasharray="3 2"'
            )
            ink += f'<circle cx="{x}" cy="{y}" r="7.8" {style}/>'
        shape = plot(ink, name + ". " + conclusion, view="0 0 164 147")
        rows.append(f"<div><strong>{name}</strong>{shape}<p>{conclusion}</p></div>")
    return (
        """<p>Each dot is a cell. Edge B links the two cells opened for x + b or x − b.
            A double circle marks a cell read for more than one request.</p>"""
        '<div class="vt-triptych read-graphs">' + "".join(rows) + "</div>"
    )


def key_projection():
    """Two keys coincide in projection at angle zero. The masses are unequal."""
    points = ((1, 2, "green", "A"), (1, -3, "violet", "B"))
    marks = (
        '<circle cx="130" cy="130" r="111" fill="none" stroke="var(--rule)"/>'
        '<path d="M11 130H249M130 11V249" class="vt-grid"/>' + direction_axis(130, 117)
    )
    bars = []
    keys = ""
    for x, y, color, name in points:
        a, b = 130 + 31 * x, 130 - 31 * y
        marks += (
            f'<line x1="{a}" x2="{a}" y1="{b}" y2="130" stroke="var(--{color})" '
            f'stroke-width="1.7" stroke-dasharray="4 3" data-foot="{y}"/>'
            f'<circle cx="{a}" cy="130" r="{7 if y > 0 else 4}" '
            f'fill="var(--{color})" stroke="var(--paper)" stroke-width="1.1" data-image/>'
        )
        keys += (
            f'<circle cx="{a}" cy="{b}" r="12" fill="var(--{color})"/>'
            f'<text x="{a}" y="{b + 6}" font-size="18" fill="var(--paper)">{name}</text>'
        )
    drawing = plot(
        marks + keys,
        "Keys A and B project to the same point on the horizontal axis.",
        view="0 0 260 260",
        cls="key-plane",
    )
    for t in (1, 0, -1):
        bars.append(f'''<tr data-query="{t}"><th scope="row">{t if t >= 0 else "−1"}</th>
          <td><div class="vt-weights" aria-hidden="true"><span style="width:40%"></span></div>
          <span data-share>40% · 60%</span></td>
          <td data-output>16</td><td>16</td></tr>''')
    return f"""<div class="projection" data-visual="project">
      <div class="projection-top">{drawing}
        <div><p>Key A is (1, 2), with mass 2 and value 10. Key B is (1, −3), with mass 3 and value 20.</p>
        <p>Take a unit vector along the arrow and multiply it by t to get the query.
        Drop a perpendicular from each key to the line.</p>
        <p class="offsets">Along the arrow<br>A = <b data-dot>1</b> · B = <b data-dot>1</b></p></div></div>
      {slider("query-angle", "Angle of the line", -90, 90, 0, 1, [(-30, "−30°"), (0, "0°"), (5, "5°"), (30, "30°"), (90, "90°")], unit="°")}
      <table class="vt-table projection-weights"><thead><tr><th scope="col">t</th>
       <th scope="col">A · B</th><th scope="col">Two slots</th><th scope="col">Merged</th></tr></thead>
       <tbody>{"".join(bars)}</tbody></table>
      <p class="vt-answer" role="status">Both projected keys equal 1. At every t the weight ratio stays 2 to 3.</p></div>"""


def grouped_queries():
    """Four orthonormal values and two group means. All entries are in twelfths."""
    panels = []
    for compressed in (False, True):
        matrix = []
        for i in range(4):
            row = []
            for j in range(4):
                mass = (5 if i // 2 == j // 2 else 1) if compressed else (9 if i == j else 1)
                cls = "weight-cell" + (" averaged" if compressed else "")
                if compressed and j == 1:
                    cls += " divide"
                fraction = (mass - 1) / 8
                attrs = f'data-group-weight="{i}{j}"' if compressed else ""
                row.append(
                    f'<td class="{cls}" {attrs}><i style="width:{100 * fraction:g}%" '
                    f'aria-hidden="true"></i><span>{mass}</span></td>'
                )
            matrix.append(f'<tr><th scope="row">q{i + 1}</th>{"".join(row)}</tr>')
        headers = "".join(f'<th scope="col">v{i + 1}</th>' for i in range(4))
        caption = "Two group means" if compressed else "Four separate values"
        panels.append(f"""<table class="vt-table weight-matrix"><caption>{caption}</caption>
           <thead><tr><td></td>{headers}</tr></thead><tbody>{"".join(matrix)}</tbody></table>""")
    errors = "".join(f"<div>q{i + 1}<b data-error>0.4714</b></div>" for i in range(4))
    return f"""<div data-visual="groups">
      <p>At e<sup>s</sup> = 9, divide every entry by 12 to get the coefficient of an original value.
      In the second table, replace the entries of each group in a row by their mean.
      The bars show the amount above 1.</p>
      <div class="vt-duo matrices">{"".join(panels)}</div>
      {slider("partition", "Values in the first group", 1, 3, 2, 1, [(1, "1 + 3"), (2, "2 + 2"), (3, "3 + 1")])}
      <div class="query-errors">{errors}<div>RMS<b>0.4714</b></div></div>
      <p class="vt-answer" role="status">Every query has error √2/3. Neither pair is favored.</p></div>"""
