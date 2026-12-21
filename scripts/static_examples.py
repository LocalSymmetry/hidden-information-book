"""Static diagrams for interactive experiments in the print and no-script editions."""

from html import escape
from math import expm1, sqrt

from activation_geometry import probe_patterns


def table(headers, rows):
    head = "".join(f'<th scope="col">{cell}</th>' for cell in headers)
    body = []
    for label, *values in rows:
        assert len(values) + 1 == len(headers)
        cells = "".join(f"<td>{val}</td>" for val in values)
        body.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def cycles():
    columns = []
    for moves in (0, 1, 10):
        squares = []
        for i in range(2):
            for j in range(2):
                n = moves if i == j else 10 - moves
                x, y = j * 61 + 1, i * 46 + 1
                ink = "green" if i == j else "violet"
                squares.append(
                    f'<rect x="{x}" y="{y}" width="60" height="45" stroke="var(--rule)" '
                    f'fill="var(--{ink})" fill-opacity="{0.035 * n}"/>'
                    f'<text x="{x + 30}" y="{y + 30}">{n}</text>'
                )
        total = 2000 + 99**2 * moves
        label = "Start" if moves == 0 else "One move" if moves == 1 else "Ten moves"
        alt = f"Rows ({moves}, {10 - moves}) and ({10 - moves}, {moves})"
        columns.append(f'''<div><b>{label}</b><svg role="img" aria-label="{alt}" viewBox="0 0 124 94">
          {"".join(squares)}</svg>Sum 2,020<br>Product {total:,}</div>''')
    return '<div class="paper-rows counts">' + "".join(columns) + "</div>"


def noise():
    cols = []
    for sign, title, error, ink in (
        (1, "Equal errors", "0", "green"),
        (-1, "Opposite errors", "14.14", "violet"),
    ):
        x, y = 100 + sign * 65 / sqrt(2), 85 - 65 / sqrt(2)
        cols.append(f'''<div><b>{title}</b>
          <svg role="img" aria-label="The second error is positive. The first is {"positive" if sign > 0 else "negative"}."
               viewBox="0 0 200 166">
          <circle cx="100" cy="85" r="65" stroke="var(--slate)" fill="var(--mist)"/>
          <path d="M25 85H175M100 15V160" fill="none" stroke="var(--slate)"/>
          <path d="M100 {y}H{x}V85" fill="none" stroke="var(--{ink})" stroke-dasharray="4 3"/>
          <path d="M100 85L{x} {y}" stroke="var(--{ink})" stroke-width="3"/>
          <rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="var(--yellow)" stroke="var(--ink)"/>
          <text x="187" y="90">η₁</text><text x="113" y="14">η₂</text></svg>
          Error in x₂<br><strong>{error}</strong></div>''')
    return '<div class="paper-rows meters">' + "".join(cols) + "</div>"


def readers():
    def band(a):
        shapes = '<path d="M0 20H220M110 0V40" stroke="var(--slate)"/>'
        for sign, tone, y in ((-1, "green", 11), (1, "violet", 29)):
            center = 110 + 100 * a * sign
            shapes += (
                f'<rect x="{center - 10}" y="{y - 7}" width="20" height="14" fill="var(--{tone})"/>'
                f'<circle cx="{center}" cy="{y}" r="2.5" fill="var(--paper)"/>'
            )
        return f'<svg viewBox="0 0 220 40" aria-hidden="true">{shapes}</svg>'

    return (
        table(
            ("Encoder", "Hidden readings at the limit", "Error of ±0.1"),
            [("Slower", band(sqrt(3) / 2), "Separate"), ("Faster", band(0), "Overlap")],
        )
        + """
        <p class="paper-note">The two bars show the possible readings for −1 and +1 on a common horizontal
        scale from −1.1 to 1.1. The vertical line marks zero.</p>"""
    )


def sink():
    data = []
    for name, w, share in (
        ("0.001", 0.001, "0.0004"),
        ("1 / 401", 1 / 401, "Tie"),
        ("0.01", 0.01, "0.9885"),
    ):
        pair = [4 * w, 0.01 * (1 - w)]
        cells = [f"<b>{v:.5f}</b>" if v < max(pair) and name != "1 / 401" else f"{v:.5f}" for v in pair]
        data.append([name, *cells, share])
    return table(("Weight ω", "Flip cost", "Keep cost", "Attention share"), data)


def needles():
    rows = []
    for s in (0, 4, 10):
        lam = expm1(s) / (expm1(s) + 32)
        bars = ""
        for j in range(32):
            h = 60 * (lam if j else 1)
            bars += (
                f'<rect x="{j * 10 + 1}" y="{63 - h:.4f}" width="7" height="{h:.4f}" '
                f'fill="var(--{"green" if j < 8 else "violet"})"/>'
            )
        image = f"""<svg viewBox="0 0 320 66" role="img" aria-label="One bar at 1 and 31 at {lam:.5f}.">
            {bars}<path d="M0 64H320M79.5 0V65" stroke="var(--slate)" stroke-width="1.5"/></svg>"""
        rows.append((s, image, f"{lam * sqrt(24 / 32):.4f}"))
    return table(("Gap s", "Singular values · cut after eight", "RMS bound"), rows)


def drawers(data):
    rows = []
    for i, row in enumerate(data):
        tokens = []
        for token, _, mass, *_ in row["out"][1:3]:
            label = "space + " + token.strip() if token.startswith(" ") else token
            tokens.append(
                f'{escape(label)} · {100 * mass:.1f}%<span class="paper-bar" aria-hidden="true">'
                f'<i style="width:{100 * mass:.3f}%"></i></span>'
            )
        rows.append((i + 1, *tokens))
    return (
        table(("Drawer", "At −2.5", "At +2.5"), rows)
        + """
        <p class="paper-note">Each bar shows the probability of any capital without a leading space.</p>"""
    )


def signs(data):
    return table(
        ("Borrowed", "Minus", "Plus", "Midpoint", "Half gap"),
        [
            (name, u, v, (u + v) // 2, (v - u) // 2)
            for name, (u, v) in zip(("Neither", "Keys", "Values", "Both"), data, strict=True)
        ],
    )


def paper_example(key, data=None):
    if key == "cancellation":
        return probe_patterns()
    chart = {
        "cycles": cycles,
        "noise": noise,
        "readers": readers,
        "sink": sink,
        "needles": needles,
        "drawers": drawers,
        "signs": signs,
    }[key]
    return '<div class="paper-example">' + (chart(data) if data is not None else chart()) + "</div>"
