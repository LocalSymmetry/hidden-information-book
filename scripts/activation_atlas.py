"""Geometric key and finite test patterns for Chapter 8.

The visibility flags are analytic. Evaluate one witness for each 'yes' at build
time. A small value from a sampled weight is never used to infer a 'no'.
"""

from collections.abc import Callable
from html import escape
from math import exp, fsum, log1p, sqrt, tanh
from typing import NamedTuple


def geometry_key() -> str:
    """Redraw the original four views using the same diameter and the same radii."""
    cells = []
    for kind, title, rule, note in (
        (
            "line",
            "One ReLU layer",
            "One line",
            "Add the masses along the whole line, weighting each by its distance from zero. Also keep the global first moment.",
        ),
        (
            "rays",
            "Two ReLU layers",
            "Two rays",
            "Keep a separate distance-weighted sum on each side of zero. Distances on one ray can still cancel.",
        ),
        (
            "diff",
            "tanh and sigmoid",
            "Subtract opposites",
            "At each radius take the mass on the right minus the mass on the left. Sigmoid also keeps the total mass.",
        ),
        (
            "sum",
            "SiLU and GELU",
            "Add opposites",
            "At each radius add the two masses. These probes also keep the global first moment.",
        ),
    ):
        if kind == "line":
            ink = '<path d="M-112 0H112" class="vt-first"/>'
        elif kind == "rays":
            ink = (
                '<path d="M7 0H105" class="vt-first"/><path d="M99 -8L116 0 99 8Z" fill="var(--green)"/>'
                '<path d="M-7 0H-105" class="vt-second"/><path d="M-99 -8L-116 0 -99 8Z" fill="var(--violet)"/>'
            )
        else:
            ink = '<circle r="84" class="vt-second"/><circle r="42" class="vt-first"/>'
        for x in (-84, -42, 42, 84):
            color = "green"
            if (kind == "rays" and x < 0) or (kind in ("diff", "sum") and abs(x) == 84):
                color = "violet"
            mark = "−" if x < 0 and kind == "diff" else "+"
            ink += f'<circle cx="{x}" r="12" fill="var(--{color})"/>'
            if kind in ("diff", "sum"):
                ink += f'<text x="{x}" y="6.5" transform="rotate(30 {x} 0)" fill="var(--paper)">{mark}</text>'
            elif abs(x) == 42:
                ink += f'<text x="{x}" y="-16" transform="rotate(30 {x} -25)" fill="var(--ink)">r</text>'
            else:
                ink += f'<text x="{x}" y="-16" transform="rotate(30 {x} -25)" fill="var(--ink)">2r</text>'
        cells.append(f"""<div><strong>{title}</strong>
          <svg viewBox="-126 -92 252 184" aria-hidden="true">
          <path d="M-118 0H118M0 -68V68" class="vt-axis"/>
          <g transform="rotate(-30)">{ink}</g>
          <circle r="3" fill="var(--ink)"/><text x="9" y="21" fill="var(--ink)">0</text>
          </svg><b>{rule}</b><p>{note}</p></div>""")
    return (
        "<p>Put four points on one diameter, at distances r and 2r from the center. "
        "In the last two drawings, the signs tell you how to combine masses at the same radius.</p>"
        '<div class="geo-key">' + "".join(cells) + "</div>"
    )


# Coordinates in the input plane, followed by the signed mass.
HEIGHT = sqrt(3) / 2
PATTERNS = {
    "Ring": ((-2, 0, 1), (-1, 0, -2), (0, 0, 2), (1, 0, -2), (2, 0, 1)),
    "Ray": ((1, 0, 1), (2, 0, -2), (3, 0, 1)),
    "Axes": ((-1, 0, 1), (1, 0, 1), (0, 1, -1), (0, -1, -1)),
    "Triangles": (
        (1, 0, 1),
        (0.5, HEIGHT, -1),
        (-0.5, HEIGHT, 1),
        (-1, 0, -1),
        (-0.5, -HEIGHT, 1),
        (0.5, -HEIGHT, -1),
    ),
    "Origin": ((0, 0, 1),),
}
DESCRIPTIONS = {
    "Ring": "On the horizontal axis, positions −2 through 2 carry +1, −2, +2, −2, +1.",
    "Ray": "Positions 1, 2, 3 on the positive horizontal axis carry +1, −2, +1.",
    "Axes": "On the unit circle, both horizontal ends carry +1 and both vertical ends carry −1.",
    "Triangles": "Starting at (1, 0), move counterclockwise in six equal steps. The masses alternate +1 and −1.",
    "Origin": "A single mass of +1 sits at zero. Here the total mass is allowed to change.",
}


def pattern_marks(name: str, *, small=False, axes=True) -> str:
    """The table headings and the inspection view are projections of the same data."""
    shapes = '<path d="M-67 0H67M0 -47V47" class="vt-axis"/>' if axes else ""
    size = {"Ring": 28, "Ray": 32}.get(name, 39)
    dx = -46 if name == "Ray" else 0
    if name == "Ray":
        shapes = (
            '<path d="M-46 -12V12M-46 0H67" class="vt-axis"/><circle cx="-46" r="3" fill="var(--ink)"/>'
        )
    if name in ("Axes", "Triangles", "Ring"):
        radii = (28, 56) if name == "Ring" else (39,)
        shapes += "".join(f'<circle r="{r}" class="vt-axis" stroke-dasharray="3 3"/>' for r in radii)
    if name == "Triangles":
        shapes += (
            '<path d="M39 0L-19.5 -33.775V33.775Z" class="vt-first"/>'
            '<path d="M-39 0L19.5 -33.775V33.775Z" class="vt-second"/>'
        )
    for x, y, t in PATTERNS[name]:
        color = "green" if t > 0 else "violet"
        r = 11.5 if abs(t) == 2 else 9
        mark = ("+" if t > 0 else "−") + ("2" if abs(t) == 2 and not small else "")
        shapes += (
            f'<g transform="translate({dx + x * size:.3f} {-y * size:.3f})">'
            f'<circle r="{r}" fill="var(--{color})"/>'
            f'<text y="4.7" font-size="14" fill="var(--paper)" text-anchor="middle">{mark}</text></g>'
        )
    return shapes


def pattern_svg(name: str, *, small=False) -> str:
    shapes = pattern_marks(name, small=small)
    return f'<svg viewBox="-70 -58 140 116" aria-hidden="true">{shapes}</svg>'


class Probe(NamedTuple):
    name: str
    formula: str
    evaluate: Callable[[float, float], float] | None
    cancellations: dict[str, str]


ORIGIN = "The probe vanishes at zero, so the only mass contributes zero for every weight."
HOMOGENEOUS = {
    "Ring": "On each ray the two contributions are −2F(v) + F(2v). Positive homogeneity makes this zero. The center contributes zero too.",
    "Ray": "Along a ray, F(rx) = rF(x) for positive r. The three coefficients give (1 − 4 + 3)F(1, 0) = 0.",
    "Origin": ORIGIN,
}
ODD = {
    "Ring": "Each opposite pair has equal masses. The odd part cancels within each pair. The masses, including the center, add to zero, so the constant cancels too.",
    "Axes": "The masses agree across each diameter. All antipodal differences vanish and the four masses sum to zero.",
}
LINEAR_ODD = (
    "The masses on opposite vertices have opposite signs. Their sums vanish. "
    "The odd part is linear, and the two triangles have the same center, so their first moments cancel."
)


def relu(x):
    return max(x, 0)


def sigmoid(x):
    return 1 / (1 + exp(-x))


def silu(x):
    return x * sigmoid(x)


PROBES = (
    Probe(
        "Identity",
        "F = x",
        lambda x, y: x,
        {
            "Ring": "Both opposite pairs have equal masses. Each pair has first moment zero, as does the mass at the origin.",
            "Ray": "For a linear probe the sum is (1 − 2 × 2 + 3)F(1, 0) = 0.",
            "Axes": "Opposite points have equal mass. Their projections have opposite signs, so each pair cancels.",
            "Triangles": "Each triangle has center zero. Its three vertices sum to zero before we even subtract the other triangle.",
            "Origin": ORIGIN,
        },
    ),
    Probe(
        "ReLU",
        "F = max(x, 0)",
        lambda x, y: relu(x),
        {
            **HOMOGENEOUS,
            "Triangles": "The two masses on each line cancel in the even part. The odd part is linear and each triangle has center zero.",
        },
    ),
    Probe("Two ReLU layers", "F = max(x − |y|, 0)", lambda x, y: relu(x - abs(y)), HOMOGENEOUS),
    Probe("Squared ReLU", "F = max(x, 0)²", lambda x, y: relu(x) ** 2, {"Origin": ORIGIN}),
    Probe("tanh", "F = tanh(x)", lambda x, y: tanh(x), {**ODD, "Origin": ORIGIN}),
    Probe("Sigmoid", "F = σ(x)", lambda x, y: sigmoid(x), ODD),
    Probe("SiLU", "F = x σ(x)", lambda x, y: silu(x), {"Triangles": LINEAR_ODD, "Origin": ORIGIN}),
    Probe("Softplus", "F = log(1 + exp(x))", lambda x, y: log1p(exp(x)), {"Triangles": LINEAR_ODD}),
    Probe("SwiGLU", "F = x SiLU(x)", lambda x, y: x * silu(x), {"Origin": ORIGIN}),
    Probe("ELU", "F = ELU(−x), α = 1", lambda x, y: -x if x <= 0 else exp(-x) - 1, {"Origin": ORIGIN}),
    Probe("Exponential", "F = exp(x)", lambda x, y: exp(x), {}),
    Probe("Biased ReLU", "F = max(x + b, 0)", None, {}),
)


def contributions(probe: Probe, name: str):
    """Return the actual unrounded summands so proof and display can be checked."""
    formula, fn, _ = probe[1:]
    if fn is None:
        b = dict(Ring=-1.5, Ray=-1.5, Axes=-0.75, Triangles=-0.75, Origin=1)[name]
        formula += f", b = {b:g}".replace("-", "−")

        def fn(x, y):
            return relu(x + b)

    return formula, [t * fn(x, y) for x, y, t in PATTERNS[name]]


def explanation(probe: Probe, name: str) -> str:
    formula, terms = contributions(probe, name)
    result = fsum(terms)
    if name in probe.cancellations:
        assert abs(result) < 1e-12
        return f"<b>Zero for every choice of weights.</b> {probe.cancellations[name]}"
    assert abs(result) > 1e-5

    # Preserve the order of the masses in the pattern description. The
    # triangles in particular have a small, but strictly nonzero, tanh sum.
    def number(value: float) -> str:
        return f"{value:.6f}".rstrip("0").rstrip(".").replace("-", "−") if value else "0"

    total = number(result)
    relation = "≈" if any(round(v, 6) != v for v in (*terms, result)) else "="
    pieces = [number(terms[0])] + [("− " if v < 0 else "+ ") + number(abs(v)) for v in terms[1:]]
    line = " ".join(f"<span>{part}</span>" for part in pieces)
    if len(terms) > 1:
        line += f" <b>{relation} {total}</b>"
    else:
        line = f"F(0, 0) <b>{relation} {total}</b>"
    return f'<b>One choice works.</b> Take {formula}. <span class="atlas-sum">{line}</span>'


def inspection(probe: Probe, pattern: str) -> str:
    return (
        f"<div>{pattern_svg(pattern)}<strong>{probe.name} · {pattern}</strong></div>"
        f"<div><p>{DESCRIPTIONS[pattern]}</p><p>{explanation(probe, pattern)}</p></div>"
    )


START = ("ReLU", "Triangles")


def activation_atlas() -> str:
    initial = next(row for row in PROBES if row.name == START[0])
    short = {"Triangles": "△▽", "Origin": "O"}
    headers = "".join(
        f'<th scope="col" aria-label="{p}" title="{p}. {DESCRIPTIONS[p]}">{pattern_svg(p, small=True)}'
        f'<span>{p}</span><span aria-hidden="true">{short.get(p, p)}</span></th>'
        for p in PATTERNS
    )
    rows = []
    for probe in PROBES:
        cells = []
        for name in PATTERNS:
            visible = name not in probe.cancellations
            word = "visible" if visible else "silent"
            symbol = "✓" if visible else "0"
            label = escape(f"{probe.name}, {name}, {word}")
            default = " data-initial" if (probe.name, name) == START else ""
            cells.append(
                f'<td class="{word}"><span>{symbol}</span>'
                f'<button type="button" aria-label="{label}"{default} hidden>{symbol}</button>'
                f"<template>{inspection(probe, name)}</template></td>"
            )
        rows.append(f'<tr><th scope="row">{probe.name}</th>{"".join(cells)}</tr>')
    return f"""<div class="atlas" data-visual="atlas">
        <p>Read across a row. A <b class="yes-mark">✓</b> means some weights give a nonzero sum.
        A <b>0</b> means every choice gives zero. Only the last row allows a bias.
        <span class="vt-controls" hidden>Select a cell to see why. Move with the arrow keys.</span></p>
        <div class="covered-count vt-controls" hidden>
          <span role="status" aria-live="polite" aria-atomic="true">Choose a column heading to cover a test. Which rows will start to look alike?</span>
          <button type="button" disabled>Show all five</button></div>
        <table aria-label="Visibility of five signed patterns">
        <thead><tr><th scope="col">Probe</th>{headers}</tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
        <div class="atlas-result" role="status" aria-live="polite" aria-atomic="true">
        {inspection(initial, START[1])}</div>
        <p class="vt-caption atlas-positions">From left to right, the ring has masses +1, −2, +2, −2, +1
        at x = −2, −1, 0, 1, 2. The ray has +1, −2, +1 at x = 1, 2, 3. All other marks have magnitude 1.</p>
        <p class="vt-caption">Here x and y are horizontal and vertical coordinates. In the sum, each response includes its signed mass. A two-layer example uses
        <a href="ch09.html#fig-ray_wall">the sector in Figure 9.1</a>. See <a href="#fig-activation_reference">what each family keeps</a>.
        The squared ReLU, SwiGLU and ELU rows match here. Try <a href="ch09.html#can-the-swiglu-and-elu-rows-disagree">two patterns that separate them</a>.</p></div>"""


def markdown_matrix() -> str:
    """A complete text equivalent for readers of the continuous manuscript."""
    rows = ["| Probe | " + " | ".join(PATTERNS) + " |", "|---|" + "---:|" * len(PATTERNS)]
    for probe in PROBES:
        row = ["0" if p in probe.cancellations else "✓" for p in PATTERNS]
        rows.append("| " + probe.name + " | " + " | ".join(row) + " |")
    rows.extend(["", *(f"- **{name}.** {s}" for name, s in DESCRIPTIONS.items())])
    return "\n".join(rows)


def markdown_readings() -> str:
    """Show the individual witnesses, including their signs, without scripting."""
    rows = [
        "Take x and y as horizontal and vertical coordinates. Each number is the sum of "
        "the responses multiplied by their signed masses, rounded to six decimal places. "
        "In the last row use b = −1.5 for Ring and Ray, −0.75 for Axes and Triangles, and 1 for Origin.",
        "",
        "| Probe | One function F | " + " | ".join(PATTERNS) + " |",
        "|---|---|" + "---:|" * len(PATTERNS),
    ]
    for probe in PROBES:
        formula = probe.formula.removeprefix("F = ").replace("|y|", "abs(y)")
        values = []
        for pattern in PATTERNS:
            _, terms = contributions(probe, pattern)
            values.append(
                f"{fsum(terms):.6f}".rstrip("0").rstrip(".").replace("-", "−")
                if pattern not in probe.cancellations
                else "0"
            )
        rows.append("| " + " | ".join([probe.name, formula, *values]) + " |")
    return "\n".join(rows)
