"""The geometric comparison in Chapter 8 and a screen-readable version of it."""

import re

from activation_atlas import PATTERNS, pattern_svg

# 'keeps' describes the entire family of readings on an arbitrary finite set.
# The last column is one witness, never the definition of its kernel.
REFERENCE = (
    ("Identity", "First moment M₁", "Axes", "Axes. Both pairs have center zero."),
    (
        "ReLU or leaky ReLU",
        "First moment M₁ and a distance-weighted sum on each line",
        "Triangles",
        "Triangles. Every line balances and both centers agree.",
    ),
    ("Two ReLU layers", "A distance-weighted sum on each ray", "Ray", "Masses +1, −2, +1 at 1, 2, 3."),
    (
        "Squared ReLU",
        "Second moment M₂ and a signed second moment on each line",
        "Squared",
        "Masses +4, −1 at 1, 2.",
    ),
    ("tanh or sine", "The difference at each opposite pair", "Pair", "Add equal masses at −1 and +1."),
    (
        "Sigmoid or hard sigmoid",
        "Pair differences and the total mass M₀",
        "Ring",
        "Ring. Masses +1, −2, +2, −2, +1 from −2 to 2.",
    ),
    (
        "SiLU, GELU or HardSwish",
        "Pair sums and first moment M₁",
        "Triangles",
        "The two triangles have the same center.",
    ),
    ("Softplus", "Pair sums, M₁ and the mass at zero", "Odd", "Masses +1, −2, +2, −1 at −2, −1, 1, 2."),
    (
        "SwiGLU or GEGLU",
        "Pair differences and the second moment M₂",
        "Gate",
        "Masses +1, −4, +6, −4, +1 at −2, −1, 0, 1, 2.",
    ),
    ("ELU or SELU", "Every mass away from zero", "Origin", "Change only the mass at zero."),
    ("Exponential", "Every mass", None, "No nonzero contrast."),
    ("ReLU with variable bias", "Every mass", None, "No nonzero contrast."),
)

EXTRA_PATTERNS = {
    "Squared": ((1, 0, 4), (2, 0, -1)),
    "Pair": ((-1, 0, 1), (1, 0, 1)),
    "Odd": ((-2, 0, 1), (-1, 0, -2), (1, 0, 2), (2, 0, -1)),
    "Gate": ((-2, 0, 1), (-1, 0, -4), (0, 0, 6), (1, 0, -4), (2, 0, 1)),
}


def icon(key):
    if not key:
        return ""
    if key in ("Axes", "Triangles", "Origin"):
        return pattern_svg(key)
    points = PATTERNS[key] if key in PATTERNS else EXTRA_PATTERNS[key]
    marks = '<path d="M-68 0H68" class="vt-axis"/>'
    for x, _, mass in points:
        u = 28 * x if key not in ("Squared", "Ray") else -56 + 36 * x
        color = "green" if mass > 0 else "violet"
        r = 8 if abs(mass) == 1 else 12
        sign = "+" if mass > 0 else "−"
        marks += (
            f'<circle cx="{u}" r="{r}" fill="var(--{color})"/>'
            f'<text x="{u}" y="5.6" fill="var(--paper)" font-size="16">{sign}</text>'
        )
    zero = -56 if key in ("Squared", "Ray") else 0
    marks += f'<path d="M{zero} 14v8" stroke="var(--ink)" stroke-width="2"/>'
    return f'<svg viewBox="-70 -34 140 68" aria-hidden="true">{marks}</svg>'


def activation_reference():
    rows = []
    for probe, keeps, key, example in REFERENCE:
        short = re.sub(
            r"M([₀₁₂])", lambda m: "<em>M</em><sub>" + str("₀₁₂".index(m[1])) + "</sub>", keeps
        )
        rows.append(
            f'<tr><th scope="row">{probe}</th><td>{short}</td>'
            f"<td><div>{icon(key)}<span>{example}</span></div></td></tr>"
        )
    return f"""<div class="activation-reference">
      <p>Compare two assignments of mass to the same finite set of points. For each probe, the readings agree
      at every weight exactly when the quantities it keeps agree. Each pair consists of a nonzero point
      and its opposite.</p>
      <table aria-label="Measurements kept by each family and an example of a change it misses">
      <thead><tr><th scope="col">Probe</th><th scope="col">What the probe keeps</th>
      <th scope="col">One change it misses</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-caption">Only the last row has a bias. Use a negative-side slope from 0 up to but excluding 1 for leaky ReLU,
      independent weights in a gate and unrestricted width for the two ReLU layers.
      A short tick marks zero. Green adds mass and violet removes it.</p></div>"""


def markdown_reference():
    rows = ["| Probe | What the probe keeps | One change it misses |", "|---|---|---|"]
    for probe, keeps, key, example in REFERENCE:
        name = f"{key}. " if key in ("Ray", "Origin") else ""
        rows.append(f"| {probe} | {keeps} | {name}{example} |")
    return "\n".join(rows)
