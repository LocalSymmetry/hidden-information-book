"""One fiber of each of six measurements of a day, with exact recovery tests.

A worked counterexample is enough for a no. Each yes has a formula valid on
the full square [0,8] x [0,8]. The examples never stand in for that proof.
"""

from html import escape

MONDAY = (2, 6)
QUESTIONS = (
    ("Mean", "Can we recover the mean?", lambda x, y: (x + y) / 2),
    ("Rise?", "Can we tell whether the water rose?", lambda x, y: "yes" if y > x else "no"),
    ("Size", "Can we recover the size of the change?", lambda x, y: abs(y - x)),
    ("High", "Can we recover the higher reading?", max),
    ("Dusk", "Can we recover the dusk reading?", lambda x, y: y),
)

# Each cell contains a general recovery rule or a second day. The report and
# the answer to the question are computed directly on the two pairs below.
ROWS = (
    (
        "Mean",
        "Mean of the readings",
        "a descending line segment",
        lambda x, y: (x + y) / 2,
        ("Read the mean from the report.", (6, 2), (4, 4), (4, 4), (6, 2)),
    ),
    (
        "Change",
        "Signed change",
        "a rising line segment",
        lambda x, y: y - x,
        (
            (1, 5),
            "The water rose exactly when the change is positive.",
            "Take the absolute value of the change.",
            (1, 5),
            (1, 5),
        ),
    ),
    (
        "High",
        "Higher reading",
        "two segments meeting at (6, 6)",
        max,
        ((6, 4), (6, 2), (6, 4), "The report gives the higher reading.", (6, 2)),
    ),
    (
        "Low, high",
        "Both readings in increasing order",
        "two points reflected across the diagonal",
        lambda x, y: (min(x, y), max(x, y)),
        (
            "Add the low and high readings and divide by two.",
            (6, 2),
            "Subtract the lower reading from the higher.",
            "Take the second number.",
            (6, 2),
        ),
    ),
    (
        "Mean, rise?",
        "Mean and whether the water rose",
        "the upper half of a segment, excluding (4, 4)",
        lambda x, y: ((x + y) / 2, "yes" if y > x else "no"),
        ("Read the first number.", "The report includes the answer.", (3, 5), (3, 5), (3, 5)),
    ),
    (
        "Two means",
        "Ordinary and weighted means",
        "the intersection of the two lines",
        lambda x, y: ((x + y) / 2, (x + 3 * y) / 4),
        (
            "Read the ordinary mean m.",
            "The water rose exactly when the weighted mean w exceeds m.",
            "The change is 4(w − m). Take its absolute value.",
            "Add half the size of the change to m. The result is m + 2|w − m|.",
            "The mean is m and half the change is 2(w − m). Add them to get 2w − m.",
        ),
    ),
)

START = (0, 3)


def pretty(v):
    if isinstance(v, tuple):
        return "(" + ", ".join(pretty(n) for n in v) + ")"
    return v if isinstance(v, str) else f"{v:g}"


def fiber(i, other=None, *, small=False):
    """Plot actual pairs, in a square, with the same axes for every comparison."""
    # The top and bottom of the square represent dusk readings 8 and 0.
    grid = '<path class="vt-grid" d="M24 24H144V144H24Z"/>'
    axis = '<path class="vt-axis" d="M24 24V144H144"/>'
    labels = ""
    if not small:
        for v in (2, 4, 6, 8):
            x, y = 24 + 15 * v, 144 - 15 * v
            grid += f'<path class="vt-grid" d="M24 {y}H144M{x} 24V144"/>'
            labels += f'<text x="12" y="{y + 4}">{v}</text><text x="{x}" y="160">{v}</text>'
        labels += (
            '<text x="14" y="157">0</text><text x="84" y="178">Noon</text><text x="44" y="15">Dusk</text>'
        )
    # For the last report the two equations define just the intersection.
    paths = (
        "M24 24L144 144",
        "M24 84L84 24",
        "M24 54H114V144",
        "",
        "M24 24L84 84",
        "M24 24L144 144 M24 44L144 84",
    )
    pen = "vt-rule" if i == 5 else "vt-first"
    curve = f'<path class="{pen}" d="{paths[i]}"/>' if paths[i] else ""
    if i == 3:
        curve = '<circle cx="114" cy="114" r="6" fill="var(--green)"/>'
    if i == 4:
        curve += '<circle cx="84" cy="84" r="5" class="open-end" fill="var(--paper)" stroke="var(--green)" stroke-width="2"/>'
    points = '<circle cx="54" cy="54" r="6" class="vt-cursor"/>'
    if other:
        x, y = other
        points += (
            f'<rect x="{19 + 15 * x}" y="{139 - 15 * y}" width="10" height="10" '
            'fill="var(--violet)" stroke="var(--paper)" stroke-width="1.4"/>'
        )
    return (
        f'<svg viewBox="{"10 10 148 148" if small else "0 0 162 183"}" aria-hidden="true">'
        f"{grid}{axis}{curve}{points}{labels}</svg>"
    )


def explanation(i, j):
    name, title, drawing, report, cells = ROWS[i]
    label, question, answer = QUESTIONS[j]
    rule = cells[j]
    a = pretty(answer(*MONDAY))
    same = pretty(report(*MONDAY))
    if isinstance(rule, str):
        plot = fiber(i)
        example = "The water rose on Monday." if j == 1 else f"On Monday the answer is {a}."
        line = f"Yes. {rule} {example}"
        note = f"Monday’s report is {same}. The matching days form {drawing}."
    else:
        assert report(*MONDAY) == report(*rule)
        assert answer(*MONDAY) != answer(*rule)
        plot = fiber(i, rule)
        note = (
            f"The circle (2, 6) and the square {pretty(rule)} both give the report {same}. "
            f"The matching days form {drawing}."
        )
        line = (
            "No. The water rose on Monday and did not rise on the other day."
            if j == 1
            else f"No. The answers are {a} and {pretty(answer(*rule))}."
        )
    return (
        f"<div>{plot}</div><div><strong>{title}</strong><p>{question}</p><p>{note}</p><p>{line}</p></div>"
    )


def river_table():
    heads = "".join(f'<th scope="col" aria-label="{title}">{short}</th>' for short, title, _ in QUESTIONS)
    rows = []
    for i, (name, title, _, _, values) in enumerate(ROWS):
        cells = []
        for j, v in enumerate(values):
            yes = isinstance(v, str)
            mark, status = ("✓", "visible") if yes else ("No", "silent")
            label = escape(
                f"{title}. {QUESTIONS[j][1]} {'Always recoverable' if yes else 'Not always recoverable'}."
            )
            start = " data-initial" if (i, j) == START else ""
            cells.append(
                f'<td class="{status}"><span>{mark}</span>'
                f'<button type="button" aria-label="{label}"{start} hidden>{mark}</button>'
                f"<template>{explanation(i, j)}</template></td>"
            )
        rows.append(
            f'<tr><th scope="row" aria-label="{title}"><div>{fiber(i, small=True)}{name}</div></th>'
            f"{''.join(cells)}</tr>"
        )
    return f"""<div class="atlas river-table" data-visual="river">
      <p>Each row shows all the days that would give Monday’s report. A <b class="yes-mark">✓</b>
      means the report answers that question on <em>every</em> day. “Size” means the absolute change.
      <span class="vt-controls" hidden>Select a cell or use the arrow keys to see why.</span></p>
      <table aria-label="Which questions can we answer from each river report?">
        <thead><tr><th scope="col">Report</th>{heads}</tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
      <div class="atlas-result" role="status" aria-live="polite" aria-atomic="true">{explanation(*START)}</div>
      </div>"""


def markdown_river():
    rows = [
        "| Report | " + " | ".join(q[0] for q in QUESTIONS) + " |",
        "|---|" + "---:|" * len(QUESTIONS),
    ]
    details = []
    for name, title, drawing, _, values in ROWS:
        cells = ["Yes" if isinstance(v, str) else "No" for v in values]
        rows.append("| " + name + " | " + " | ".join(cells) + " |")
        details.append(f"- **{title}.** The days that match Monday form {drawing}.")
    return "\n".join(rows + [""] + details)
