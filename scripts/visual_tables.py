"""Small, printable comparisons. Scripts attach controls to the same drawings."""

from math import cos, exp, pi, sin, sqrt


def plot(contents, label, *, view="0 0 230 164", cls=""):
    return f'<svg class="vt-plot {cls}" role="img" aria-label="{label}" viewBox="{view}">{contents}</svg>'


def order_area():
    """Use 30 px per thousand on both axes. Close each path along the diagonal."""
    panels = []
    for caption, path, arrow, answer, note in (
        (
            "Deposit first",
            "M27 146H177V11",
            "M95 141l9 5-9 5ZM172 83l5-9 5 9Z",
            "+22.5",
            "The path turns left at (5, 0).",
        ),
        (
            "Withdrawal first",
            "M27 146V11H177",
            "M22 83l5-9 5 9ZM95 6l9 5-9 5Z",
            "−22.5",
            "The path turns right at (0, 4.5).",
        ),
        ("Same time", "M27 146L177 11", "M94 79l12-4-5 12Z", "0", "The path lies on the diagonal."),
    ):
        sign = "second" if answer.startswith("−") else "first"
        fill = "violet" if sign == "second" else "green"
        shapes = f'''<path d="M27 11H177V146H27ZM27 146L177 11" class="vt-axis" stroke-dasharray="4 3"/>
          <path d="M27 4V146H186" class="vt-axis"/>
          <path d="{path}Z" fill="var(--{fill})" fill-opacity=".12"/>
          <path d="{path}" class="vt-{sign}"/>
          <path d="{arrow}" fill="var(--{fill})"/>
          <circle cx="27" cy="146" r="3.3"/><circle cx="177" cy="11" r="4"/>
          <text x="13" y="150">0</text><text x="12" y="16">4.5</text>
          <text x="177" y="163">5</text>'''
        img = plot(shapes, f"{caption}. {note}", view="0 0 190 168")
        panels.append(f"<div><strong>{caption}</strong>{img}<b>{answer}</b></div>")
    return (
        """<p>Track total deposits to the right and total withdrawals up, in thousands.
            Return from (5, 4.5) to the origin along the dashed diagonal. Each number gives twice the signed area.</p>"""
        '<div class="vt-triptych order-area">' + "".join(panels) + "</div>"
    )


def parity_readers():
    """Show the fibers of each observation on the same four corners."""
    # Corner order: upper left, upper right, lower left, lower right.
    points = ((17, 17), (63, 17), (17, 63), (63, 63))
    items = (
        ("X₁", ((0, 2), (1, 3)), "left and right columns", 1, 0),
        ("X₂", ((0, 1), (2, 3)), "top and bottom rows", 1, 0),
        ("X₁ + X₂", ((0, 3), (1,), (2,)), "the two negative corners together, the others separate", 0, 0),
        ("(X₁, X₂)", ((0,), (1,), (2,), (3,)), "four separate readings", 0, 0),
        ("X₁ X₂", ((0, 3), (1, 2)), "each diagonal is one reading", 0, 1),
    )
    rows = []
    for title, groups, label, entropy, fit in items:
        shapes = '<path d="M17 17H63V63H17Z" class="vt-grid"/>'
        for group in groups:
            a, b = (points[i] for i in (group[0], group[-1]))
            line = f"M{a[0]} {a[1]}L{b[0]} {b[1]}"
            shapes += f'<path d="{line}" class="vt-link"/>'
        for j, (x, y) in enumerate(points):
            sign, color = ("−", "violet") if j in (0, 3) else ("+", "green")
            shapes += (
                f'<circle cx="{x}" cy="{y}" r="10" fill="var(--{color})"/>'
                f'<text x="{x}" y="{y + 5.3}" fill="var(--paper)" font-size="16">{sign}</text>'
            )
        figure = plot(shapes, label.capitalize() + ".", view="0 0 80 80")
        rows.append(f"""<tr><th scope="row">{title}</th><td>{figure}</td>
            <td>{entropy} bit{"s" if not entropy else ""}</td><td>{fit}</td></tr>""")
    return (
        """<p>Read X₁ from left to right and X₂ from bottom to top, each from −1 to +1.
      The four corners are equally likely. The signs give the target Y = X₁ X₂.
      A thick stroke joins corners with the same reading. The crossing in the last row is empty.</p>
      <table class="vt-table parity-readers" aria-label="Information and best affine prediction of the product">
      <thead><tr><th scope="col">Reading</th><th scope="col">Groups</th>
      <th scope="col">Bits left<br>in Y</th><th scope="col">Linear<br>R²</th></tr></thead>
      <tbody>"""
        + "".join(rows)
        + "</tbody></table>"
    )


def slider(key, label, lo, hi, start, step, quick, *, unit=""):
    """Progressively add a keyboard and touch control to a complete printed example."""
    buttons = "".join(
        f'<button type="button" data-set="{value}">{title}</button>' for value, title in quick
    )
    return f'''<div class="vt-controls scrub-table" hidden><label for="{key}">{label}
        <strong data-reading>{start}{unit}</strong></label>
        <input type="range" id="{key}" min="{lo}" max="{hi}" value="{start}" step="{step}">
        <div>{buttons}</div></div>'''


def hinge_sweep():
    """Moving hinge evaluated at the three sample points and the resulting tent."""
    axes = (
        '<path d="M20 16V138H228M70 134V142M120 134V142M170 134V142M220 134V142" class="vt-axis"/>'
        + "".join(f'<text x="{20 + 50 * i}" y="157">{i}</text>' for i in range(5))
    )
    left = (
        axes + '<path d="M20 108H220M20 78H220M20 48H220M20 18H220" class="vt-grid"/>'
        '<text x="8" y="113">1</text><text x="8" y="23">4</text>'
        '<path d="M20 138H95L220 63" class="vt-first" data-hinge/>'
        '<path d="M95 10V138" class="vt-rule" data-ruler/>'
        '<circle cx="70" cy="138" r="5" data-sample="1" fill="var(--green)"/>'
        '<circle cx="120" cy="123" r="5" data-sample="2" fill="var(--violet)"/>'
        '<circle cx="170" cy="93" r="5" data-sample="3" fill="var(--green)"/>'
    )
    right = (
        axes + '<path d="M20 18H220" class="vt-grid"/><text x="8" y="23">1</text>'
        '<path d="M70 138L120 18 170 138Z" fill="var(--violet-tint)"/>'
        '<path d="M20 138H70L120 18 170 138H220" class="vt-second"/>'
        '<path d="M95 10V138" class="vt-rule" data-ruler/>'
        '<circle data-current cx="95" cy="78" r="6" class="vt-cursor"/>'
    )
    return f"""<div data-visual="hinge">
      <p>Slide the threshold s past the masses +1, −2, +1 at x = 1, 2, 3.
      Before moving it, predict the interval on which the weighted sum will be positive.</p>
      <div class="vt-duo"><div><b>Hinge at each x</b>
        {plot(left, "The hinge is flat up to the threshold, then rises with slope one.")}
        <span>Input x</span></div><div><b>Weighted sum H(s)</b>
        {plot(right, "The sum rises from zero at 1 to one at 2 and falls back to zero at 3.")}
        <span>Threshold s</span></div></div>
      {slider("hinge-at", "Threshold s", 0, 4, 1.5, 0.05, [(0, "Start at 0"), (1.5, "Halfway up"), (2, "Peak"), (3, "Right edge")])}
      <div class="vt-answer" role="status"><b data-calc>H(1.5) = 0 − 2 × 0.5 + 1.5 = 0.5</b>
      <p data-why>Only the last two points lie above the threshold.</p></div></div>"""


def learning_modes():
    """A logarithmic time axis keeps the 1,000-fold difference in speed visible."""
    curves = []
    for rate, style, dash in (
        (10, "first", ""),
        (0.01, "second", 'stroke-dasharray="7 4"'),
        (0, "axis", 'stroke-dasharray="2 4"'),
    ):
        points = " ".join(
            f"{36 + i * 2:.1f},{198 - 174 * exp(-rate * 10 ** (i / 50 - 2)):.3f}" for i in range(251)
        )
        curves.append(f'<polyline class="vt-{style}" points="{points}" {dash}/>')
    ticks = "".join(
        f'<path d="M{36 + 100 * i} 24V198" class="vt-grid"/><text x="{36 + 100 * i}" y="220">{x}</text>'
        for i, x in enumerate(("0.01", "0.1", "1", "10", "100", "1,000"))
    )
    image = plot(
        f'''{ticks}<path d="M36 24V198H536M36 111H536" class="vt-axis"/>
        <text x="14" y="29">1</text><text x="14" y="116">½</text><text x="14" y="203">0</text>
        {"".join(curves)}
        <text x="86" y="63" fill="var(--green)">x</text>
        <text x="386" y="63" fill="var(--violet)">y</text>
        <text x="500" y="17">xy</text>
        <path d="M236 24V198" class="vt-rule" data-ruler/>
        <circle cx="236" cy="{198 - 174 * exp(-10)}" r="5" class="vt-cursor" data-mode="10"/>
        <circle cx="236" cy="{198 - 174 * exp(-0.01)}" r="5" class="vt-cursor" data-mode="0.01"/>
        <circle cx="236" cy="24" r="5" class="vt-cursor" data-mode="0"/>''',
        "The residual on x drops first. The curve for y has the same shape shifted three time decades to the right. The residual on xy never changes.",
        view="0 0 566 232",
        cls="rate-plot",
    )
    return f"""<div data-visual="rates">
      <p>The target is x + y + xy. Each residual coefficient starts at 1. The training rates
      are 10 for x, 0.01 for y and 0 for xy. Time increases tenfold between ticks.</p>
      {image}
      {slider("log-time", "Training time t", -2, 3, 0, 0.01, [(-1, "t = 0.1"), (0, "t = 1"), (2, "t = 100"), (3, "t = 1,000")])}
      <div class="vt-answer" role="status"><div class="vt-values">
        <div>Residual on x<b data-value>0.000045</b></div>
        <div>Residual on y<b data-value>0.990050</b></div>
        <div>Residual on xy<b data-value>1</b></div></div>
        <p data-why>At t = 1 the error on x is already below 0.0001. The error on y has barely moved.</p></div></div>"""


def slow_modes():
    """Three training objectives, two identical starting coefficients."""

    def value(a, b, t):
        return a / (b + (a / 0.01 - b) * exp(-2 * a * t))

    rows = []
    for title, first, second, b in (
        ("No penalty", 1.0, 0.2, 1),
        ("Decay", 0.7, -0.1, 1),
        ("Coverage", 1.2, 0.4, 2),
    ):
        curves = []
        amounts = []
        for j, a in enumerate((first, second)):
            points = " ".join(
                f"{8 + 1.25 * i:.2f},{96 - 88 * value(a, b, i / 5):.3f}" for i in range(201)
            )
            style = "vt-first" if not j else "vt-second"
            dash = "" if not j else 'stroke-dasharray="5 3"'
            val = value(a, b, 5)
            amounts.append(f'<b data-a="{a}" data-b="{b}">{val:.4f}</b>')
            curves.append(
                f'<polyline points="{points}" class="{style}" {dash}/>'
                f'<circle data-point cx="39.25" cy="{96 - 88 * val:.3f}" class="vt-cursor" r="4"/>'
            )
        final = f"{first / b:g}, {max(second / b, 0):g}"
        curves_svg = plot(
            """<path d="M8 8V96H258M8 8H258M8 78.4H258" class="vt-grid"/>
            <path d="M39.25 5V99" class="vt-rule" data-ruler/>"""
            + "".join(curves),
            f"Coefficients begin at 0.01. With {title.lower()} the limits are {final}.",
            view="0 0 266 104",
        )
        rows.append(f"""<tr><th scope="row">{title}</th><td>{curves_svg}</td>
                     <td>{"".join(amounts)}</td><td>{final}</td></tr>""")
    return f"""<div data-visual="growth">
      <p>Both coefficients start at 0.01. Read each plot from t = 0 to 40, with the vertical
      scale running from 0 to 1. The solid curve is the stronger mode, the dashed curve the weaker.
      The horizontal guides mark their targets, 1 and 0.2.</p>
      {slider("training-time", "Training time t", 0, 40, 5, 0.1, [(0, "Start"), (5, "t = 5"), (15, "t = 15"), (40, "t = 40")])}
      <table class="vt-table growth-table" aria-label="Strong and weak coefficients under three penalties">
      <thead><tr><th scope="col">Penalty</th><th scope="col">0 ≤ t ≤ 40</th>
      <th scope="col" data-time>At t = 5</th><th scope="col">Limits</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <p class="vt-caption">Decay replaces each α by α − 0.3. Coverage uses γ = 1 and τ = 0.2.
      In each pair, read the stronger mode first.</p>
      <p class="vt-answer" role="status">By t = 5, the weak mode is growing in two runs and shrinking in the third.</p></div>"""


def reader_angle():
    """Exact width, gain-limited energy and a separate one-line approximation."""
    panels = []
    for degrees in (0, 30, 90):
        angle = degrees * pi / 180
        x, y = 96 * cos(angle / 2), 96 * sin(angle / 2)
        shapes = f"""<path d="M17 82H146" class="vt-axis" stroke-dasharray="4 3"/>
        <path d="M17 82L{17 + x:.3f} {82 - y:.3f}V{82 + y:.3f}Z" fill="var(--mist)"/>
        <path d="M{17 + x:.3f} {82 - y:.3f}V{82 + y:.3f}" class="vt-rule"/>
        <g transform="translate(17 82) rotate({-degrees / 2:g})">
          <path d="M0 0H96" class="vt-first"/><circle cx="96" r="5" fill="var(--green)"/></g>
        <g transform="translate(17 82) rotate({degrees / 2:g})">
          <path d="M0 0H96" class="vt-second" stroke-dasharray="5 4"/>
          <rect x="90" y="-6" width="12" height="12" fill="none" stroke="var(--violet)" stroke-width="2"/></g>
          <circle cx="17" cy="82" r="3"/>"""
        img = plot(
            shapes,
            f"Two unit row vectors {degrees} degrees apart, sharing a horizontal bisector.",
            view="0 0 155 164",
        )
        panels.append(
            (
                degrees,
                img,
                "2" if degrees else "1",
                f"{1 + sin(angle):g}",
                f"{sin(angle / 2) ** 2:.3f}".rstrip("0").rstrip("."),
            )
        )
    rows = []
    for i, title in enumerate(("Exact width", "Least energy", "One-line loss"), 2):
        rows.append(
            f'<tr><th scope="row">{title}</th>'
            + "".join(f"<td>{col[i]}</td>" for col in panels)
            + "</tr>"
        )
    header = "".join(f'<th scope="col">{col[0]}°{col[1]}</th>' for col in panels)
    return f"""<p>Rotate two unit rows apart. With gain at most one, how many channels and how much
        energy do we need for exact recovery? Then keep only the horizontal line and measure the
        fraction of squared length each row loses.</p>
        <table class="vt-table angles" aria-label="Two rows as their angle increases">
        <thead><tr><th scope="col">Angle</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>
        <p class="vt-caption">The line bisects the angle. The vertical distance from either tip
        to that line is sin(θ/2). Its square gives the last row. The line approximation has no energy constraint.</p>"""


def quantizer_grid():
    rows = []
    for name, scale, step, ans in (
        ("Original", 1, 1, "0"),
        ("Double w", 2, 1, "0.5"),
        ("Double both", 2, 2, "0"),
    ):
        code = int(0.4 * scale > step / 2)
        ticks = []
        for i in (-1, 0, 1):
            x = 152 + i * step * 66
            ticks.append(
                f'<circle cx="{x}" cy="46" r="5" fill="var(--green)"/>'
                f'<text x="{x}" y="68">{str(i * step).replace("-", "−")}</text>'
            )
        x, center = 152 + 0.4 * scale * 66, 152 + code * step * 66
        img = plot(
            f'''<path d="M6 46H298" class="vt-axis"/>
            <path d="M{152 - step * 33} 15V53M{152 + step * 33} 15V53" class="vt-rule"/>
            {"".join(ticks)}<path d="M{x} 25L{center} 46" class="vt-second" data-round/>
            <rect x="{x - 5}" y="20" width="10" height="10" class="vt-cursor" data-weight/>
            <circle cx="{center}" cy="46" r="9" class="vt-first" data-selected/>
            <text x="{x}" y="13" data-w>{0.4 * scale:g}</text>''',
            f"Multiply the input by {scale}, then round to the nearest of minus {step}, zero and {step}.",
            view="0 0 304 74",
        )
        rows.append(
            f'<tr data-scale="{scale}" data-step="{step}"><th scope="row">{name}</th>'
            f"<td>{img}</td><td><b data-restored>{ans}</b></td></tr>"
        )
    return f"""<div data-visual="rounding">
        <p>Round the square to the nearest dot. Dashed lines mark ties, which go to zero.
        Divide the rounded value by the input scale in the last two rows.</p>
        {slider("weight-grid", "Original weight w", 0, 1, 0.4, 0.01, [(0.25, "¼"), (0.4, "0.4"), (0.5, "½"), (0.75, "¾")])}
        <table class="vt-table grid-table" aria-label="Rounding before and after rescaling">
        <thead><tr><th scope="col">Scale</th><th scope="col">Point and grid</th><th scope="col">Back in<br>original units</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
        <p class="vt-answer" role="status">At w = 0.4, doubling only the point moves it across 0.5.
        Doubling the grid moves that boundary to 1.</p></div>"""


def cache_corners():
    """At q=(0, log(2)/2), draw each key with area proportional to its share."""
    corners = ((-1, 2, 1), (1, 2, 1), (-1, -2, 1), (1, -2, 1))
    rows = []
    for name, keys, label in (
        ("Corners", corners, "Four corners at x = ±1 and y = ±2"),
        ("Horizontal", ((-1, 0, 2), (1, 0, 2)), "Left and right at x = ±1"),
        ("Vertical", ((0, 2, 2), (0, -2, 2)), "Top and bottom at y = ±2"),
        ("Triangle", ((0, 2, 2), (-sqrt(2), -2, 1), (sqrt(2), -2, 1)), "One upper key and two lower keys"),
    ):
        weights = [a * 2 ** (y / 2) for _, y, a in keys]
        mass = sum(weights)
        slope = sum(w * x * x for w, (x, _, _) in zip(weights, keys)) / mass
        marks = '<path d="M8 60H112M60 4V116" class="vt-grid"/><path d="M40 20H80V100H40Z" class="vt-rule"/>'
        for (x, y, a), w in zip(keys, weights):
            color = "green" if x > 0 else "violet" if x < 0 else "ink"
            marks += (f'<circle cx="{60 + 20 * x:g}" cy="{60 - 20 * y}" r="{18 * sqrt(w / mass):g}" '
                      f'data-x="{x}" data-y="{y}" data-mass="{a}" fill="var(--{color})"/>')
        drawing = plot(marks, label, view="0 0 120 120")
        rows.append(f"""<tr><th scope="row"><span>{drawing}{name}</span></th>
            <td data-slope>{slope:g}</td><td data-total>{mass:g}</td>
            <td data-answer>{30 / (1 + mass):g}</td></tr>""")
    return f"""<div data-visual="corners">
        <p>The dashed rectangle marks the four corners. As the query moves up,
        each disk’s area shows its share of the group’s weight.</p>
        {slider("corner-ratio", "Weight of a top corner", 1, 4, 2, 0.05, [(1, "Equal"), (2, "Double"), (4, "Quadruple")], unit="×")}
        <p class="vt-caption" data-query>Each top corner weighs 2 and each bottom corner weighs 0.5.</p>
        <table class="vt-table corner-table" aria-label="Local horizontal slope, group mass and answer after adding value 30">
        <thead><tr><th scope="col">Group</th><th scope="col">Slope</th>
        <th scope="col">Mass</th><th scope="col">Answer</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
        <p class="vt-answer" role="status">The horizontal pair gives 6. The four corners give 5.</p>
        <p class="vt-caption">Slope and mass refer to the group alone. Slope measures the change in its answer
        per unit step to the right. Only the last column includes the extra slot of value 30.</p></div>"""


def cache_swap():
    rows = []
    for name, pct, a, b in (("−q", 75, 3, 5), ("0", 50, 4, 4), ("+q", 25, 5, 3)):
        bars = f"""<div class="vt-weights" aria-hidden="true"><span style="width:{pct}%"></span></div>
              <span data-ratio>{pct}% · {100 - pct}%</span>"""
        rows.append(f"""<tr><th scope="row">{name}</th><td>{bars}</td>
              <td data-a>{a}</td><td data-b>{b}</td><td>4</td></tr>""")
    return f"""<div data-visual="swap">
        <p>Keep keys −1 and +1. Cache A stores values (2, 6). Cache B stores (6, 2).
        A single slot stores 4. Each strip shows the share of the first key on the left and the second on the right.</p>
        {slider("share-key", "Larger attention share", 50, 95, 75, 1, [(50, "Equal"), (75, "3 to 1"), (90, "9 to 1")], unit="%")}
        <p class="vt-caption" data-q>Take q = (log 3)/2 ≈ 0.5493. Compare the middle row with its two neighbors.</p>
        <table class="vt-table cache-table" aria-label="Responses before and after swapping the values">
        <thead><tr><th scope="col">Query</th><th scope="col">Key weights</th>
        <th scope="col">A</th><th scope="col">B</th><th scope="col">One slot</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
        <p class="vt-answer" role="status">All three agree at zero. On either outside query, swapping the
        values changes the answer by 2. The single slot misses each answer by 1.</p></div>"""


def seats():
    """Two measured orders plus the remaining cells in a three-by-three design."""
    rows = []
    for i, f in enumerate((0, 2, -2)):
        cells = [f'<th scope="row">{4+i}</th>']
        for j, bias in enumerate((6, -6, 0)):
            order = (i - j) % 3
            model = f + bias
            score = model + (4, -4, 0)[i] if order == 2 else model
            more = f' data-seat="{i}"' if order == 2 else ""
            mark = "●▲□"[order]
            cells.append(f'<td class="round-{order}"{more}>'
                         f'<span aria-label="Order {order+1}" role="img">{mark}</span>'
                         f'<b>{str(score).replace("-", "−")}</b></td>')
        rows.append("<tr>"+"".join(cells)+"</tr>")
    control = slider("seat-shift", "Transfer from answer 5 to answer 4", 0, 4, 4, .5,
                     ((0, "Exact fit"), (2, "Two points"), (4, "Four points")))
    return f'''<div data-visual="seats">
      <div class="seat-key"><span>● First order</span><span>▲ Second</span><span>□ Third</span></div>
      <table class="vt-table seat-grid" aria-label="Centered scores for each answer in each seat">
        <thead><tr><th scope="col">Answer</th><th scope="col">Seat 1</th>
        <th scope="col">Seat 2</th><th scope="col">Seat 3</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
      <p>The squares show the test scores. Read them from left to right for the order 6, 4, 5.
      The fitted model predicts 4, −6, 2.</p>
      {control}
      <div role="status" class="vt-answer">The test gives 4, −2, −2. Answer 6 still wins.
      Two scores miss the prediction by 4 points each.</div></div>'''


def mixing():
    """Two independent cost scales. Both start at zero and share the same unit."""
    control = slider("mix-angle", "Turn the balanced axes", 0, 45, 30, 1,
                     ((0, "No mixing"), (30, "30°"), (45, "Equal diagonals")), unit="°")
    return f'''<div data-visual="mixing">
      <div class="mix-plane">
        <svg role="img" aria-label="A covariance ellipse with two perpendicular axes turned 30 degrees"
             viewBox="-108 -101 216 202">
          <ellipse rx="84" ry="48.4974" fill="var(--mist)" stroke="var(--green)" stroke-width="1.25"/>
          <path d="M-92 0H92 M0 -92V92" class="vt-axis" stroke-dasharray="3 3"/>
          <g data-axes transform="rotate(-30)">
            <path d="M-84 0H84" class="vt-first"/><path d="M0 84V-84" class="vt-second"/>
            <circle cx="84" cy="0" r="4" fill="var(--green)"/>
            <rect x="-4" y="-88" width="8" height="8" fill="var(--violet)"/>
          </g>
          <circle r="2.5" fill="var(--ink)"/>
        </svg>
        <div><p>At <b data-turn>30°</b>, both matrices have the same diagonal.</p>
        <div class="mix-values"><span>● First</span><b data-first>2.5</b>
          <span>■ Second</span><b data-second>1.5</b></div></div>
      </div>
      {control}
      <div class="mix-costs">
        <span>Channel cost</span><i><i style="width:85%"></i></i><b>8.5</b>
        <span>Row cost</span><i><i style="width:80%"></i></i><b>8</b>
        <span>Delete second</span><i><i style="width:22.5%"></i></i><b>2.25</b>
      </div>
      <div role="status" class="vt-answer">Mixing saves 1.5 on the channel cost.
      Deleting the second coordinate now costs 2.25 instead of 1.</div></div>'''


def worked_html(key):
    title, draw = {
        "seats": ("An answer in every seat", seats),
        "mixing": ("A rotation that makes deletion more expensive", mixing),
    }[key]
    return (f'<figure class="practice-table" id="worked-{key}"><figcaption>{title}</figcaption>'
            + draw() + '</figure>')


def worked_markdown(key):
    return {
        "seats": """**An answer in every seat.** The circle marks the first order, the triangle the second and the square the test.

| Answer | Seat 1 | Seat 2 | Seat 3 |
|---|---:|---:|---:|
| 4 | ● 6 | □ −2 | ▲ 0 |
| 5 | ▲ 8 | ● −4 | □ −2 |
| 6 | □ 4 | ▲ −8 | ● −2 |

Read the squares left to right. Two scores differ from the prediction by four points, and the winner stays the same.""",
        "mixing": """**A rotation that makes deletion more expensive.** Both matrices have the same diagonal at every angle.

| Turn | First | Second | Channel cost | Row cost | Delete second |
|---|---:|---:|---:|---:|---:|
| 0° | 3 | 1 | 10 | 8 | 1 |
| 30° | 2.5 | 1.5 | 8.5 | 8 | 2.25 |
| 45° | 2 | 2 | 8 | 8 | 4 |""",
    }[key]
