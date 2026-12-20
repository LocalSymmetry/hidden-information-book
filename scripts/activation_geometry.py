"""Scale drawings for Part III. SVG coordinates use a downward vertical axis."""
from math import sqrt


def signed(n: int) -> str:
    return f"{n:+d}".replace("-", "−") if n else "0"


def mass(x, y, value, *, position=None, radius=16):
    """Keep the sign inside the mark, distinct from its position on an axis."""
    label = signed(value)
    data, tick = "", ""
    if position is not None:
        data = f' data-v="{position}" data-mass="{value}"'
        tick = f'<text class="axis-tick" y="38">{signed(position)}</text>'
    color = "green" if value > 0 else "violet"
    return (f'<g class="mass" transform="translate({x} {y})" fill="var(--{color})"{data}>'
            f'<circle r="{radius}"/><text y="6">{label}</text>{tick}</g>')


def probe_patterns() -> str:
    """The experiment reads its inputs from these same printable diagrams."""
    ring = "".join(mass(132 + 50*v, 112, t, position=v)
                   for v, t in zip(range(-2, 3), (1, -2, 2, -2, 1), strict=True))
    ray = "".join(mass(18 + 66*v, 112, t, position=v)
                  for v, t in enumerate((1, -2, 1), 1))
    return f"""
    <div class="mass-maps">
      <div data-pattern="Ring">
        <b>Ring · two radii and the center</b>
        <svg class="geometry" viewBox="0 0 264 224" role="img"
          aria-label="Signed masses on one diameter. Both points at radius 2 carry +1. Both points at radius 1 carry −2. The center carries +2.">
          <circle cx="132" cy="112" r="100" class="guide" data-part="1"/>
          <circle cx="132" cy="112" r="50" class="guide" data-part="0" stroke-dasharray="5 4"/>
          <path d="M6 112H258" stroke="var(--ink)" stroke-width="1.5"/>
          <text class="axis-tick" x="132" y="18">r = 2</text>
          <text class="axis-tick" x="132" y="68">r = 1</text>
          {ring}
        </svg>
      </div>
      <div data-pattern="Ray">
        <b>Ray · three equal steps from 0</b>
        <svg class="geometry" viewBox="0 0 264 224" role="img"
          aria-label="One ray from the origin. The masses at 1, 2 and 3 are +1, −2 and +1.">
          <path d="M18 112H256" stroke="var(--ink)" stroke-width="2"/>
          <path d="M258 112l-14 -7v14Z"/><circle cx="18" cy="112" r="4"/>
          <text x="18" y="150">0</text>
          <path d="M18 81V70H216V81M84 81V70M150 81V70" fill="none" stroke="var(--slate)"/>
          <text x="51" y="62">1</text><text x="117" y="62">1</text><text x="183" y="62">1</text>
          {ray}
        </svg>
      </div>
    </div>"""


def triangles(mode: str) -> str:
    """Keep all six locations fixed. The last two views plot D and P at each point."""
    radius = 84
    h = round(radius * sqrt(3) / 2, 3)
    vertices = ((radius, 0), (-radius/2, -h), (-radius/2, h))
    marks = []
    for x, y in vertices:
        for sign in (1, -1):
            px, py = sign*x, sign*y
            if mode == "sum":
                marks.append(f'<g transform="translate({px} {py})"><circle r="16" class="null"/>'
                             '<text y="6">0</text></g>')
            else:
                marks.append(mass(px, py, sign * (2 if mode == "difference" else 1)))

    circle = f'<circle r="{radius}" class="guide"/>'
    if mode == "input":
        drawing = (circle + f'<path d="M84 0L-42 -{h}V{h}Z" stroke="var(--green)" '
                   f'stroke-width="3" fill="none"/><path d="M-84 0L42 -{h}V{h}Z" '
                   'stroke="var(--violet)" stroke-width="3" stroke-dasharray="7 4" fill="none"/>')
        label = "The positive triangle points right. The negative triangle points left. They share the same center."
    elif mode == "lines":
        drawing = "".join(f'<path transform="rotate({a})" d="M-109 0H109" stroke="var(--{color})" '
                          f'stroke-width="{width}"/>' for a, color, width in
                          ((60, "slate", 2), (-60, "slate", 2), (0, "ink", 4)))
        label = "Three lines through zero. Each joins a mass of +1 to a mass of −1."
    elif mode == "rays":
        drawing = "".join(
            f'<g transform="rotate({a})" fill="var(--{color})">'
            '<path d="M9 -2H49V-8L64 0 49 8V2H9Z"/></g>'
            for a, color in zip(range(0, 360, 60), ("green", "violet") * 3, strict=True))
        label = "Six outward rays. Three carry +1 each and the three opposite rays carry −1 each."
    elif mode == "sector":
        drawing = ('<path d="M112 -98H98L0 0 98 98H112Z" fill="var(--yellow-tint)"/>' + circle +
                   '<path d="M98 -98L0 0 98 98" stroke="var(--ink)" stroke-width="1.8" fill="none"/>'
                   '<path d="M0 0H84" stroke="var(--green)" stroke-width="2"/>'
                   '<circle cx="84" r="21" fill="none" stroke="var(--green)" stroke-width="2"/>')
        label = "Only the rightmost vertex at (1, 0) falls between the rays y = x and y = −x with x positive."
    elif mode in ("difference", "sum"):
        drawing = (circle + '<path d="M-84 0H84" stroke="var(--ink)" stroke-width="2"/>'
                   f'<path d="M-42 -{h}L42 {h}M-42 {h}L42 -{h}" stroke="var(--rule)" stroke-width="2"/>')
        label = ("Subtract the opposite mass at every point. The three positive vertices give +2 each "
                 "and the other three give −2 each." if mode == "difference" else
                 "Add the opposite mass at every point. All six sums are zero.")
    else:
        raise ValueError(mode)
    return f"""<svg class="geometry triangles" viewBox="-112 -98 224 196" role="img" aria-label="{label}">
      {drawing}<circle r="4"/>{"".join(marks)}
      <text x="-84" y="38" class="axis-tick">−v</text><text x="84" y="38" class="axis-tick">v</text>
      </svg>"""


def activation_comparison() -> str:
    return f"""
    <div class="triangle-input">{triangles("input")}
    <p>Put +1 at the corners of an equilateral triangle on the unit circle and −1 at the
    opposite corners. The two triangles have equal weight and the same center.
    Thus M₀ = 0 and M₁ = 0. Follow the horizontal pair from −v to v.</p></div>
    <div class="geometry-pair">
      <div><strong>One ReLU layer</strong><span>Sum by line</span>
        {triangles("lines")}<b>−1 + 1 = 0</b></div>
      <div><strong>Two ReLU layers</strong><span>Read by ray</span>
        {triangles("rays")}<b>Left −1 &nbsp; Right +1</b></div>
    </div>
    <p>What if we combine each mass with its opposite? The circles below show the resulting
    pair statistics. The equations work out the rightmost point v.</p>
    <div class="geometry-pair">
      <div><strong>tanh &amp; sigmoid</strong><span>Subtract opposites</span>
        {triangles("difference")}<b>D<sub>v</sub> = 1 − (−1) = 2</b></div>
      <div><strong>SiLU &amp; GELU</strong><span>Add opposites</span>
        {triangles("sum")}<b>P<sub>v</sub> = 1 + (−1) = 0</b></div>
    </div>"""


def same_radius() -> str:
    return f"""
    <div class="geometry-note">
      <svg class="geometry" viewBox="0 0 264 222" role="img"
           aria-label="A unit circle with +1 at the two ends of the horizontal diameter and −1 at the two ends of the vertical diameter.">
        <circle class="guide" cx="132" cy="111" r="88"/>
        <path d="M44 111H220" stroke="var(--green)" stroke-width="2.5"/>
        <path d="M132 23V199" stroke="var(--violet)" stroke-width="2.5" stroke-dasharray="6 4"/>
        <circle cx="132" cy="111" r="4"/>
        {mass(44, 111, 1)}{mass(220, 111, 1)}{mass(132, 23, -1)}{mass(132, 199, -1)}
        <text x="220" y="149" class="axis-tick">u₁</text><text x="171" y="29" class="axis-tick">u₂</text>
        <text x="44" y="149" class="axis-tick">−u₁</text><text x="171" y="205">−u₂</text>
      </svg>
      <div><b>One radius, two lines</b>
        <p>All four points lie at distance 1. Their masses add to zero around the circle.</p>
        <p>Take opposite points in pairs. Each difference is zero, but the two sums have opposite signs.</p>
        <div class="pair-sums"><span>Horizontal</span><b>1 + 1 = 2</b>
          <span>Vertical</span><b>−1 − 1 = −2</b></div>
      </div>
    </div>"""


def ray_wall() -> str:
    return f"""
    <p>Return to the <a href="ch07.html#fig-geometry">six points of Figure 7.3</a>. The first hidden layer computes the positive parts
    of x, −x, y and −y. The next combines them to give <b>F(x, y) = ReLU(x − |y|)</b>.</p>
    <div class="geometry-pair">
      <div><strong>Six directions</strong><span>Only x &gt; |y| passes</span>
        {triangles("sector")}<b>1 × 1 = 1</b></div>
      <div><strong>One direction</strong><span>Double the distance</span>
        <svg class="geometry triangles" viewBox="0 0 224 196" role="img"
             aria-label="Mass +2 at v and −1 at twice v. The probe value doubles from 1 to 2.">
          <path d="M12 98H214" stroke="var(--ink)" stroke-width="2"/>
          <path d="M222 98l-14 -7v14Z"/><circle cx="12" cy="98" r="4"/>
          <path d="M92 78V62M172 78V26" stroke="var(--slate)" stroke-dasharray="3 3"/>
          <text x="92" y="56">F(v) = 1</text><text x="172" y="19">F(2v) = 2</text>
          {mass(92, 98, 2)}{mass(172, 98, -1)}
          <text x="12" y="136">0</text><text x="92" y="136">v</text><text x="172" y="136">2v</text>
          <path d="M12 150v10H172v-10M92 150v10" class="guide"/>
          <text x="52" y="182">1</text><text x="132" y="182">1</text>
        </svg>
        <b>2 × 1 − 1 × 2 = 0</b></div>
    </div>"""


def key_directions() -> str:
    return """
    <div class="geometry-note">
      <svg class="geometry" viewBox="0 0 264 182" role="img"
           aria-label="A key k runs from the center to the right edge of a circle. At its tip, one step points up along the tangent and another points right along the radius.">
        <circle cx="85" cy="92" r="76" class="guide" stroke-dasharray="5 4"/>
        <path d="M85 92H161" stroke="var(--ink)" stroke-width="2.5"/>
        <path d="M161 92l-13 -6v12Z"/><circle cx="85" cy="92" r="4"/>
        <text x="85" y="115">0</text><text x="122" y="83">k</text>
        <path d="M161 92V30" stroke="var(--violet)" stroke-width="3"/>
        <path d="M161 27l-7 14h14Z" fill="var(--violet)"/>
        <path d="M161 92H223" stroke="var(--green)" stroke-width="3"/>
        <path d="M226 92l-14 -7v14Z" fill="var(--green)"/>
        <path d="M161 79H174V92" fill="none" stroke="var(--ink)" stroke-width="1.5"/>
        <text x="212" y="36" fill="var(--violet)">Tangent</text>
        <text x="207" y="119" fill="var(--green)">Radial</text>
      </svg>
      <div><b>Two steps of equal length</b>
        <p>A tangent step turns the key. The key’s length changes only to second order.
        RMSNorm multiplies the step by <b>1/r</b> to first order.</p>
        <p>A radial step lengthens the key along its current direction.
        Its local gain is <b>ε/r³</b>.</p>
      </div>
    </div>"""
