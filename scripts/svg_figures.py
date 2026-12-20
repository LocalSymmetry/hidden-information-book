"""Figures for the Gnomon web book. Scale the marks, let the type reflow."""
from typing import NamedTuple

from activation_geometry import activation_comparison, key_directions, ray_wall, same_radius


class Diagram(NamedTuple):
    number: str
    question: str
    body: str
    takeaway: str
    # Supply the givens when the takeaway refers to a drawing absent from Markdown.
    setup: str = ""


def masthead() -> str:
    """Successive odd gnomons. Leave a heavier outline on the newest L."""
    tiles = []
    for row in range(5):
        for col in range(5):
            x, y = 4 + 40 * col, 164 - 40 * row
            new = max(row, col) == 4
            fill = "var(--yellow)" if new else "var(--paper)"
            tiles.append(f'<rect x="{x}" y="{y}" width="36" height="36" fill="{fill}" stroke="var(--slate)"/>')
            if not new:
                tiles.append(f'<circle cx="{x+18}" cy="{y+18}" r="3.4" fill="var(--ink)"/>')
    for k in range(1, 6):
        side = 40 * k
        tiles.append(f'<path d="M2 {202-side}h{side}v{side}" fill="none" stroke="var(--ink)" '
                     f'stroke-width="{2.5 if k == 5 else 1.5}"/>')
    return ('<svg viewBox="0 0 204 204" role="img" aria-label="Four rows of four dotted tiles, '
            'with five new tiles across the top and four down the right side.">'
            + "".join(tiles) + '</svg>')


# Tiny previews of the six experiments. Navigation and labels are ordinary links.
def thumbnail(key: str) -> str:
    if key == "cycles":
        marks = "".join(
            f'<rect x="{13+10*c}" y="{3+9*r}" width="7" height="6" '
            f'fill="var(--{"green" if (c<2)==(r<2) else "violet"})"/>'
            for r in range(4) for c in range(4) if (r+c) % 4 != 1)
    elif key == "noise":
        marks = ('<circle cx="32" cy="20" r="17"/><path d="M10 20H54M32 0V40" stroke="var(--rule)"/>'
                 '<path d="M32 20L20 8" stroke-width="2"/><rect x="17" y="5" width="6" height="6" fill="var(--yellow)"/>')
    elif key == "cancellation":
        marks = ('<circle cx="32" cy="20" r="17"/><circle cx="32" cy="20" r="8.5" stroke-dasharray="3 2"/>'
                 '<path d="M4 20H60" stroke="var(--slate)"/>'
                 '<path d="M15 17v6M32 17v6M49 17v6" stroke-width="6"/>'
                 '<path d="M23.5 17v6M40.5 17v6" stroke-width="6" stroke="var(--violet)"/>')
    elif key == "readers":
        marks = ('<path d="M2 10H62M2 30H62M32 2V38" stroke="var(--slate)"/>'
                 '<path d="M6 10h9M24 30h9" stroke-width="7"/><path d="M49 10h9M33 30h9" stroke-width="7" stroke="var(--violet)"/>')
    elif key == "sink":
        marks = ('<path d="M2 35L62 4" stroke-width="2"/><path d="M2 18H62" stroke-dasharray="4 2" '
                 'stroke="var(--violet)" stroke-width="2"/><rect x="32" y="15" width="6" height="6" fill="var(--yellow)"/>')
    elif key == "needles":
        marks = "".join(f'<path d="M{7+7*i} 36V{4 if i==0 else 15}" stroke-width="5" '
                        f'stroke="var(--{"green" if i<2 else "violet"})"/>' for i in range(8))
    else:
        raise KeyError(key)
    return '<svg viewBox="0 0 64 40" fill="none" stroke="currentColor" aria-hidden="true">' + marks + '</svg>'


def roadmap(interactive: dict, spans: list[tuple[int, int]]) -> str:
    topics = ("Data models", "Reliability", "Activations", "Learning", "Quantization and loops", "KV caches")
    rows = []
    for part, topic, (first, last), (key, fig) in zip(
            ("I", "II", "III", "IV", "V", "VI"), topics, spans, interactive.items(), strict=True):
        rows.append(f'''<li>
          <a href="ch{first:02d}.html"><span class="track-tag">Part {part} · Ch. {first}–{last}</span>{topic}</a>
          <a href="ch{fig.chapter:02d}.html#fig-{key}">{thumbnail(key)}
          <span><span class="track-tag">Figure {fig.number}</span>{fig.question}</span></a>
        </li>''')
    return '<nav class="roadmap" aria-label="Parts and interactive figures"><ol>' + "".join(rows) + '</ol></nav>'


def transactions() -> str:
    return """
    <div class="ledger">
      <div></div><b>Bank A · Fraud</b><b>Bank B · Normal</b>
      <span>High risk</span><div><strong>$1,000</strong><i style="width:100%"></i></div>
      <div>$10<i style="width:1%"></i></div>
      <span>Safe</span><div>$10<i style="width:1%"></i></div>
      <div><strong>$1,000</strong><i style="width:100%"></i></div>
      <svg aria-hidden="true" viewBox="0 0 200 26" preserveAspectRatio="none">
        <path d="M50 1V13H150V1M100 13V26" stroke="var(--slate)" fill="none"/>
      </svg>
      <span>Both banks</span><strong>2 purchases · $1,010 total · 1 high risk</strong>
    </div>"""


def prefix_shift() -> str:
    groups = []
    for model, before, after in (("Bag of words", 421, 419), ("Position features", 424, 222)):
        bars = "".join(
            f'<div class="test-row"><span>{name}</span><div><i style="width:{n/5}%"></i></div><b>{n}</b></div>'
            for name, n in (("Original", before), ('With “please”', after)))
        groups.append(f'<div class="test-pair"><strong>{model}</strong><span>{before-after} fewer correct</span></div>{bars}')
    return ('<div class="test-plot"><div class="test-row"><span>Correct</span>'
            '<div class="axis"><span>0</span><span>250</span><span>500</span></div></div>'
            + "".join(groups) + '</div>')


def one_error() -> str:
    # Enumerate the complete radius-one sets, including the word itself.
    groups = []
    for n in (2, 3):
        left = [f"{w:0{n}b}" for w in range(2**n) if w.bit_count() <= 1]
        right = [f"{w:0{n}b}" for w in range(2**n) if n - w.bit_count() <= 1]
        shared = set(left) & set(right)
        rows = []
        for word, words in (("0" * n, left), ("1" * n, right)):
            readings = "".join(
                f'<span class="common">{s}</span>' if s in shared else f'<span>{s}</span>'
                for s in words)
            rows.append(f'<div><b>{word}</b><span aria-label="could produce">→</span><div>{readings}</div></div>')
        note = "Two readings fit both" if shared else "No reading fits both"
        groups.append(f'<div class="words"><strong>{n} copies</strong>{"".join(rows)}<span>{note}</span></div>')
    return ('<p>Send one bit repeatedly. At most one copy can change. Each row lists every possible reading.</p>'
            '<div class="word-pairs">' + "".join(groups) + '</div>')


def parity() -> str:
    # These three activations already vanish at the origin.
    from math import exp, tanh
    rows = []
    for name, fn in (("tanh", tanh), ("ReLU", lambda x: max(0, x)), ("SiLU", lambda x: x/(1+exp(-x)))):
        left, right = fn(-1), fn(1)
        cells = []
        for value in (left, right, (right+left)/2, (right-left)/2):
            length = 50 * abs(value)
            start = 50 - length if value < 0 else 50
            number = f'{value:.3f}'.replace("-", "−")
            cells.append(f'<div><b>{number}</b><span><i style="width:{length}%;left:{start}%"></i></span></div>')
        rows.append(f'<div class="parity-row"><strong>{name}</strong>{"".join(cells)}</div>')
    return ('''<p>Probe −1 and +1. The even part is the average of the two responses.
        The odd part at +1 is half the second response minus half the first.</p>
        <div class="parity-row"><span></span><span>φ(−1)</span><span>φ(+1)</span><span>Even</span><span>Odd</span></div>'''
        + "".join(rows))


def tangent() -> str:
    rows = []
    for r, gain in (("1", 1), ("0.1", 10)):
        rows.append(f'''<div class="tangent-row"><b>r = {r}</b>
          <div><i></i></div><div><i style="width:{10*gain}%"></i></div><strong>{gain}×</strong></div>''')
    return (key_directions() + '''<p>Hold the tangent step fixed. Compare its length before and after
        applying the RMSNorm derivative, with no learned gain.</p>
        <div class="tangent-row"><span>RMS</span><span>Input</span><span>Output</span><span>Gain</span></div>'''
        + "".join(rows))


def decisions() -> str:
    # Matched-byte comparisons to stock L from §17.3. Separate scales and units.
    data = (("IQ2_XXS", 37.96, 4.4), ("IQ2_XS", 25.00, 6.6), ("Q4_K_M", 21.47, 3.8), ("IQ3_XXS", 25.10, -3.6))
    rows = []
    for name, kl, pp in data:
        change = f"{pp:+.1f}".replace("-", "−")
        rows.append(f'''<div class="decision-row">
          <span>{name}</span>
          <div>{kl:.2f}%<span><i style="width:{100*kl/40}%"></i></span></div>
          <div class="{'decline' if pp<0 else ''}">{'× ' if pp<0 else ''}{change} pp
            <span><i style="left:{50+min(0,pp)*50/7}%;width:{abs(pp)*50/7}%"></i></span>
          </div></div>''')
    return ('''<p>Qwen3-4B against stock L at the same byte count. Each row compares one format.</p>
        <div class="decision-row"><span>Format</span><span>Mean KL reduction</span><span>Accuracy change</span></div>'''
        + "".join(rows) + '<div class="decision-row"><span></span><small>0 to 40%</small><small>−7 to +7 pp</small></div>')


def risk() -> str:
    rho, sigma = 1.5, .01
    bars = []
    for t in range(4, 11):
        s = (rho**(2*t) - 1) / (rho**2 - 1)
        estimate, drift = 1/t + 1/s, sigma**2 * s
        bars.append(f'''<div class="risk-stack">
          <b style="bottom:{(estimate+drift)*250}%">{estimate+drift:.3f}</b>
          <i style="height:{estimate*250}%"></i><i style="height:{drift*250}%"></i><span>{t}</span></div>''')
    return ('''<p>Lab 4, with ρ = 1.5 and σ = 0.01. The height of each stack gives total risk.</p>
        <div class="risk-key"><span>Estimation error</span><span>Added drift</span></div>
        <div class="risk"><div class="ruler"><span>0.4</span><span>0.3</span><span>0.2</span><span>0.1</span><span>0</span></div>'''
        + "".join(bars) + '</div><div class="passes">Passes T</div>')


def merge() -> str:
    return """
    <p>The two keys have the same projection onto the query subspace. Each rectangle has width equal to its mass and height equal to its value. Its area gives their product.</p>
    <div class="merge">
      <span>Two slots</span><div><b>2 × 10</b><b>3 × 20</b></div><strong>80</strong>
      <span>One slot</span><div><b>5 × 16</b></div><strong>80</strong>
    </div>
    <p>Every allowed query multiplies each term by the same factor. Before and after the merge,
       the numerator gets 80 times that factor and the denominator gets 5 times it.</p>"""


# One question and one takeaway per diagram, shared with the continuous manuscript.
FIGURES = {
    "fig01_fibers": Diagram(
        "1.1", "Which purchase went to the high-risk merchant?", transactions(),
        "Both banks report one high-risk purchase out of two and $1,010 in all. "
        "Sum high-risk spending during the rollup and the records separate again. "
        "Bank A gives $1,000 and Bank B gives $10."),
    "fig02_sandwich": Diagram(
        "3.1", "What changed when we added “please”?", prefix_shift(),
        "On the same 500 TREC questions, the position model lost 202 correct answers on balance. "
        "Bag of words lost two. Even that small change rules out exact invariance."),
    "fig03_codes_svd": Diagram(
        "5.1", "Can you tell which bit was sent?", one_error(),
        "With two copies, 01 and 10 can each come from either 00 or 11. "
        "With three copies, a single error still leaves two votes for the original bit."),
    "fig04_activations": Diagram(
        "7.1", "What survives when the input changes sign?", parity(),
        "At ±1 the two tanh responses cancel in the average. ReLU and SiLU both have odd part 0.5 at +1, "
        "but their even parts differ. All three activations vanish at the origin."),
    "geometry": Diagram(
        "7.3", "Which activations can tell the two triangles apart?", activation_comparison(),
        "The two triangles have opposite masses on each diameter. The antipodal differences are ±2 "
        "and the sums are zero. With zero bias, tanh, sigmoid and two ReLU hidden layers can detect "
        "the discrepancy. One ReLU layer, SiLU and GELU miss it.",
        setup="Around the unit circle place six equally spaced points starting at (1, 0). "
              "Alternate +1 and −1. The positive and negative vertices form two equilateral triangles "
              "with the same center. Each line balances, yet each ray carries +1 or −1."),
    "same_radius": Diagram(
        "8.1", "Can we add all the masses on the same circle?", same_radius(),
        "Point a ReLU probe to the right. Only the rightmost point contributes, giving +1. "
        "Point it up and the answer is −1. Pooling the whole circle would erase both readings. "
        "This is why the profile keeps a line index as well as a radius.",
        setup="Place +1 at both ends of the horizontal diameter of a unit circle and −1 at both "
              "ends of the vertical diameter. The two antipodal sums are +2 and −2."),
    "ray_wall": Diagram(
        "9.1", "Can a second ReLU layer pick out just one vertex?", ray_wall(),
        "At v = (1, 0) the probe returns 1. At the other five vertices it returns zero. "
        "Now put +2 at v and −1 at 2v. Every bias-free ReLU network gives 2F(v) − F(2v) = 0, "
        "however many layers we use.",
        setup="Use the six vertices of Figure 7.3. From the positive parts of x, −x, y and −y "
              "in the first hidden layer, form F(x, y) = ReLU(x − |y|) in the second."),
    "fig05_outliers_rmsnorm": Diagram(
        "10.1", "What happens to the same sideways error on a smaller key?", tangent(),
        "For a tangential perturbation, reducing the stabilized RMS from 1 to 0.1 multiplies the local gain by ten. "
        "The radial gain is ε/r³ and vanishes at zero stabilizer for a nonzero key.",
        setup="Draw a circle centered at zero through the tip of the key. From the tip, draw two "
              "equal steps, one tangent to the circle and one along the outward radius."),
    "fig06_attention_sink": Diagram(
        "17.1", "Did a better KL score protect the answer?", decisions(),
        "All four formats reduced mean KL across five domains. IQ3_XXS cut it by 25.10% "
        "and still lost 3.6 percentage points on MMLU-Pro-500, missing the guardrail."),
    "fig07_loops_horizon": Diagram(
        "18.1", "Does the eighth observation help?", risk(),
        "From seven to eight passes, estimation error falls from 0.1472 to 0.1269. "
        "Drift more than offsets the gain. Total risk rises from 0.1704 to 0.1794."),
    "fig08_kv_axes": Diagram(
        "19.1", "When can two cache slots answer as one?", merge(),
        "With equal projected keys, a mass of 2 at value 10 and a mass of 3 at value 20 "
        "can be replaced by mass 5 at value 16. Every query in the subspace gets the same answer, "
        "even with other slots present."),
}
