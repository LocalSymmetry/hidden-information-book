"""Figures for the Gnomon web book. Scale the marks, let the type reflow."""
from typing import NamedTuple

from river_table import river_table
from loop_figures import signed_writes, probability_chord, mass_room
from activation_reference import activation_reference
from activation_atlas import activation_atlas, geometry_key
from comparison_plates import (turn_triangles, box_grid, shear_paths, message_trees,
                               read_graphs, key_projection, grouped_queries)
from visual_tables import (cache_corners, cache_swap, hinge_sweep, learning_modes, order_area, parity_readers,
                           quantizer_grid, reader_angle, slow_modes, slider)

from activation_geometry import activation_comparison, key_directions, ray_wall, same_radius


class Diagram(NamedTuple):
    number: str
    question: str
    body: str
    takeaway: str
    # Supply the givens when the takeaway refers to a drawing absent from Markdown.
    setup: str = ""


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
      <div></div><b>Bank A · Flagged</b><b>Bank B · Unflagged</b>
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
        bars.append(f'''<div class="risk-stack{' best-risk' if t == 7 else ''}" role="img"
          aria-label="Pass {t}. Estimation {estimate:.4f}, drift {drift:.4f}, total {estimate+drift:.4f}">
          <b style="bottom:{(estimate+drift)*250}%">{estimate+drift:.3f}</b>
          <i style="height:{estimate*250}%"></i><i style="height:{drift*250}%"></i><span>{t}</span></div>''')
    control = slider("drift-scale", "Drift per step, σ", 4, 30, 10, 1,
                     ((4, "0.004"), (10, "0.01"), (20, "0.02"), (30, "0.03")))
    return ('''<div data-visual="drift"><p>Lab H, with ρ = 1.5 and σ = <span data-sigma>0.01</span>.
        The height of each stack gives total risk.</p>''' + control + '''
        <div class="risk-key"><span>Estimation error</span><span>Added drift</span></div>
        <div class="risk"><div class="ruler"><span>0.4</span><span>0.3</span><span>0.2</span><span>0.1</span><span>0</span></div>'''
        + "".join(bars) + '</div><div class="passes">Passes T</div>'
        + '<div role="status" class="vt-answer">Stop after 7 passes. The risk there is 0.1704. '
          'The eighth observation raises the risk by 0.0089.</div></div>')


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
    "river_table": Diagram(
        "1.2", "Which questions can the gauge answer?", river_table(),
        "The mean keeps a whole line of possible days. Adding one bit can cut it in half. "
        "A second average with different weights picks out a single point.",
        setup="Monday has noon and dusk readings (2, 6). Each drawing shows all days matching "
              "one report, with noon on the horizontal axis and dusk on the vertical axis. "
              "A check means that this question has an answer for every possible report."),
    "fig02_sandwich": Diagram(
        "3.1", "What changed when we added “please”?", prefix_shift(),
        "On the same 500 TREC questions, the position model lost 202 correct answers on balance. "
        "Bag of words lost two. Even that small change rules out exact invariance."),
    "order_area": Diagram(
        "3.2", "Which path did the account take?", order_area(),
        "All three paths end at the same point. Reversing the two transactions reverses the sign "
        "of the area. Treating them as simultaneous gives zero.",
        setup="In thousands, a deposit of 5 runs to the right and a withdrawal of 4.5 runs up. "
              "Close each path along the diagonal to the origin. Twice the signed area is +22.5 "
              "for a deposit first, −22.5 for a withdrawal first and 0 for a tie."),
    "parity_readers": Diagram(
        "4.1", "Can a sum reveal a product?", parity_readers(),
        "A sum of zero tells you the signs disagree. Either extreme tells you they agree. "
        "The rule Y = (X₁ + X₂)²/2 − 1 recovers the product, but a straight line cannot fit it.",
        setup="Take two independent fair signs. Each alone leaves one bit of uncertainty about "
              "their product. The pair, the sum and the product each leave zero bits. Only the "
              "product gives a nonzero linear R², which is 1."),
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
    "turn_triangles": Diagram(
        "7.4", "What changes as the axis turns?", turn_triangles(),
        "At 30° the projections of the two triangles coincide, so every activation gives equal "
        "sums at that angle. At 0° both tanh and squared ReLU distinguish them.",
        setup="Project the two triangles onto the horizontal axis. Their coordinates are "
              "(1, −½, −½) and (−1, ½, ½). A ReLU gives both a sum of 1. Squaring its "
              "responses gives 1 and ½."),
    "same_radius": Diagram(
        "8.1", "Can we add all the masses on the same circle?", same_radius(),
        "Point a ReLU probe to the right. Only the rightmost point contributes, giving +1. "
        "Point it up and the answer is −1. Pooling the whole circle would erase both readings. "
        "This is why the profile keeps a line index as well as a radius.",
        setup="Place +1 at both ends of the horizontal diameter of a unit circle and −1 at both "
              "ends of the vertical diameter. The two antipodal sums are +2 and −2."),
    "geometry_key": Diagram(
        "8.2", "Which points does the probe group together?", geometry_key(),
        "The two ReLU drawings group different distances. The other two keep each radius "
        "separate. On a second diameter, repeat the same construction.",
        setup="One bias-free ReLU layer keeps a distance-weighted total per line and the global "
              "first moment. Two such layers can separate the two rays. At each radius tanh and "
              "sigmoid keep the difference of opposite masses, while SiLU and GELU keep their sum. "
              "Sigmoid also keeps total mass. SiLU and GELU also keep the first moment."),
    "activation_atlas": Diagram(
        "8.3", "Which probes can see each pattern?", activation_atlas(),
        "Compare the first two ReLU rows. A second layer can separate the triangles. It still misses "
        "the balanced ray. A bias moves the hinge into the ray and reveals the difference.",
        setup="A check means at least one probe gives a nonzero weighted sum. A zero means all "
              "weights cancel. Use the ring and ray of Figure 7.2, the axes of Figure 8.1, the "
              "triangles of Figure 7.3 and a single unit mass at zero. Only the last row allows a bias."),
    "activation_reference": Diagram(
        "8.4", "What can we recover from all the weights?", activation_reference(),
        "One ReLU layer gives a weighted sum on each line and a first moment. A second layer separates the "
        "two rays of each line. Neither can tell two units of mass at 1 from one unit at 2.",
        setup="For an arbitrary finite set, two assignments of mass give identical readings exactly "
              "when the quantities in the middle column agree. Use all weights and a bias only in the last row."),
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
    "hinge_sweep": Diagram(
        "11.1", "Where can a hinge detect the balanced ray?", hinge_sweep(),
        "The graph of H is a tent with base 2 and height 1. Its area is 1. A function with "
        "constant curvature 2, such as x², therefore has weighted sum 2.",
        setup="Put masses +1, −2, +1 at 1, 2, 3. At threshold 1.5 the three hinge values "
              "are 0, 0.5 and 1.5, so H(1.5) = 0.5. The sum is 1 at 2 and zero outside [1, 3]."),
    "learning_modes": Diagram(
        "12.1", "Is the last term slow or impossible to learn?", learning_modes(),
        "After 1,000 time units, less than 0.00005 of the y coefficient remains in the residual. "
        "The residual on xy is still 1. Waiting helps only when the rate is positive.",
        setup="For x + y + xy with independent fair signs, let all three residuals start at 1. "
              "Under the fixed training operator they evolve as exp(−10t), exp(−0.01t) and 1."),
    "slow_modes": Diagram(
        "13.1", "Which penalty changes the destination?", slow_modes(),
        "The unpenalized and coverage runs approach the same weak coefficient, 0.2, at "
        "different speeds. Decay sends it toward zero. Coverage also shifts the strong target.",
        setup="Start both coefficients at 0.01. The limiting pairs are (1, 0.2) without a penalty, "
              "(0.7, 0) with decay 0.3 and (0.6, 0.2) with coverage γ = 1 and τ = 0.2."),
    "box_grid": Diagram(
        "14.2", "Which comparisons must change?", box_grid(),
        "Advancing both donor letters preserves equality. The recorded decoder kept its "
        "old comparison on all 16 pairs, so no combination of switches could solve the eight marked cells.",
        setup="Fix the second letter and advance only the first, with D followed by A. "
              "Four pairs lose equality and four gain it. The two sets never overlap."),
    "reader_angle": Diagram(
        "15.1", "What does the angle between two scores cost?", reader_angle(),
        "Two distinct lines require two channels for exact recovery. At 30°, a single line "
        "loses only about 6.7% of each row’s squared length.",
        setup="For two unit rows at 0°, 30° and 90°, the minimum energies under unit gain "
              "are 1, 1.5 and 2. Projecting onto the bisector instead loses 0%, 6.7% and 50% respectively."),
    "shear_paths": Diagram(
        "15.2", "Which ordering amplifies a disturbance?", shear_paths(),
        "All three paths return to zero. The longest runs give a total deviation of 256. "
        "Two answers can then collide at a quarter of the noise needed for alternating steps.",
        setup="For 64 steps of height ½ in runs of 1, 8 or 32, the median heights are "
              "0.25, 2 and 8. The sums of absolute deviations are 16, 64 and 256."),
    "message_trees": Diagram(
        "15.3", "When does a deeper tree give a smaller error?", message_trees(),
        "Finishing both pairs first wins at z = 0.1. The chain wins at z = 0.5. "
        "Splitting both pairs in the first merges requires width four and loses at both noise levels.",
        setup="In a bilinear tree on four independent bits, compare two completed pairs, "
              "a chain starting with one completed pair, and two crossed pairs. "
              "The answer is 2 when both comparisons hold and 0 otherwise."),
    "read_graphs": Diagram(
        "15.4", "Which two cells can a request use?", read_graphs(),
        "Exact recovery forces a private cell for each requested value. With four cells and "
        "three requests, only the star has a private end on every edge.",
        setup="The requests need (x, a), (x, b) and (x, c). A star has a center shared "
              "by all three. A chain has two shared cells. A triangle has three."),
    "quantizer_grid": Diagram(
        "16.1", "What happens to the rounding boundaries?", quantizer_grid(),
        "Rescaling the point and the grid together preserves which codeword wins. "
        "Rescaling only the point can change the decision.",
        setup="On the grid {−1, 0, 1}, 0.4 rounds to 0. Doubling the point gives 0.8, "
              "which rounds to 1 and returns to 0.5. Double the grid too and 0.8 rounds to 0 again."),
    "fig06_attention_sink": Diagram(
        "17.1", "Did a better KL score protect the answer?", decisions(),
        "All four formats reduced mean KL across five domains. IQ3_XXS cut it by 25.10% "
        "and still lost 3.6 percentage points on MMLU-Pro-500, missing the guardrail."),
    "fig07_loops_horizon": Diagram(
        "18.1", "Does the eighth observation help?", risk(),
        "The green part falls at every step. Stop as soon as the added drift "
        "would cost as much as the next observation saves. This rule holds for the stated drift model."),
    "signed_writes": Diagram(
        "18.3", "Which tokens move the final answer?", signed_writes(),
        "On pass one the last token contributes −0.01507 to the margin derivative. "
        "Adding all eighteen positions gives +0.04350. The two signs disagree.",
        setup="Four passes across eighteen tokens. The first row has both signs. On the last pass "
              "only the answer position has a nonzero contribution."),
    "probability_chord": Diagram(
        "18.4", "Can we keep the odds and raise both probabilities?", probability_chord(),
        "The line joins the two endpoint predictions. At the same share of A, the lower point "
        "has greater answer mass. Both predictions still prefer A. The correct letter is B.",
        setup="The reciprocal of the answer mass lies above the endpoint chord at each of the "
              "fifteen interior settings. At half strength the mixture saves 0.002096 nats."),
    "mass_room": Diagram(
        "18.5", "Which pairs can still protect both losses?", mass_room(),
        "Each square is one pair. Stripes mean that even the best common prediction "
        "would raise at least one loss for some answer. The black mark shows 100% of the available probability.",
        setup="Keeping 99% of the original A/B mass leaves 38 of 64 pairs feasible. "
              "At 95% only the comparison of 25 with 36 is feasible."),
    "fig08_kv_axes": Diagram(
        "19.1", "When can two cache slots answer as one?", merge(),
        "With equal projected keys, a mass of 2 at value 10 and a mass of 3 at value 20 "
        "can be replaced by mass 5 at value 16. Every query in the subspace gets the same answer, "
        "even with other slots present."),
    "key_projection": Diagram(
        "19.2", "When do the two keys part company?", key_projection(),
        "The score difference is 5t sin θ. A horizontal line gives zero at every t. "
        "Tilt the line and reversing the query reverses the score difference.",
        setup="Take keys (1, 2) and (1, −3), masses 2 and 3, and values 10 and 20. "
              "For horizontal queries both projected keys equal 1. With a positive tilt and t = 1, "
              "the weight shifts toward the first value."),
    "cache_corners": Diagram(
        "19.3", "Which pair keeps the answer when another slot joins?", cache_corners(),
        "The horizontal pair keeps the group’s answer for every query. "
        "It changes how much weight the extra slot receives.",
        setup="Four corners at (±1, ±2) carry their horizontal coordinates as values. "
              "Double the weight of each top corner and halve the weight of each bottom corner. "
              "With value 30 at the origin, the corners, vertical pair and triangle give 5. "
              "The horizontal pair gives 6."),
    "cache_swap": Diagram(
        "20.1", "Which query notices the swap?", cache_swap(),
        "A calibration set containing only the middle query cannot distinguish these memories. "
        "One more query with unequal key weights can.",
        setup="Take keys −1 and +1 with equal masses. At queries −(log 3)/2, 0 and (log 3)/2, "
              "values (2, 6) return 3, 4, 5. Swapping the values gives 5, 4, 3. One slot with value 4 "
              "always returns 4."),
    "grouped_queries": Diagram(
        "21.2", "Who pays for replacing four values by two means?", grouped_queries(),
        "Grouping one value alone makes one query exact and the other three less accurate. "
        "The root mean squared error stays at √2/3 for every partition into two nonempty groups.",
        setup="Use four orthonormal values. Each query puts weight 9/12 on its own value "
              "and 1/12 on each other. Averaging within the pairs produces rows "
              "(5, 5, 1, 1)/12 and (1, 1, 5, 5)/12, each repeated twice."),
}
