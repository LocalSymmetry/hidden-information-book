"""Two figures from the same measured tables as the Chapter 18 replay."""
from html import escape
from pathlib import Path
import json
from math import log, sqrt

PATH = Path(__file__).resolve().parents[1] / "labs" / "recordings" / "ouro.json"
DATA = json.loads(PATH.read_bytes())


def number(x, places=5):
    return f"{x or 0.0:+.{places}f}".replace("-", "−")


def token_text(t):
    return {"\n": "↵", " ": "␣"}.get(t, t.strip())


def signed_writes():
    live = DATA["signed"]
    reads = live["reads"]
    responses = live["prices"]
    labels = ["A minus B", "Outside log sum", "Log answer mass"]
    marks = [token_text(t) for t in live["tokens"]]
    # Render the complete first comparison without JS. Each button gets the
    # three pairs of factors so a new score never depends on rounded labels.
    cells, totals = [], []
    for i, name in enumerate(marks):
        cells.append(f'<span class="lw-token" style="--i:{i}"><span>{name}</span></span>')
    for s, read in enumerate(reads):
        cells.append(f'<b class="lw-pass" style="--s:{s}">Pass {s+1}</b>')
        terms = [[a * b for a, b in zip(read, v, strict=True)] for v in responses[s]]
        maximum = max(map(abs, terms[0]))
        for i, a in enumerate(read):
            v = terms[0][i]
            label = {"↵": "newline", "␣": "space", ":": "colon", "?": "question mark"}.get(marks[i], marks[i])
            desc = f"Pass {s+1}, token {i+1}, {label}"
            ink = "plus" if v > 0 else "minus" if v < 0 else "zero"
            data = [a, *[row[i] for row in responses[s]]]
            level = round(8 * sqrt(abs(v) / maximum)) if maximum else 0
            selected = (s, i) == (0, 17)
            cells.append(
                f'<button type="button" class="lw-cell" style="--s:{s};--i:{i}" disabled '
                f'data-site="{s*18+i}" data-label="{escape(desc)}" data-level="{level}" '
                f'data-ink="{ink}" aria-pressed="{str(selected).lower()}" '
                f'data-pulse="{json.dumps(data)}" aria-label="{escape(desc)}, contribution {number(v, 7)}">'
                f'{"+" if v > 0 else "−" if v < 0 else "·"}</button>'
            )
        totals.append(f'<b class="lw-total" style="--s:{s}">{number(sum(terms[0]))}</b>')
    labels = "".join(f'<option value="{i}">{label}</option>' for i, label in enumerate(labels))
    a, b = reads[0][-1], responses[0][0][-1]
    return f"""<div data-visual="writes" class="loop-example">
    <div class="lw-head"><strong>Which number is larger? A: 16 B: 25</strong>
      <label hidden>Score <select>{labels}</select></label>
      <span class="lw-plain">Final A minus B</span></div>
    <div class="lw-grid" role="group" aria-label="Four passes and eighteen positions. Use arrow keys to move between cells.">
      <span class="lw-sum">Sum</span>{''.join(cells)}{''.join(totals)}
    </div>
    <div class="lw-legend"><span>+ Positive</span><span>− Negative</span><span>· Zero</span>
      <span>Shading is relative to each pass.</span></div>
    <div class="lw-readout" role="status" aria-atomic="true">
      <strong>Pass 1, token 18, colon</strong>
      <span>Read × response</span>
      <b>{number(a, 6)} × {number(b, 6)} = {number(a*b, 6)}</b>
      <span>All positions on pass 1</span><b>{number(live['by_pass'][0][0], 6)}</b>
    </div>
    <div class="lw-hint" hidden>Choose a cell or move with the arrow keys. All four gates are at half strength.</div>
    </div>"""


def signed_markdown():
    live = DATA["signed"]
    lines = ["| Token | Pass 1 | Pass 2 | Pass 3 | Pass 4 |", "|---|---:|---:|---:|---:|"]
    for i, token in enumerate(live["tokens"]):
        mark = {"\n": "newline", " ": "space"}.get(token, token.strip())
        row = [live["reads"][s][i] * live["prices"][s][0][i] for s in range(4)]
        lines.append(f"| {i+1}. {mark} | " + " | ".join(number(x, 6) for x in row) + " |")
    lines.append("| **Sum** | " + " | ".join(number(x, 6) for x in live["by_pass"][0]) + " |")
    return "\n".join(lines)


def chord_table():
    knots = DATA["chord"]["knots"]
    _, q0, m0 = knots[0]
    _, q1, m1 = knots[-1]
    result = []
    for s, q, m in knots:
        t = 0.0 if s == 0 else (q - q0) / (q1 - q0)
        weight = t*m0 / ((1-t)*m1 + t*m0)
        mixed = (1-weight)*m0 + weight*m1
        result.append(dict(s=s, q=q, mass=m, weight=weight, mix=mixed,
                           gain=log(mixed/m), x=48 + (q-.46)*2800,
                           y=183 - (1/m-1.912)*13200,
                           lower=183 - (1/mixed-1.912)*13200))
    return result


def chord_markdown():
    lines = ["| Last strength | A share | Single mass | Mixture mass | Weight on full |",
             "|---:|---:|---:|---:|---:|"]
    for r in chord_table():
        lines.append(f"| {r['s']:.4f} | {r['q']:.3%} | {r['mass']:.3%} | {r['mix']:.3%} | {r['weight']:.3%} |")
    return "\n".join(lines)


def probability_chord():
    rows = chord_table()
    base = rows[8]

    def mark(r, field="y"):
        return f"{r['x']:.4f},{r[field]:.4f}"

    traces = " ".join(mark(r) for r in rows)
    axis = []
    for i in range(4):
        y = 183 - .003 * i * 13200
        axis.append(f'<path d="M48 {y}H328" stroke="var(--rule)"/>'
                    f'<text x="39" y="{y+4}" text-anchor="end">{1.912+i*.003:.3f}</text>')
    for i in range(6):
        x = 48 + i * 56
        axis.append(f'<text x="{x}" y="207" text-anchor="middle">{46+2*i}%</text>')
    dots = "".join(f'<circle cx="{r["x"]}" cy="{r["y"]}" r="1.9" fill="var(--violet)"/>' for r in rows)
    return f"""<div data-visual="chord" class="loop-example" data-knots="{escape(json.dumps(rows))}">
      <div class="lw-head"><strong>Which number is smaller? B: 41 A: 48</strong>
        <span>Last strength <b data-knot="s">½</b></span></div>
      <div class="lc-layout">
        <svg class="lc-plot" role="img" aria-labelledby="lc-title lc-desc" viewBox="0 0 348 241">
          <title id="lc-title">Two predictions with the same conditional share of A</title>
          <desc id="lc-desc">The purple curve passes through seventeen recorded settings. The green line joining its endpoints lies below every interior point.</desc>
          <text x="48" y="16">Reciprocal mass, 1/M</text>
          {''.join(axis)}
          <text x="188" y="232" text-anchor="middle">Share of A among A and B</text>
          <polygon points="{traces}" fill="var(--yellow-tint)"/>
          <polyline points="{traces}" class="lc-curve" fill="none" stroke-width="2.6"/>
          {dots}
          <polyline points="{mark(rows[0])} {mark(rows[-1])}" class="lc-line" fill="none" stroke-width="2.6"/>
          <line class="lc-gap" x1="{base['x']}" x2="{base['x']}" y1="{base['y']}" y2="{base['lower']}"
              stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="3 3"/>
          <circle class="lc-top" cx="{base['x']}" cy="{base['y']}" r="4.7" fill="var(--violet)" stroke="var(--paper)"/>
          <rect class="lc-bottom" x="{base['x']-4.5}" y="{base['lower']-4.5}" width="9" height="9"
              fill="var(--green)" stroke="var(--paper)"/>
        </svg>
        <div class="lc-numbers" role="status" aria-atomic="true">
          <span>Share in both</span><b data-knot="q">{base['q']:.2%}</b>
          <span class="lc-one">● Single mass</span><b data-knot="mass">{base['mass']:.2%}</b>
          <span class="lc-two">■ Mixture mass</span><b data-knot="mix">{base['mix']:.2%}</b>
          <span>Weight on full</span><b data-knot="weight">{base['weight']:.2%}</b>
          <span>Full loss saved</span><b data-knot="gain">{base['gain']:.6f} nats</b>
        </div>
      </div>
      <label class="lc-control" hidden>Last strength
        <input aria-label="Last strength, seventeen measured settings" type="range" min="0" max="16" step="1" value="8">
      </label>
    </div>"""
