#!/usr/bin/env python3
"""svg_figures.py — Gnomon 'Square Tetrad' colorblind-safe vector SVG figures for Hidden Information (2nd Ed.)."""
from __future__ import annotations

# Official Gnomon Square Tetrad palette:
# Paper #FFFFFF | Mist #F1F7F7 | Ink #001A20 | Slate #4C5B5F | Rule #D1DBDD
# Pencils: #9ABAB7, #83A7A3, #6B9490 (ink words)
# Petrols: #0B6963 (ARGUED/PROVED), #085550 (EMPIRICAL/CHECKED), #00403C (VERIFIED/FORMALIZED) (white words)
# Grammar: the two things compared are green #085550 (ours, series 1) and violet #7A4FB5 (series 2);
#   a green beside violet is #085550 or #00403C, never #0B6963.
# Red-orange #B33A0C: the failure they run into (REFUTED / FAILED / COLLAPSE / LEAK), white word + cross.
# Yellow #E2B500: what is open or comes next, a small fill under ink only; larger fields use the tint #FBF2CC.

FIGURES: dict[str, tuple[str, str]] = {}


def _build_gnomon_masthead_svg() -> str:
    """Build the iconic 1 + 3 + 5 + 7 + 9 = 25 L-shaped gnomon square-growth figure (static SVG, zero JS)."""
    s, o = 44, 20
    parts = [
        '<svg viewBox="0 0 260 260" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Square numbers grown by gnomons: 1 + 3 + 5 + 7 = 16, plus the 9-cell yellow fifth gnomon">',
    ]
    for k in range(5):
        is_next = (k == 4)
        cell_fill = "#E2B500" if is_next else "#FFFFFF"
        parts.append(f'  <g class="gn-band{" gn-next" if is_next else ""}">')
        for i in range(k + 1):
            for j in range(k + 1):
                if max(i, j) != k:
                    continue
                x = o + j * s
                y = o + (4 - i) * s
                parts.append(
                    f'    <rect x="{x}" y="{y}" width="{s - 6}" height="{s - 6}" '
                    f'fill="{cell_fill}" stroke="#001A20" stroke-width="1.25"/>'
                )
                if not is_next:
                    cx = x + (s - 6) / 2
                    cy = y + (s - 6) / 2
                    parts.append(f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.8" fill="#001A20"/>')
        U = lambda u: o + u * s - 3
        V = lambda v: o + (5 - v) * s - 3
        L_pts = [(0, k), (0, k + 1), (k + 1, k + 1), (k + 1, 0), (k, 0), (k, k)]
        pts_str = " ".join(f"{U(px)},{V(py)}" for px, py in L_pts)
        parts.append(
            f'    <polygon points="{pts_str}" fill="none" stroke="#001A20" '
            f'stroke-width="2.4" stroke-linejoin="miter"/>'
        )
        parts.append("  </g>")
    parts.append("</svg>")
    return "\n".join(parts)


FIGURES["gnomon_mark"] = (
    "1 + 3 + 5 + 7 = 16, plus the 9-cell yellow gnomon = 25. Every odd L-shaped gnomon grows the square; yellow marks what comes next.",
    _build_gnomon_masthead_svg(),
)

FIGURES["roadmap"] = (
    "Six-Part Architecture: From SQL Fibers to Transformer KV-Cache Floors (Click any Part to jump directly to its opening chapter)",
    """<svg viewBox="0 0 860 226" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Six-Part Book Roadmap">
  <defs>
    <marker id="arr-rm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#001A20"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="860" height="226" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="860" y2="0" stroke="#001A20" stroke-width="2.5"/>
  <text x="24" y="30" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11.5" font-weight="600" letter-spacing="0.06em" fill="#001A20">THE DESCENDING QUOTIENT CHAIN · SIX PARTS, ONE UNIFYING QUESTION</text>
  <text x="24" y="48" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-style="italic" fill="#4C5B5F">Click any stage below to jump directly to its opening chapter</text>

  <a href="ch01.html"><g transform="translate(22,66)">
    <rect width="122" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.4"/>
    <rect width="122" height="24" rx="1" fill="#001A20"/>
    <text x="61" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">PART I · CH 1–3</text>
    <text x="61" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">Data Models</text>
    <text x="61" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Fibers &amp; Joins</text>
    <text x="61" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">First-Loss Cut</text>
    <text x="61" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#085550">E_N ⊆ E_M ⊆ E_T</text>
  </g></a>

  <line x1="146" y1="123" x2="160" y2="123" stroke="#001A20" stroke-width="1.5" marker-end="url(#arr-rm)"/>

  <a href="ch04.html"><g transform="translate(162,66)">
    <rect width="122" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.4"/>
    <rect width="122" height="24" rx="1" fill="#0B6963"/>
    <text x="61" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">PART II · CH 4–6</text>
    <text x="61" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">Reliability</text>
    <text x="61" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Coded Probes</text>
    <text x="61" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">30→35→40 Cliff</text>
    <text x="61" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#0B6963">d_T ≥ 2t+s+1</text>
  </g></a>

  <line x1="286" y1="123" x2="300" y2="123" stroke="#001A20" stroke-width="1.5" marker-end="url(#arr-rm)"/>

  <a href="ch07.html"><g transform="translate(302,66)">
    <rect width="122" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.4"/>
    <rect width="122" height="24" rx="1" fill="#085550"/>
    <text x="61" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">PART III · CH 7–11</text>
    <text x="61" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">Activations</text>
    <text x="61" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Structure Thm</text>
    <text x="61" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">199× &amp; RMSNorm</text>
    <text x="61" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#085550">ACT.MASTER</text>
  </g></a>

  <line x1="426" y1="123" x2="440" y2="123" stroke="#001A20" stroke-width="1.5" marker-end="url(#arr-rm)"/>

  <a href="ch12.html"><g transform="translate(442,66)">
    <rect width="122" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.4"/>
    <rect width="122" height="24" rx="1" fill="#00403C"/>
    <text x="61" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">PART IV · CH 12–14</text>
    <text x="61" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">Learning</text>
    <text x="61" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Riccati &amp; SwiGLU</text>
    <text x="61" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">4-Gate Hygiene</text>
    <text x="61" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#00403C">Shortcuts · BF16</text>
  </g></a>

  <line x1="566" y1="123" x2="580" y2="123" stroke="#001A20" stroke-width="1.5" marker-end="url(#arr-rm)"/>

  <a href="ch15.html"><g transform="translate(582,66)">
    <rect width="122" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.4"/>
    <rect width="122" height="24" rx="1" fill="#085550"/>
    <text x="61" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">PART V · CH 15–18</text>
    <text x="61" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">Quant &amp; Loops</text>
    <text x="61" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">0.0004% Sink</text>
    <text x="61" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Paired PQ4 &amp; T*</text>
    <text x="61" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#085550">Q.DISC · U.L3/L4</text>
  </g></a>

  <line x1="706" y1="123" x2="720" y2="123" stroke="#001A20" stroke-width="1.5" marker-end="url(#arr-rm)"/>

  <a href="ch19.html"><g transform="translate(722,66)">
    <rect width="118" height="114" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="2"/>
    <rect width="118" height="24" rx="1" fill="#E2B500"/>
    <line x1="0" y1="24" x2="118" y2="24" stroke="#001A20" stroke-width="1.2"/>
    <text x="59" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">PART VI · CH 19–21</text>
    <text x="59" y="46" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13.5" font-weight="600" fill="#001A20">KV Caches</text>
    <text x="59" y="64" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">4-Axis Collapse</text>
    <text x="59" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Needle Floor</text>
    <text x="59" y="101" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#001A20">O(K_needle + r)</text>
  </g></a>

  <text x="430" y="206" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" fill="#4C5B5F">PREREQUISITES: LINEAR ALGEBRA · CALCULUS · PROBABILITY · STATISTICS · 24 PRACTICE PROBLEMS WITH WORKED SOLUTIONS</text>
</svg>"""
)

FIGURES["fig01_fibers"] = (
    "Figure 1.1 — Fiber Collisions & The First-Loss Breakpoint: two opposite raw histories collapse into one indistinguishable summary bucket at stage M₁.",
    """<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fiber collision and First-Loss Breakpoint">
  <defs>
    <marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#001A20"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="760" height="250" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>
  <text x="20" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">RAW TRANSACTIONS (SEPARABLE)</text>
  <text x="300" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#B33A0C">✕ STAGE M₁: BREAKPOINT i*</text>
  <text x="562" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">DOWNSTREAM MODEL</text>

  <rect x="20" y="44" width="218" height="78" rx="2" fill="#FFFFFF" stroke="#7A4FB5" stroke-width="1.8"/>
  <rect x="20" y="44" width="218" height="22" fill="#7A4FB5"/>
  <text x="30" y="59" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">BANK A · #402 (FRAUD = 1)</text>
  <text x="30" y="84" font-family="STIX Two Text, Georgia, serif" font-size="12" fill="#001A20">Txn 1: $1,000 @ high_risk</text>
  <text x="30" y="104" font-family="STIX Two Text, Georgia, serif" font-size="12" fill="#001A20">Txn 2: $10 @ safe_grocery</text>

  <rect x="20" y="138" width="218" height="78" rx="2" fill="#FFFFFF" stroke="#085550" stroke-width="1.8"/>
  <rect x="20" y="138" width="218" height="22" fill="#085550"/>
  <text x="30" y="153" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">BANK B · #402 (NORMAL = 0)</text>
  <text x="30" y="178" font-family="STIX Two Text, Georgia, serif" font-size="12" fill="#001A20">Txn 1: $10 @ high_risk</text>
  <text x="30" y="198" font-family="STIX Two Text, Georgia, serif" font-size="12" fill="#001A20">Txn 2: $1,000 @ safe_grocery</text>

  <path d="M 240 83 C 276 83, 276 120, 304 120" fill="none" stroke="#7A4FB5" stroke-width="2" marker-end="url(#arr1)"/>
  <path d="M 240 177 C 276 177, 276 140, 304 140" fill="none" stroke="#085550" stroke-width="2" marker-end="url(#arr1)"/>

  <rect x="308" y="76" width="206" height="108" rx="2" fill="#FFFFFF" stroke="#B33A0C" stroke-width="2" stroke-dasharray="6 3"/>
  <rect x="308" y="76" width="206" height="22" fill="#B33A0C"/>
  <text x="411" y="91" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">✕ IMPURE FIBER M₁⁻¹(y)</text>
  <text x="411" y="116" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" fill="#001A20">n_txns = 2</text>
  <text x="411" y="134" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" fill="#001A20">total_amount = $1,010</text>
  <text x="411" y="152" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" fill="#001A20">n_high_risk = 1</text>
  <text x="411" y="173" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#B33A0C">COLLIDES BOTH {0, 1}</text>

  <line x1="516" y1="130" x2="556" y2="130" stroke="#001A20" stroke-width="1.8" marker-end="url(#arr1)"/>

  <rect x="560" y="84" width="180" height="92" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.6"/>
  <text x="650" y="110" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="13" font-weight="600" fill="#001A20">XGBoost / 50-Layer MLP</text>
  <text x="650" y="132" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11.5" fill="#4C5B5F">Sees identical vector y</text>
  <rect x="578" y="144" width="144" height="22" rx="2" fill="#B33A0C"/>
  <text x="650" y="159" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">✕ STUCK AT 50% ACC</text>

  <text x="380" y="238" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" fill="#4C5B5F">FIX STRICTLY UPSTREAM OF i*: SUM(CASE WHEN high_risk THEN amount ELSE 0 END) BEFORE GROUP BY</text>
</svg>"""
)

FIGURES["fig02_sandwich"] = (
    "Figure 3.1 — The Two-Fiber Inclusion Sandwich (E_N ⊆ E_M ⊆ E_T) and the TREC 'please'-prefix shift paradox.",
    """<svg viewBox="0 0 760 248" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two-Fiber Sandwich and TREC shift">
  <rect x="0" y="0" width="760" height="248" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>
  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">1. THE REPRESENTATION SANDWICH</text>

  <rect x="24" y="42" width="328" height="178" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.6"/>
  <text x="36" y="61" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">TARGET EQUIVALENCE E_T (COARSEST ALLOWED)</text>

  <rect x="46" y="74" width="284" height="126" rx="2" fill="#FBF2CC" stroke="#001A20" stroke-width="1.8"/>
  <text x="58" y="94" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">IDEAL ZONE E_M  (E_N ⊆ E_M ⊆ E_T)</text>
  <text x="58" y="111" font-family="STIX Two Text, Georgia, serif" font-size="11.5" fill="#001A20">Zero blindness &amp; zero nuisance leakage</text>

  <rect x="76" y="124" width="224" height="58" rx="2" fill="#FFFFFF" stroke="#7A4FB5" stroke-width="1.8"/>
  <text x="188" y="146" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#7A4FB5">NUISANCE EQUIVALENCE E_N</text>
  <text x="188" y="166" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">"please" prefix · 1px shift · disk row order</text>

  <line x1="372" y1="18" x2="372" y2="230" stroke="#D1DBDD"/>

  <text x="394" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">2. REAL SHIFT COLLAPSE (TREC, N = 500)</text>
  <line x1="422" y1="194" x2="734" y2="194" stroke="#001A20" stroke-width="1.4"/>
  <line x1="422" y1="54" x2="422" y2="194" stroke="#001A20" stroke-width="1.4"/>
  <text x="414" y="60" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">500</text>
  <text x="414" y="127" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">250</text>
  <text x="414" y="197" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">0</text>

  <rect x="452" y="76" width="44" height="118" fill="#085550" rx="1"/>
  <text x="474" y="70" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">421</text>
  <rect x="502" y="77" width="44" height="117" fill="#7A4FB5" rx="1" stroke="#001A20" stroke-width="1.4" stroke-dasharray="4 2"/>
  <text x="524" y="71" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">419</text>
  <text x="499" y="211" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">Bag-of-Words</text>
  <text x="499" y="226" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#0B6963">OBEYS E_N ⊆ E_M</text>

  <rect x="602" y="75" width="44" height="119" fill="#085550" rx="1"/>
  <text x="624" y="69" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">424</text>
  <rect x="652" y="132" width="44" height="62" fill="#B33A0C" rx="1" stroke="#001A20" stroke-width="1.4" stroke-dasharray="4 2"/>
  <text x="674" y="125" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#B33A0C">✕ 222</text>
  <text x="649" y="211" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">Full Position</text>
  <text x="649" y="226" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#B33A0C">✕ LEAKS INDEX SHIFT</text>

  <rect x="546" y="38" width="10" height="10" fill="#085550"/><text x="560" y="47" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">Clean</text>
  <rect x="614" y="38" width="10" height="10" fill="#7A4FB5" stroke="#001A20" stroke-width="1.2" stroke-dasharray="2 1"/><text x="628" y="47" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">+ "please" shift</text>
</svg>"""
)

FIGURES["fig03_codes_svd"] = (
    "Figure 5.1 — Two Sides of Measurement Reliability: Disjoint Hamming Balls (CODE.U1, discrete faults) vs. SVD Noise Conditioning & the 30 → 35 → 40 Surplus Cliff (U.2-L, continuous noise).",
    """<svg viewBox="0 0 760 244" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Hamming balls and SVD surplus cliff">
  <rect x="0" y="0" width="760" height="244" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>

  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">1. DISCRETE FAULT TOLERANCE (CODE.U1)</text>
  <circle cx="114" cy="122" r="56" fill="#FFFFFF" stroke="#085550" stroke-width="1.8" stroke-dasharray="5 3"/>
  <circle cx="114" cy="122" r="4.5" fill="#085550"/>
  <text x="114" y="109" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">F(x)</text>
  <text x="114" y="143" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">radius t</text>

  <circle cx="262" cy="122" r="56" fill="#FFFFFF" stroke="#7A4FB5" stroke-width="1.8" stroke-dasharray="5 3"/>
  <circle cx="262" cy="122" r="4.5" fill="#7A4FB5"/>
  <text x="262" y="109" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">F(x')</text>
  <text x="262" y="143" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">radius t</text>

  <line x1="120" y1="122" x2="256" y2="122" stroke="#001A20" stroke-width="1.4"/>
  <rect x="132" y="108" width="112" height="18" fill="#F1F7F7"/>
  <text x="188" y="121" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">d_T ≥ 2t + s + 1</text>
  <text x="188" y="202" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" fill="#085550">[18,13,3]₂ · 1-err (19 patterns)</text>
  <text x="188" y="220" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" fill="#7A4FB5">d_T ≥ 5 for 2-err (667 patterns)</text>

  <line x1="378" y1="18" x2="378" y2="226" stroke="#D1DBDD"/>

  <text x="398" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">2. CONTINUOUS SURPLUS CLIFF (s = 4)</text>
  <line x1="436" y1="186" x2="732" y2="186" stroke="#001A20" stroke-width="1.4"/>
  <line x1="436" y1="50" x2="436" y2="186" stroke="#001A20" stroke-width="1.4"/>
  <text x="428" y="56" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">16,000×</text>
  <text x="428" y="122" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">~1,000×</text>
  <text x="428" y="188" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">100×</text>

  <rect x="466" y="56" width="58" height="130" fill="#B33A0C" rx="1"/>
  <text x="495" y="48" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#B33A0C">✕ 15,930×</text>
  <text x="495" y="203" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">30 rows</text>
  <text x="495" y="218" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#B33A0C">r=0 (E[κ]=∞)</text>

  <rect x="558" y="126" width="58" height="60" fill="#83A7A3" rx="1"/>
  <text x="587" y="118" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#4C5B5F">E[κ²]=∞</text>
  <text x="587" y="203" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">35 rows</text>
  <text x="587" y="218" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">r=1 (mean only)</text>

  <rect x="650" y="170" width="58" height="16" fill="#00403C" rx="1"/>
  <text x="679" y="162" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#00403C">91–172×</text>
  <text x="679" y="203" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">40 rows</text>
  <text x="679" y="218" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#00403C">r=2 (~100× calmer)</text>
</svg>"""
)

FIGURES["fig04_activations"] = (
    "Figure 7.1 — Exact Geometric Quotients of Zero-Bias Activations (ACT.MASTER): what each activation collapses vs. separates.",
    """<svg viewBox="0 0 760 232" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Activation geometric quotients">
  <rect x="0" y="0" width="760" height="232" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>

  <g transform="translate(18,18)">
    <rect width="170" height="196" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="170" height="24" fill="#9ABAB7"/>
    <text x="85" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">RELU (1-LAYER)</text>
    <line x1="25" y1="100" x2="145" y2="100" stroke="#D1DBDD" stroke-width="1"/>
    <line x1="85" y1="44" x2="85" y2="144" stroke="#D1DBDD" stroke-width="1"/>
    <line x1="35" y1="132" x2="135" y2="62" stroke="#085550" stroke-width="2.8"/>
    <circle cx="60" cy="114.5" r="4" fill="#001A20"/><circle cx="110" cy="79.5" r="4" fill="#001A20"/><circle cx="128" cy="67" r="4" fill="#001A20"/>
    <text x="85" y="166" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-weight="600" fill="#001A20">Unoriented Line L</text>
    <text x="85" y="183" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">R_L = 0, M₁ = 0</text>
  </g>

  <g transform="translate(202,18)">
    <rect width="170" height="196" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="170" height="24" fill="#B33A0C"/>
    <text x="85" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">DEEP BIAS-FREE RELU</text>
    <line x1="25" y1="100" x2="145" y2="100" stroke="#D1DBDD" stroke-width="1"/>
    <line x1="85" y1="44" x2="85" y2="144" stroke="#D1DBDD" stroke-width="1"/>
    <line x1="85" y1="100" x2="138" y2="62" stroke="#B33A0C" stroke-width="2.8"/>
    <line x1="85" y1="100" x2="35" y2="134" stroke="#085550" stroke-width="2.8"/>
    <circle cx="110" cy="82" r="4" fill="#B33A0C"/><circle cx="128" cy="69" r="4" fill="#B33A0C"/>
    <text x="85" y="166" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-weight="600" fill="#001A20">Oriented Rays ±θ</text>
    <text x="85" y="183" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#B33A0C">(+2@v, −1@2v) blind ∀L</text>
  </g>

  <g transform="translate(386,18)">
    <rect width="170" height="196" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="170" height="24" fill="#0B6963"/>
    <text x="85" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#FFFFFF">SIGMOID / TANH</text>
    <circle cx="85" cy="96" r="24" fill="none" stroke="#83A7A3" stroke-dasharray="3 2"/>
    <circle cx="85" cy="96" r="42" fill="none" stroke="#085550" stroke-dasharray="3 2"/>
    <circle cx="105" cy="82" r="4.8" fill="#085550"/><text x="114" y="80" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#085550">+</text>
    <circle cx="65" cy="110" r="4.8" fill="#7A4FB5"/><text x="51" y="118" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#7A4FB5">−</text>
    <text x="85" y="166" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-weight="600" fill="#001A20">Antipodal Diff D_v</text>
    <text x="85" y="183" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">Every radius; blind P_v</text>
  </g>

  <g transform="translate(570,18)">
    <rect width="172" height="196" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="172" height="24" fill="#00403C"/>
    <text x="86" y="16" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">SILU / GELU → SWIGLU</text>
    <circle cx="86" cy="96" r="24" fill="none" stroke="#0B6963" stroke-width="2"/>
    <circle cx="86" cy="96" r="42" fill="none" stroke="#085550" stroke-width="2"/>
    <circle cx="106" cy="82" r="4.5" fill="#00403C"/><circle cx="66" cy="110" r="4.5" fill="#00403C"/>
    <text x="86" y="166" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-weight="600" fill="#001A20">Antipodal Sum P_v</text>
    <text x="86" y="183" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#00403C">Gating swaps P ↔ D</text>
  </g>
</svg>"""
)

FIGURES["fig05_outliers_rmsnorm"] = (
    "Figure 10.1 — Why Tiny Directions Dominate: 199× Outlier Dominance (tanh vs. ReLU) and RMSNorm 1/r(k) Tangential Amplification.",
    """<svg viewBox="0 0 760 232" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="199x outlier dominance and RMSNorm amplification">
  <rect x="0" y="0" width="760" height="232" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>

  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">1. EFFICIENCY UNDER 1% OUTLIERS</text>
  <text x="22" y="44" font-family="STIX Two Text, Georgia, serif" font-size="11.5" font-style="italic" fill="#4C5B5F">Target g(X) = sign(X); 99% at |X|=1, 1% at |X|=R → ∞</text>
  <text x="22" y="84" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#00403C">tanh (bounded)</text>
  <rect x="132" y="68" width="150" height="22" rx="1" fill="#00403C"/>
  <text x="290" y="83" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">R² → 1.000</text>

  <text x="22" y="128" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#B33A0C">ReLU (linear)</text>
  <rect x="132" y="112" width="6" height="22" rx="1" fill="#B33A0C"/>
  <text x="146" y="127" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#B33A0C">✕ R² → 0.005 (199× worse)</text>

  <rect x="22" y="156" width="336" height="54" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.2"/>
  <text x="34" y="177" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">SMALL-BIAS COLLAPSE (ACT.3h–3j):</text>
  <text x="34" y="197" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#4C5B5F">Raw s_min = Θ(b^1.5) · Norm λ_min = Θ(b) · Grid 7→5</text>

  <line x1="380" y1="18" x2="380" y2="214" stroke="#D1DBDD"/>

  <text x="400" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">2. RMSNORM JACOBIAN: DN(k)h = h / r(k)</text>
  <text x="400" y="44" font-family="STIX Two Text, Georgia, serif" font-size="11.5" font-style="italic" fill="#4C5B5F">Small pre-norm RMS r(k) magnifies angular perturbations</text>

  <circle cx="508" cy="134" r="64" fill="#FFFFFF" stroke="#085550" stroke-width="1.8" stroke-dasharray="5 3"/>
  <circle cx="508" cy="134" r="3.5" fill="#001A20"/>
  <line x1="508" y1="134" x2="530" y2="122" stroke="#B33A0C" stroke-width="3"/>
  <text x="582" y="150" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#B33A0C">small k (r=0.1)</text>
  <line x1="530" y1="122" x2="526" y2="114" stroke="#001A20" stroke-width="2.4"/>
  <line x1="508" y1="134" x2="564" y2="103" stroke="#085550" stroke-width="1.8" stroke-dasharray="3 2"/>
  <line x1="508" y1="134" x2="547" y2="83" stroke="#B33A0C" stroke-width="2.2"/>
  <path d="M 564 103 A 64 64 0 0 0 547 83" fill="none" stroke="#B33A0C" stroke-width="3.4"/>
  <rect x="586" y="76" width="152" height="42" rx="2" fill="#FDEFE9" stroke="#B33A0C" stroke-width="1.5"/>
  <text x="662" y="94" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">1/r(k) AMPLIFIED</text>
  <text x="662" y="110" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">ANGULAR JUMP!</text>
  <text x="588" y="150" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#0B6963">Radial error ‖ k:</text>
  <text x="588" y="166" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" fill="#0B6963">crushed → 0</text>
  <text x="588" y="198" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">Explains Ch. 17 sink crash</text>
</svg>"""
)

FIGURES["fig06_attention_sink"] = (
    "Figure 17.1 — The 0.0004% Attention-Sink Collapse & Rescue: unweighted Hessian H₀ wrecks downstream attention (0.9849 → 0.0004) while trace-normalized H_sink rescues it (0.9885) and delivers 21%–38% matched-byte KL reductions on Qwen3-4B.",
    """<svg viewBox="0 0 760 254" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention sink disaster and Gnomon v2.1 results">
  <rect x="0" y="0" width="760" height="254" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>

  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">1. LAB 1: ATTENTION OUTPUT VS. POSITION</text>
  <text x="22" y="43" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">Token t=0 holds 0.0004% of Tr(H₀) yet controls all later positions</text>
  <line x1="56" y1="196" x2="352" y2="196" stroke="#001A20" stroke-width="1.4"/>
  <line x1="56" y1="60" x2="56" y2="196" stroke="#001A20" stroke-width="1.4"/>
  <text x="48" y="66" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">1.0</text>
  <text x="48" y="131" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">0.5</text>
  <text x="48" y="198" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">0.0</text>
  <text x="56" y="213" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">t=0</text>
  <text x="348" y="213" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">t=2500</text>

  <polyline points="58,64 140,65 240,66 348,67" fill="none" stroke="#001A20" stroke-width="2" stroke-dasharray="5 3"/>
  <text x="210" y="59" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#001A20">Ref: 0.9849</text>
  <polyline points="58,64 140,65 240,65 348,66" fill="none" stroke="#085550" stroke-width="2.8"/>
  <text x="195" y="83" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#085550">H_sink: 0.9885</text>
  <polyline points="58,64 68,150 92,186 150,194 348,195" fill="none" stroke="#B33A0C" stroke-width="2.8"/>
  <text x="148" y="182" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#B33A0C">✕ Unweighted H₀ → 0.0004</text>

  <line x1="376" y1="18" x2="376" y2="236" stroke="#D1DBDD"/>

  <text x="394" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">2. QWEN3-4B 100K T (0 EXTRA BYTES)</text>
  <text x="394" y="43" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">Mean KL reduction vs. Stock L + MMLU-Pro guardrail</text>

  <text x="396" y="80" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">IQ2_XXS</text>
  <rect x="466" y="66" width="160" height="20" rx="1" fill="#00403C"/>
  <text x="632" y="80" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#00403C">−38.0% · +4.4pp</text>

  <text x="396" y="114" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">IQ2_XS</text>
  <rect x="466" y="100" width="106" height="20" rx="1" fill="#0B6963"/>
  <text x="578" y="114" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#0B6963">−25.0% · +6.6pp</text>

  <text x="396" y="148" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#001A20">Q4_K_M</text>
  <rect x="466" y="134" width="91" height="20" rx="1" fill="#085550"/>
  <text x="563" y="148" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#085550">−21.5% · +3.8pp</text>

  <text x="396" y="182" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#B33A0C">IQ3_XXS</text>
  <rect x="466" y="168" width="107" height="20" rx="1" fill="#B33A0C"/>
  <text x="579" y="182" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#B33A0C">✕ −25.1% · −3.6pp</text>

  <text x="396" y="216" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#001A20"><tspan fill="#B33A0C">Honest boundary (Q.KL-FLIP):</tspan> lower average KL</text>
  <text x="396" y="232" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#001A20">never guarantees discrete multiple-choice margins.</text>
</svg>"""
)

FIGURES["fig07_loops_horizon"] = (
    "Figure 18.1 — Looped Computation: Equal-Index Paired Codebook Cancellation (U.L3) and Finite Optimal Depth T*(σ) Under Compulsory Drift (U.L4-B).",
    """<svg viewBox="0 0 760 248" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Paired codebooks and finite optimal horizon">
  <rect x="0" y="0" width="760" height="248" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>

  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">1. EQUAL-INDEX PAIRED CODEBOOKS (U.L3)</text>
  <text x="22" y="43" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">One 4-bit stream q_i decoded via cᴬ = μ+v, cᴮ = μ−v</text>

  <rect x="24" y="58" width="326" height="74" rx="2" fill="#FFFFFF" stroke="#B33A0C" stroke-width="1.6"/>
  <rect x="24" y="58" width="326" height="20" fill="#B33A0C"/>
  <text x="34" y="72" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">✕ TIED (A, A, A, A): COHERENT RESONANCE</text>
  <text x="34" y="96" font-family="STIX Two Text, Georgia, serif" font-size="11.5" fill="#001A20">Errors add in phase: +e → +e → +e → +e</text>
  <text x="34" y="117" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#B33A0C">Lab 2: R₄ = 3.2, L = 0.5 · Live 27B: R₄ = 2.55</text>

  <rect x="24" y="146" width="326" height="76" rx="2" fill="#FFFFFF" stroke="#00403C" stroke-width="1.6"/>
  <rect x="24" y="146" width="326" height="20" fill="#00403C"/>
  <text x="34" y="160" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">PAIRED ALT (A, B, A, B): CANCELLATION</text>
  <text x="34" y="185" font-family="STIX Two Text, Georgia, serif" font-size="11.5" fill="#001A20">Differential ±v cancels at exact matched bytes</text>
  <text x="34" y="206" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#00403C">Lab 2: R₄ = 0.0, L = 0.0 · 27B KL = 0.921× RTN4</text>

  <line x1="372" y1="18" x2="372" y2="230" stroke="#D1DBDD"/>

  <text x="394" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#001A20">2. FINITE OPTIMAL HORIZON T*(σ)</text>
  <text x="394" y="43" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">Observability σ_min(O_T)=√T rises while drift bends risk up</text>
  <line x1="426" y1="194" x2="732" y2="194" stroke="#001A20" stroke-width="1.4"/>
  <line x1="426" y1="58" x2="426" y2="194" stroke="#001A20" stroke-width="1.4"/>
  <text x="418" y="198" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">0</text>
  <text x="418" y="64" text-anchor="end" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">Risk</text>
  <text x="430" y="210" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">T=1</text>
  <text x="500" y="210" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">T=4</text>
  <text x="570" y="210" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">T=7</text>
  <text x="646" y="210" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">T=12</text>
  <text x="718" y="210" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">T=20</text>

  <polyline points="434,76 470,132 520,162 600,178 724,188" fill="none" stroke="#7A4FB5" stroke-width="2.2" stroke-dasharray="5 3"/>
  <text x="688" y="180" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#7A4FB5">σ=0</text>

  <polyline points="434,76 470,130 520,156 570,166 615,152 652,112 676,66" fill="none" stroke="#085550" stroke-width="2.4"/>
  <circle cx="570" cy="166" r="4.5" fill="#085550"/>
  <text x="572" y="153" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#085550">σ=0.01 (T*=7)</text>

  <polyline points="434,74 468,118 500,136 530,118 556,64" fill="none" stroke="#B33A0C" stroke-width="2.4"/>
  <circle cx="500" cy="136" r="4.5" fill="#B33A0C"/>
  <text x="520" y="138" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#B33A0C">σ=0.1 (T*=4)</text>

  <text x="580" y="233" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" font-style="italic" fill="#4C5B5F">Additional depth is an opportunity, never a guarantee.</text>
</svg>"""
)

FIGURES["fig08_kv_axes"] = (
    "Figure 19.1 — Four-Axis KV-Cache Reduction vs. The Irreducible Needle Floor: intrinsic memory is O(K_needle + r_smooth), not sequence length L.",
    """<svg viewBox="0 0 760 258" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four-axis KV reduction and needle floor">
  <rect x="0" y="0" width="760" height="258" rx="2" fill="#F1F7F7" stroke="#D1DBDD"/>
  <line x1="0" y1="0" x2="760" y2="0" stroke="#001A20" stroke-width="2"/>
  <text x="22" y="26" font-family="Atkinson Hyperlegible Mono, monospace" font-size="11" font-weight="600" fill="#001A20">FOUR ORTHOGONAL REDUCTION AXES (CH. 19–20) VS. IRREDUCIBLE FLOOR (CH. 21)</text>

  <g transform="translate(22,42)">
    <rect width="168" height="108" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="168" height="22" fill="#085550"/>
    <text x="84" y="15" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">AXIS I · SMOOTH (R≤8)</text>
    <text x="84" y="42" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">Moment-Matched Slots</text>
    <text x="84" y="61" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#085550">b = 1 + rank(C_g)</text>
    <text x="84" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Lab: 120 → 4 (0.0015)</text>
    <text x="84" y="97" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">Err ≤ R³/(36√3)</text>
  </g>

  <g transform="translate(204,42)">
    <rect width="168" height="108" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="168" height="22" fill="#0B6963"/>
    <text x="84" y="15" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">AXIS II · TROPICAL</text>
    <text x="84" y="42" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">PA-AM + Coupled EB</text>
    <text x="84" y="61" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#0B6963">Frozen V + 1.56% β</text>
    <text x="84" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Qwen3 8×: 11.52 PPL</text>
    <text x="84" y="97" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">QuALITY 10×: 59.22%</text>
  </g>

  <g transform="translate(386,42)">
    <rect width="168" height="108" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="168" height="22" fill="#085550"/>
    <text x="84" y="15" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">AXIS III · CHANNELS</text>
    <text x="84" y="42" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">V–O Gauge Truncation</text>
    <text x="84" y="61" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#085550">Protect K(8b) &gt; V(4b)</text>
    <text x="84" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">K/V sens: 3.3→9.3×</text>
    <text x="84" y="97" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">Exact MSE ∑ σ_j²</text>
  </g>

  <g transform="translate(568,42)">
    <rect width="170" height="108" rx="2" fill="#FFFFFF" stroke="#001A20" stroke-width="1.3"/>
    <rect width="170" height="22" fill="#00403C"/>
    <text x="85" y="15" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9.5" font-weight="600" fill="#FFFFFF">AXIS IV · HYBRID O(1)</text>
    <text x="85" y="42" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12" font-weight="600" fill="#001A20">3:1 DeltaNet : Full</text>
    <text x="85" y="61" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" font-weight="600" fill="#00403C">84% → 99.99% D Cut</text>
    <text x="85" y="80" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="11" fill="#4C5B5F">Frozen KV: +0.25%</text>
    <text x="85" y="97" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="9" fill="#4C5B5F">75% layers O(1) state</text>
  </g>

  <rect x="22" y="168" width="716" height="74" rx="2" fill="#FFFFFF" stroke="#B33A0C" stroke-width="1.8"/>
  <rect x="22" y="168" width="716" height="22" fill="#B33A0C"/>
  <text x="380" y="183" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10.5" font-weight="600" fill="#FFFFFF">✕ THE UNBREAKABLE IRREDUCIBILITY FLOOR (KV.U2 / KV.U2-R)</text>
  <text x="380" y="209" text-anchor="middle" font-family="STIX Two Text, Georgia, serif" font-size="12.5" font-weight="600" fill="#001A20">K independent passkeys require ≥ K log₂ A bits &amp; b ≥ K slots (32 → 8 hits RMS ≥ 0.8648 exact)</text>
  <text x="380" y="229" text-anchor="middle" font-family="Atkinson Hyperlegible Mono, monospace" font-size="10" fill="#4C5B5F">Compounding all 4 axes: 4,096 MiB → 48 MiB (85.3× incl. metadata) when K_needle + r_smooth ≪ L</text>
</svg>"""
)
