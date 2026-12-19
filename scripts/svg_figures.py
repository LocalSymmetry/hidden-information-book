#!/usr/bin/env python3
"""svg_figures.py — Custom Okabe-Ito colorblind-safe editorial SVG figures for Hidden Information (2nd Ed.)."""
from __future__ import annotations

# Okabe-Ito colorblind-safe editorial palette:
# Blue #0072B2, Vermillion #D55E00, BluishGreen #009E73, Orange #E69F00,
# ReddishPurple #CC79A7, SkyBlue #56B4E9, Ink #1F2937, Muted #5B6472

FIGURES: dict[str, tuple[str, str]] = {}

FIGURES["roadmap"] = (
    "Six-Part Architecture: From SQL Fibers to Transformer KV-Cache Floors",
    """<svg viewBox="0 0 860 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Six-Part Book Roadmap">
  <defs>
    <marker id="arr-rm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#5B6472"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="860" height="220" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <text x="24" y="30" font-size="13" font-weight="700" fill="var(--ink, #1b2028)">THE DESCENDING QUOTIENT CHAIN — SIX PARTS, ONE UNIFYING QUESTION</text>
  <text x="24" y="48" font-size="11" fill="var(--muted, #5b6472)">Click any stage below to jump directly to its opening chapter</text>

  <a href="ch01.html"><g transform="translate(22,68)">
    <rect width="122" height="104" rx="8" fill="#ffffff" stroke="#0072B2" stroke-width="2"/>
    <rect width="122" height="24" rx="8" fill="#0072B2"/>
    <text x="61" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART I · Ch 1–3</text>
    <text x="61" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">Data Models</text>
    <text x="61" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">Fibers &amp; Joins</text>
    <text x="61" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">First-Loss Cut</text>
    <text x="61" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#0072B2">E_N ⊆ E_M ⊆ E_T</text>
  </g></a>

  <line x1="146" y1="120" x2="160" y2="120" stroke="#5B6472" stroke-width="1.8" marker-end="url(#arr-rm)"/>

  <a href="ch04.html"><g transform="translate(162,68)">
    <rect width="122" height="104" rx="8" fill="#ffffff" stroke="#009E73" stroke-width="2"/>
    <rect width="122" height="24" rx="8" fill="#009E73"/>
    <text x="61" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART II · Ch 4–6</text>
    <text x="61" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">Reliability</text>
    <text x="61" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">Coded Probes</text>
    <text x="61" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">30→35→40 Cliff</text>
    <text x="61" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#009E73">d_T ≥ 2t+1 · ||BA⁺||</text>
  </g></a>

  <line x1="286" y1="120" x2="300" y2="120" stroke="#5B6472" stroke-width="1.8" marker-end="url(#arr-rm)"/>

  <a href="ch07.html"><g transform="translate(302,68)">
    <rect width="122" height="104" rx="8" fill="#ffffff" stroke="#E69F00" stroke-width="2"/>
    <rect width="122" height="24" rx="8" fill="#E69F00"/>
    <text x="61" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART III · Ch 7–11</text>
    <text x="61" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">Activations</text>
    <text x="61" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">Structure Thm</text>
    <text x="61" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">199× &amp; RMSNorm</text>
    <text x="61" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#b45309">ACT.MASTER</text>
  </g></a>

  <line x1="426" y1="120" x2="440" y2="120" stroke="#5B6472" stroke-width="1.8" marker-end="url(#arr-rm)"/>

  <a href="ch12.html"><g transform="translate(442,68)">
    <rect width="122" height="104" rx="8" fill="#ffffff" stroke="#CC79A7" stroke-width="2"/>
    <rect width="122" height="24" rx="8" fill="#CC79A7"/>
    <text x="61" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART IV · Ch 12–14</text>
    <text x="61" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">Learning</text>
    <text x="61" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">Riccati &amp; SwiGLU</text>
    <text x="61" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">4-Gate Hygiene</text>
    <text x="61" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#9d174d">Shortcuts &amp; BF16</text>
  </g></a>

  <line x1="566" y1="120" x2="580" y2="120" stroke="#5B6472" stroke-width="1.8" marker-end="url(#arr-rm)"/>

  <a href="ch15.html"><g transform="translate(582,68)">
    <rect width="122" height="104" rx="8" fill="#ffffff" stroke="#D55E00" stroke-width="2"/>
    <rect width="122" height="24" rx="8" fill="#D55E00"/>
    <text x="61" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART V · Ch 15–18</text>
    <text x="61" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">Quant &amp; Loops</text>
    <text x="61" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">0.0004% Sink</text>
    <text x="61" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">Paired PQ4 &amp; T*</text>
    <text x="61" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#D55E00">Q.DISC · U.L3/L4</text>
  </g></a>

  <line x1="706" y1="120" x2="720" y2="120" stroke="#5B6472" stroke-width="1.8" marker-end="url(#arr-rm)"/>

  <a href="ch19.html"><g transform="translate(722,68)">
    <rect width="118" height="104" rx="8" fill="#ffffff" stroke="#24487A" stroke-width="2.2"/>
    <rect width="118" height="24" rx="8" fill="#24487A"/>
    <text x="59" y="16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">PART VI · Ch 19–21</text>
    <text x="59" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1b2028">KV Caches</text>
    <text x="59" y="61" text-anchor="middle" font-size="9.5" fill="#4b5563">4-Axis Collapse</text>
    <text x="59" y="75" text-anchor="middle" font-size="9.5" fill="#4b5563">Needle Floor</text>
    <text x="59" y="92" text-anchor="middle" font-size="9" font-style="italic" fill="#24487A">O(K_needle + r)</text>
  </g></a>

  <text x="430" y="200" text-anchor="middle" font-size="10.5" fill="var(--muted, #5b6472)">Prerequisites throughout: Linear Algebra · Calculus · Probability · Statistics — zero graduate prerequisites required.</text>
</svg>"""
)

FIGURES["fig01_fibers"] = (
    "Figure 1.1 — Fiber Collisions & The First-Loss Breakpoint: two opposite raw histories collapse into one indistinguishable summary bucket at stage M₁.",
    """<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fiber collision and First-Loss Breakpoint">
  <defs>
    <marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#5B6472"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="760" height="250" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <text x="20" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">Raw Transactions (Separable)</text>
  <text x="295" y="26" font-size="12.5" font-weight="700" fill="#D55E00">Stage M₁: GROUP BY (Breakpoint i*)</text>
  <text x="565" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">Any Downstream Model</text>

  <!-- Bank A -->
  <rect x="20" y="46" width="215" height="76" rx="8" fill="#fff" stroke="#D55E00" stroke-width="2"/>
  <text x="32" y="66" font-size="11.5" font-weight="700" fill="#D55E00">Bank A · Customer #402 (FRAUD = 1)</text>
  <text x="32" y="86" font-size="10.5" fill="#1f2937">Txn 1: $1,000 @ high_risk</text>
  <text x="32" y="104" font-size="10.5" fill="#1f2937">Txn 2: $10 @ safe_grocery</text>

  <!-- Bank B -->
  <rect x="20" y="142" width="215" height="76" rx="8" fill="#fff" stroke="#0072B2" stroke-width="2"/>
  <text x="32" y="162" font-size="11.5" font-weight="700" fill="#0072B2">Bank B · Customer #402 (NORMAL = 0)</text>
  <text x="32" y="182" font-size="10.5" fill="#1f2937">Txn 1: $10 @ high_risk</text>
  <text x="32" y="200" font-size="10.5" fill="#1f2937">Txn 2: $1,000 @ safe_grocery</text>

  <!-- Arrows merging -->
  <path d="M 237 84 C 275 84, 275 122, 305 122" fill="none" stroke="#D55E00" stroke-width="2.2" marker-end="url(#arr1)"/>
  <path d="M 237 180 C 275 180, 275 142, 305 142" fill="none" stroke="#0072B2" stroke-width="2.2" marker-end="url(#arr1)"/>

  <!-- Impure Fiber Bucket -->
  <rect x="308" y="82" width="204" height="100" rx="10" fill="#fff7ed" stroke="#D55E00" stroke-width="2.2" stroke-dasharray="6 3"/>
  <text x="410" y="104" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9a3412">IMPURE FIBER M₁⁻¹(y)</text>
  <text x="410" y="124" text-anchor="middle" font-size="10.5" font-family="monospace" fill="#1f2937">n_txns = 2</text>
  <text x="410" y="140" text-anchor="middle" font-size="10.5" font-family="monospace" fill="#1f2937">total_amount = $1,010</text>
  <text x="410" y="156" text-anchor="middle" font-size="10.5" font-family="monospace" fill="#1f2937">n_high_risk = 1</text>
  <text x="410" y="174" text-anchor="middle" font-size="10" font-weight="700" fill="#D55E00">Contains BOTH {0, 1}</text>

  <line x1="514" y1="132" x2="558" y2="132" stroke="#5B6472" stroke-width="2" marker-end="url(#arr1)"/>

  <!-- Model box -->
  <rect x="562" y="88" width="176" height="88" rx="8" fill="#ffffff" stroke="#5B6472" stroke-width="1.8"/>
  <text x="650" y="112" text-anchor="middle" font-size="11" font-weight="700" fill="#1f2937">XGBoost / 50-Layer MLP</text>
  <text x="650" y="132" text-anchor="middle" font-size="10.5" fill="#5B6472">Sees identical y</text>
  <text x="650" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="#D55E00">Stuck at 50% accuracy</text>

  <text x="380" y="238" text-anchor="middle" font-size="10.5" fill="var(--muted, #5b6472)">Fix strictly upstream of i*: add SUM(CASE WHEN high_risk THEN amount ELSE 0 END) before GROUP BY.</text>
</svg>"""
)

FIGURES["fig02_sandwich"] = (
    "Figure 3.1 — The Two-Fiber Inclusion Sandwich (E_N ⊆ E_M ⊆ E_T) and the TREC 'please'-prefix shift paradox.",
    """<svg viewBox="0 0 760 245" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Two-Fiber Sandwich and TREC shift">
  <rect x="0" y="0" width="760" height="245" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Left: Nested Sandwich -->
  <text x="24" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">1. The Ideal Representation Sandwich</text>
  <rect x="28" y="42" width="320" height="175" rx="12" fill="#e8f3fa" stroke="#0072B2" stroke-width="2"/>
  <text x="42" y="62" font-size="11" font-weight="700" fill="#0072B2">Target Equivalence E_T (coarsest allowed)</text>
  <rect x="52" y="74" width="272" height="122" rx="10" fill="#e6f6f0" stroke="#009E73" stroke-width="2.2"/>
  <text x="66" y="94" font-size="11" font-weight="700" fill="#007755">Representation E_M  (E_N ⊆ E_M ⊆ E_T)</text>
  <text x="66" y="110" font-size="9.5" fill="#374151">Zero Blindness (E_M ∖ E_T = ∅) &amp; Zero Leakage (E_N ∖ E_M = ∅)</text>
  <rect x="86" y="124" width="204" height="54" rx="8" fill="#fff7ed" stroke="#D55E00" stroke-width="2"/>
  <text x="188" y="147" text-anchor="middle" font-size="11" font-weight="700" fill="#D55E00">Nuisance Equivalence E_N</text>
  <text x="188" y="164" text-anchor="middle" font-size="9.5" fill="#4b5563">"please" prefix · 1px shift · disk row order</text>

  <!-- Right: TREC Bar Chart -->
  <text x="392" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">2. Real Shift Collapse (TREC, N = 500)</text>
  <line x1="415" y1="192" x2="730" y2="192" stroke="#5B6472" stroke-width="1.5"/>
  <line x1="415" y1="54" x2="415" y2="192" stroke="#5B6472" stroke-width="1.5"/>
  <text x="408" y="60" text-anchor="end" font-size="9.5" fill="#5B6472">500</text>
  <text x="408" y="126" text-anchor="end" font-size="9.5" fill="#5B6472">250</text>
  <text x="408" y="195" text-anchor="end" font-size="9.5" fill="#5B6472">0</text>

  <!-- Bag of words -->
  <rect x="445" y="76" width="44" height="116" fill="#009E73" rx="3"/>
  <text x="467" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#007755">421</text>
  <rect x="495" y="77" width="44" height="115" fill="#56B4E9" rx="3"/>
  <text x="517" y="71" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0072B2">419</text>
  <text x="492" y="209" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f2937">Bag-of-Words</text>
  <text x="492" y="223" text-anchor="middle" font-size="9.5" fill="#007755">Obeys E_N ⊆ E_M</text>

  <!-- Full position recovery -->
  <rect x="600" y="75" width="44" height="117" fill="#E69F00" rx="3"/>
  <text x="622" y="69" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b45309">424</text>
  <rect x="650" y="131" width="44" height="61" fill="#D55E00" rx="3"/>
  <text x="672" y="125" text-anchor="middle" font-size="10.5" font-weight="700" fill="#D55E00">222!</text>
  <text x="647" y="209" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f2937">Full Position</text>
  <text x="647" y="223" text-anchor="middle" font-size="9.5" fill="#D55E00">Leaks index shift</text>

  <!-- Inline legend -->
  <rect x="572" y="38" width="10" height="10" fill="#009E73"/><text x="586" y="47" font-size="9.5" fill="#374151">Clean</text>
  <rect x="630" y="38" width="10" height="10" fill="#D55E00"/><text x="644" y="47" font-size="9.5" fill="#374151">+ "please" prefix</text>
</svg>"""
)

FIGURES["fig03_codes_svd"] = (
    "Figure 5.1 — Two Sides of Measurement Reliability: Disjoint Hamming Balls (CODE.U1, discrete faults) vs. SVD Noise Conditioning & the 30 → 35 → 40 Surplus Cliff (U.2-L, continuous noise).",
    """<svg viewBox="0 0 760 240" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Hamming balls and SVD surplus cliff">
  <rect x="0" y="0" width="760" height="240" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Left panel: Disjoint Hamming Balls -->
  <text x="24" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">1. Discrete Fault Tolerance (CODE.U1)</text>
  <circle cx="115" cy="122" r="56" fill="#e8f3fa" stroke="#0072B2" stroke-width="2" stroke-dasharray="5 3"/>
  <circle cx="115" cy="122" r="5" fill="#0072B2"/>
  <text x="115" y="109" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0072B2">F(x)</text>
  <text x="115" y="143" text-anchor="middle" font-size="9.5" fill="#374151">radius t</text>

  <circle cx="260" cy="122" r="56" fill="#fff7ed" stroke="#D55E00" stroke-width="2" stroke-dasharray="5 3"/>
  <circle cx="260" cy="122" r="5" fill="#D55E00"/>
  <text x="260" y="109" text-anchor="middle" font-size="10.5" font-weight="700" fill="#D55E00">F(x')</text>
  <text x="260" y="143" text-anchor="middle" font-size="9.5" fill="#374151">radius t</text>

  <line x1="122" y1="122" x2="253" y2="122" stroke="#1f2937" stroke-width="1.5"/>
  <text x="188" y="116" text-anchor="middle" font-size="10" font-weight="700" fill="#1f2937">d_T ≥ 2t + s + 1</text>
  <text x="188" y="202" text-anchor="middle" font-size="10" fill="#0072B2">[18,13,3]₂: 1-error (19 patterns)</text>
  <text x="188" y="218" text-anchor="middle" font-size="10" fill="#D55E00">d_T ≥ 5 needed for 2-error (667 patterns)</text>

  <!-- Divider -->
  <line x1="378" y1="18" x2="378" y2="222" stroke="var(--border, #d8d2c7)" stroke-width="1"/>

  <!-- Right panel: 30 -> 35 -> 40 cliff -->
  <text x="400" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">2. Continuous Surplus Cliff (even30, s = 4)</text>
  <line x1="435" y1="184" x2="730" y2="184" stroke="#5B6472" stroke-width="1.5"/>
  <line x1="435" y1="48" x2="435" y2="184" stroke="#5B6472" stroke-width="1.5"/>
  <text x="428" y="56" text-anchor="end" font-size="9" fill="#5B6472">16,000×</text>
  <text x="428" y="120" text-anchor="end" font-size="9" fill="#5B6472">~1,000×</text>
  <text x="428" y="186" text-anchor="end" font-size="9" fill="#5B6472">100×</text>

  <rect x="466" y="54" width="58" height="130" fill="#D55E00" rx="4"/>
  <text x="495" y="47" text-anchor="middle" font-size="10.5" font-weight="700" fill="#D55E00">15,930×</text>
  <text x="495" y="201" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f2937">30 rows</text>
  <text x="495" y="216" text-anchor="middle" font-size="9" fill="#D55E00">r=0 (E[κ]=∞)</text>

  <rect x="558" y="124" width="58" height="60" fill="#E69F00" rx="4"/>
  <text x="587" y="117" text-anchor="middle" font-size="10" font-weight="700" fill="#b45309">E[κ²]=∞</text>
  <text x="587" y="201" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f2937">35 rows</text>
  <text x="587" y="216" text-anchor="middle" font-size="9" fill="#b45309">r=1 (mean only)</text>

  <rect x="650" y="168" width="58" height="16" fill="#009E73" rx="4"/>
  <text x="679" y="161" text-anchor="middle" font-size="10.5" font-weight="700" fill="#007755">91–172×</text>
  <text x="679" y="201" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1f2937">40 rows</text>
  <text x="679" y="216" text-anchor="middle" font-size="9" fill="#007755">r=2 (~100× calmer!)</text>
</svg>"""
)

FIGURES["fig04_activations"] = (
    "Figure 7.1 — Exact Geometric Quotients of Zero-Bias Activations (ACT.MASTER): what each activation collapses vs. separates.",
    """<svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Activation geometric quotients">
  <rect x="0" y="0" width="760" height="230" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Panel 1: ReLU -->
  <g transform="translate(18,18)">
    <rect width="170" height="194" rx="8" fill="#fff" stroke="#E69F00" stroke-width="1.8"/>
    <text x="85" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">ReLU (1-Layer)</text>
    <line x1="25" y1="100" x2="145" y2="100" stroke="#cbd5e1" stroke-width="1"/>
    <line x1="85" y1="44" x2="85" y2="144" stroke="#cbd5e1" stroke-width="1"/>
    <line x1="35" y1="132" x2="135" y2="62" stroke="#E69F00" stroke-width="3"/>
    <circle cx="60" cy="114.5" r="4" fill="#E69F00"/><circle cx="110" cy="79.5" r="4" fill="#E69F00"/><circle cx="128" cy="67" r="4" fill="#E69F00"/>
    <text x="85" y="164" text-anchor="middle" font-size="10" font-weight="700" fill="#1f2937">Unoriented Line L</text>
    <text x="85" y="180" text-anchor="middle" font-size="9.5" fill="#5B6472">R_L = 0, M₁ = 0</text>
  </g>
  <!-- Panel 2: Deep bias-free ReLU -->
  <g transform="translate(202,18)">
    <rect width="170" height="194" rx="8" fill="#fff" stroke="#D55E00" stroke-width="1.8"/>
    <text x="85" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#D55E00">Deep Bias-Free ReLU</text>
    <line x1="25" y1="100" x2="145" y2="100" stroke="#cbd5e1" stroke-width="1"/>
    <line x1="85" y1="44" x2="85" y2="144" stroke="#cbd5e1" stroke-width="1"/>
    <line x1="85" y1="100" x2="138" y2="62" stroke="#D55E00" stroke-width="3"/>
    <line x1="85" y1="100" x2="35" y2="134" stroke="#56B4E9" stroke-width="3"/>
    <circle cx="110" cy="82" r="4" fill="#D55E00"/><circle cx="128" cy="69" r="4" fill="#D55E00"/>
    <text x="85" y="164" text-anchor="middle" font-size="10" font-weight="700" fill="#1f2937">Oriented Rays ±θ</text>
    <text x="85" y="180" text-anchor="middle" font-size="9.5" fill="#5B6472">(+2@v, −1@2v) blind ∀depth</text>
  </g>
  <!-- Panel 3: Sigmoid / tanh -->
  <g transform="translate(386,18)">
    <rect width="170" height="194" rx="8" fill="#fff" stroke="#0072B2" stroke-width="1.8"/>
    <text x="85" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0072B2">Sigmoid / tanh</text>
    <circle cx="85" cy="96" r="24" fill="none" stroke="#93c5fd" stroke-dasharray="3 2"/>
    <circle cx="85" cy="96" r="42" fill="none" stroke="#0072B2" stroke-dasharray="3 2"/>
    <circle cx="105" cy="82" r="5" fill="#0072B2"/><text x="114" y="80" font-size="9.5" font-weight="700" fill="#0072B2">+</text>
    <circle cx="65" cy="110" r="5" fill="#D55E00"/><text x="53" y="118" font-size="9.5" font-weight="700" fill="#D55E00">−</text>
    <text x="85" y="164" text-anchor="middle" font-size="10" font-weight="700" fill="#1f2937">Antipodal Diff D_v</text>
    <text x="85" y="180" text-anchor="middle" font-size="9.5" fill="#5B6472">Every radius; blind to P_v</text>
  </g>
  <!-- Panel 4: SiLU / GELU / SwiGLU -->
  <g transform="translate(570,18)">
    <rect width="172" height="194" rx="8" fill="#fff" stroke="#009E73" stroke-width="1.8"/>
    <text x="86" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#007755">SiLU / GELU (→ SwiGLU)</text>
    <circle cx="86" cy="96" r="24" fill="none" stroke="#009E73" stroke-width="2"/>
    <circle cx="86" cy="96" r="42" fill="none" stroke="#CC79A7" stroke-width="2"/>
    <circle cx="106" cy="82" r="4.5" fill="#009E73"/><circle cx="66" cy="110" r="4.5" fill="#009E73"/>
    <text x="86" y="164" text-anchor="middle" font-size="10" font-weight="700" fill="#1f2937">Antipodal Sum P_v</text>
    <text x="86" y="180" text-anchor="middle" font-size="9.5" fill="#5B6472">Gating swaps P ↔ D!</text>
  </g>
</svg>"""
)

FIGURES["fig05_outliers_rmsnorm"] = (
    "Figure 10.1 — Why Tiny Directions Dominate: 199× Outlier Dominance (tanh vs. ReLU) and RMSNorm 1/r(k) Tangential Amplification.",
    """<svg viewBox="0 0 760 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="199x outlier dominance and RMSNorm amplification">
  <rect x="0" y="0" width="760" height="230" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Left: 199x Outlier Bar -->
  <text x="24" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">1. Sample-Efficiency Under 1% Outliers</text>
  <text x="24" y="44" font-size="10" fill="#5B6472">Target g(X) = sign(X); 99% at |X|=1, 1% at |X|=R → ∞</text>
  <text x="24" y="84" font-size="11" font-weight="700" fill="#0072B2">tanh (bounded)</text>
  <rect x="132" y="68" width="210" height="24" rx="4" fill="#0072B2"/>
  <text x="348" y="85" font-size="11" font-weight="700" fill="#0072B2">R² → 1.000</text>

  <text x="24" y="130" font-size="11" font-weight="700" fill="#D55E00">ReLU (linear)</text>
  <rect x="132" y="114" width="6" height="24" rx="2" fill="#D55E00"/>
  <text x="146" y="131" font-size="11" font-weight="700" fill="#D55E00">R² → 0.0050 (199× worse!)</text>

  <rect x="24" y="158" width="330" height="50" rx="6" fill="#fff" stroke="#e2ddd3"/>
  <text x="36" y="178" font-size="10" font-weight="700" fill="#1f2937">Small-Bias Collapse (ACT.3h–3j):</text>
  <text x="36" y="196" font-size="10" fill="#4b5563">Raw s_min = Θ(b^1.5) · Norm λ_min = Θ(b) · Grid 7 → 5</text>

  <line x1="380" y1="18" x2="380" y2="214" stroke="var(--border, #d8d2c7)"/>

  <!-- Right: RMSNorm Jacobian -->
  <text x="402" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">2. RMSNorm Jacobian: DN(k)h = h / r(k)</text>
  <text x="402" y="44" font-size="10" fill="#5B6472">Small pre-norm RMS r(k) magnifies angular perturbations</text>
  <!-- Circle of radius sqrt(d) -->
  <circle cx="510" cy="134" r="64" fill="none" stroke="#0072B2" stroke-width="2" stroke-dasharray="5 3"/>
  <circle cx="510" cy="134" r="3.5" fill="#1f2937"/>
  <!-- Short key vector k -->
  <line x1="510" y1="134" x2="532" y2="122" stroke="#D55E00" stroke-width="3"/>
  <text x="524" y="148" font-size="10" font-weight="700" fill="#D55E00">small k (r=0.1)</text>
  <!-- Tiny tangential error h -->
  <line x1="532" y1="122" x2="528" y2="114" stroke="#E69F00" stroke-width="2.5"/>
  <!-- Amplified projected arc on sphere -->
  <line x1="510" y1="134" x2="566" y2="103" stroke="#0072B2" stroke-width="2" stroke-dasharray="3 2"/>
  <line x1="510" y1="134" x2="549" y2="83" stroke="#D55E00" stroke-width="2.2"/>
  <path d="M 566 103 A 64 64 0 0 0 549 83" fill="none" stroke="#D55E00" stroke-width="3.5"/>
  <text x="588" y="92" font-size="10.5" font-weight="700" fill="#D55E00">10× larger</text>
  <text x="588" y="107" font-size="10.5" font-weight="700" fill="#D55E00">angular jump!</text>
  <text x="588" y="150" font-size="9.5" fill="#007755">Radial error ‖ k:</text>
  <text x="588" y="164" font-size="9.5" fill="#007755">crushed → 0</text>
  <text x="588" y="196" font-size="9.5" font-style="italic" fill="#5B6472">Explains Ch. 17 sink crash</text>
</svg>"""
)

FIGURES["fig06_attention_sink"] = (
    "Figure 17.1 — The 0.0004% Attention-Sink Collapse & Rescue: unweighted Hessian H₀ wrecks downstream attention (0.9849 → 0.0004) while trace-normalized H_sink rescues it (0.9885) and delivers 21%–38% matched-byte KL reductions on Qwen3-4B.",
    """<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Attention sink disaster and Gnomon v2.1 results">
  <rect x="0" y="0" width="760" height="250" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Left: Lab 1 Sink output curve -->
  <text x="22" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">1. Lab 1: Attention Output vs. Token Position</text>
  <text x="22" y="42" font-size="9.5" fill="#5B6472">Token t=0 holds only 0.0004% of Tr(H₀) — yet controls every downstream position</text>
  <line x1="56" y1="196" x2="352" y2="196" stroke="#5B6472" stroke-width="1.5"/>
  <line x1="56" y1="60" x2="56" y2="196" stroke="#5B6472" stroke-width="1.5"/>
  <text x="49" y="66" text-anchor="end" font-size="9" fill="#5B6472">1.0</text>
  <text x="49" y="131" text-anchor="end" font-size="9" fill="#5B6472">0.5</text>
  <text x="49" y="198" text-anchor="end" font-size="9" fill="#5B6472">0.0</text>
  <text x="56" y="212" font-size="9" fill="#5B6472">t=0</text>
  <text x="342" y="212" text-anchor="end" font-size="9" fill="#5B6472">t=2500</text>

  <!-- Reference curve -->
  <polyline points="58,64 140,65 240,66 348,67" fill="none" stroke="#1f2937" stroke-width="2.5" stroke-dasharray="5 3"/>
  <text x="220" y="59" font-size="9.5" font-weight="700" fill="#1f2937">Reference: 0.9849</text>
  <!-- Rescued curve -->
  <polyline points="58,64 140,65 240,65 348,66" fill="none" stroke="#009E73" stroke-width="2.8"/>
  <text x="215" y="82" font-size="10" font-weight="700" fill="#007755">Trace-Norm H_sink: 0.9885</text>
  <!-- Unweighted collapse -->
  <polyline points="58,64 68,150 92,186 150,194 348,195" fill="none" stroke="#D55E00" stroke-width="2.8"/>
  <text x="155" y="182" font-size="10" font-weight="700" fill="#D55E00">Unweighted H₀: collapses → 0.0004!</text>

  <line x1="376" y1="18" x2="376" y2="232" stroke="var(--border, #d8d2c7)"/>

  <!-- Right: Qwen3-4B 0-Byte Delta Bars -->
  <text x="396" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">2. Qwen3-4B Locked 100K T (0 Extra Bytes)</text>
  <text x="396" y="42" font-size="9.5" fill="#5B6472">Mean KL reduction vs. Stock L + MMLU-Pro guardrail</text>

  <text x="398" y="80" font-size="10.5" font-weight="700" fill="#1f2937">IQ2_XXS</text>
  <rect x="466" y="66" width="182" height="20" rx="3" fill="#009E73"/>
  <text x="654" y="80" font-size="10" font-weight="700" fill="#007755">−38.0% · +4.4pp ✓</text>

  <text x="398" y="114" font-size="10.5" font-weight="700" fill="#1f2937">IQ2_XS</text>
  <rect x="466" y="100" width="120" height="20" rx="3" fill="#009E73"/>
  <text x="592" y="114" font-size="10" font-weight="700" fill="#007755">−25.0% · +6.6pp ✓</text>

  <text x="398" y="148" font-size="10.5" font-weight="700" fill="#1f2937">Q4_K_M</text>
  <rect x="466" y="134" width="103" height="20" rx="3" fill="#0072B2"/>
  <text x="575" y="148" font-size="10" font-weight="700" fill="#0072B2">−21.5% · +3.8pp ✓</text>

  <text x="398" y="182" font-size="10.5" font-weight="700" fill="#D55E00">IQ3_XXS</text>
  <rect x="466" y="168" width="121" height="20" rx="3" fill="#E69F00" stroke="#D55E00" stroke-width="1.5"/>
  <text x="593" y="182" font-size="10" font-weight="700" fill="#D55E00">−25.1% · −3.6pp ✗</text>

  <text x="398" y="214" font-size="9.5" fill="#D55E00">Honest Boundary (Q.KL-FLIP): lower KL does NOT</text>
  <text x="398" y="228" font-size="9.5" fill="#D55E00">guarantee higher multiple-choice decision margins!</text>
</svg>"""
)

FIGURES["fig07_loops_horizon"] = (
    "Figure 18.1 — Looped Computation: Equal-Index Paired Codebook Cancellation (U.L3) and Finite Optimal Depth T*(σ) Under Compulsory Drift (U.L4-B).",
    """<svg viewBox="0 0 760 245" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Paired codebooks and finite optimal horizon">
  <rect x="0" y="0" width="760" height="245" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <!-- Left: Paired vs Tied Resonance -->
  <text x="22" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">1. Equal-Index Paired Codebooks (U.L3)</text>
  <text x="22" y="42" font-size="9.5" fill="#5B6472">One 4-bit index stream q_i decoded via cᴬ = μ+v, cᴮ = μ−v</text>

  <rect x="26" y="58" width="322" height="72" rx="8" fill="#fff7ed" stroke="#D55E00" stroke-width="1.6"/>
  <text x="38" y="77" font-size="10.5" font-weight="700" fill="#D55E00">Tied (A, A, A, A): Coherent Resonance</text>
  <text x="38" y="96" font-size="10" fill="#1f2937">Errors add in phase: +e → +e → +e → +e</text>
  <text x="38" y="114" font-size="10" font-weight="700" fill="#9a3412">Lab 2: R₄ = 3.2, Loss = 0.5 · Live 27B: R₄ = 2.55</text>

  <rect x="26" y="144" width="322" height="76" rx="8" fill="#e6f6f0" stroke="#009E73" stroke-width="1.8"/>
  <text x="38" y="163" font-size="10.5" font-weight="700" fill="#007755">Paired ALT (A, B, A, B): Destructive Cancellation</text>
  <text x="38" y="182" font-size="10" fill="#1f2937">Differential ±v cancels across passes at exact same bytes</text>
  <text x="38" y="200" font-size="10" font-weight="700" fill="#007755">Lab 2: R₄ = 0.0, Loss = 0.0 · 27B KL = 0.921× RTN4</text>

  <line x1="372" y1="18" x2="372" y2="228" stroke="var(--border, #d8d2c7)"/>

  <!-- Right: Finite Optimal Depth U-curve -->
  <text x="394" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">2. Finite Optimal Horizon T*(σ) (Lab 4)</text>
  <text x="394" y="42" font-size="9.5" fill="#5B6472">Even as σ_min(O_T) = √T grows strictly, drift σ bends risk upward</text>
  <line x1="426" y1="194" x2="732" y2="194" stroke="#5B6472" stroke-width="1.5"/>
  <line x1="426" y1="58" x2="426" y2="194" stroke="#5B6472" stroke-width="1.5"/>
  <text x="418" y="198" text-anchor="end" font-size="9" fill="#5B6472">0</text>
  <text x="418" y="64" text-anchor="end" font-size="9" fill="#5B6472">Risk</text>
  <text x="430" y="210" font-size="9" fill="#5B6472">T=1</text>
  <text x="500" y="210" font-size="9" fill="#5B6472">T=4</text>
  <text x="570" y="210" font-size="9" fill="#5B6472">T=7</text>
  <text x="646" y="210" font-size="9" fill="#5B6472">T=12</text>
  <text x="718" y="210" font-size="9" fill="#5B6472">T=20</text>

  <!-- sigma = 0 (monotone down) -->
  <polyline points="434,76 470,132 520,162 600,178 724,188" fill="none" stroke="#0072B2" stroke-width="2.2"/>
  <text x="688" y="182" font-size="9.5" font-weight="700" fill="#0072B2">σ=0</text>

  <!-- sigma = 0.01 (min at T=7) -->
  <polyline points="434,76 470,130 520,156 570,166 615,152 652,112 676,66" fill="none" stroke="#009E73" stroke-width="2.4"/>
  <circle cx="570" cy="166" r="4.5" fill="#009E73"/>
  <text x="570" y="155" text-anchor="middle" font-size="9.5" font-weight="700" fill="#007755">σ=0.01 (T*=7)</text>

  <!-- sigma = 0.1 (min at T=4) -->
  <polyline points="434,74 468,118 500,136 530,118 556,64" fill="none" stroke="#D55E00" stroke-width="2.4"/>
  <circle cx="500" cy="136" r="4.5" fill="#D55E00"/>
  <text x="518" y="138" font-size="9.5" font-weight="700" fill="#D55E00">σ=0.1 (T*=4)</text>

  <text x="580" y="232" text-anchor="middle" font-size="9.5" fill="#5B6472">Additional depth is an opportunity, never a guarantee.</text>
</svg>"""
)

FIGURES["fig08_kv_axes"] = (
    "Figure 19.1 — Four-Axis KV-Cache Reduction vs. The Irreducible Needle Floor: intrinsic memory is O(K_needle + r_smooth), not sequence length L.",
    """<svg viewBox="0 0 760 255" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four-axis KV reduction and needle floor">
  <rect x="0" y="0" width="760" height="255" rx="10" fill="var(--fig-bg, #f7f5ef)" stroke="var(--border, #e2ddd3)"/>
  <text x="22" y="26" font-size="12.5" font-weight="700" fill="var(--ink, #1b2028)">Four Orthogonal Reduction Axes (Ch. 19–20) vs. Irreducible Floor (Ch. 21)</text>

  <!-- Axis I -->
  <rect x="22" y="42" width="168" height="106" rx="8" fill="#fff" stroke="#0072B2" stroke-width="1.8"/>
  <text x="106" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0072B2">AXIS I · Smooth (R_g ≤ 8)</text>
  <text x="106" y="80" text-anchor="middle" font-size="10" fill="#1f2937">Moment-Matched Slots</text>
  <text x="106" y="96" text-anchor="middle" font-size="10" font-weight="700" fill="#0072B2">b = 1 + rank(C_g)</text>
  <text x="106" y="114" text-anchor="middle" font-size="9.5" fill="#4b5563">Lab: 120 → 4 (err 0.0015)</text>
  <text x="106" y="132" text-anchor="middle" font-size="9" fill="#5B6472">Cubic err ≤ R³/(36√3)</text>

  <!-- Axis II -->
  <rect x="204" y="42" width="168" height="106" rx="8" fill="#fff" stroke="#009E73" stroke-width="1.8"/>
  <text x="288" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#007755">AXIS II · Tropical (R_g &gt; 8)</text>
  <text x="288" y="80" text-anchor="middle" font-size="10" fill="#1f2937">PA-AM + GQA Coupled EB</text>
  <text x="288" y="96" text-anchor="middle" font-size="10" font-weight="700" fill="#007755">Frozen V + 1.56% β⁽ᵍ⁾</text>
  <text x="288" y="114" text-anchor="middle" font-size="9.5" fill="#4b5563">Qwen3-4B 8×: 11.52 PPL</text>
  <text x="288" y="132" text-anchor="middle" font-size="9" fill="#5B6472">QuALITY 10×: 59.22%</text>

  <!-- Axis III -->
  <rect x="386" y="42" width="168" height="106" rx="8" fill="#fff" stroke="#E69F00" stroke-width="1.8"/>
  <text x="470" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b45309">AXIS III · Channels</text>
  <text x="470" y="80" text-anchor="middle" font-size="10" fill="#1f2937">V–O Gauge Truncation</text>
  <text x="470" y="96" text-anchor="middle" font-size="10" font-weight="700" fill="#b45309">Protect K (8b) &gt; V (4b)</text>
  <text x="470" y="114" text-anchor="middle" font-size="9.5" fill="#4b5563">K/V sens: 3.25× → 9.26×</text>
  <text x="470" y="132" text-anchor="middle" font-size="9" fill="#5B6472">Exact MSE ∑ σ_j²</text>

  <!-- Axis IV -->
  <rect x="568" y="42" width="170" height="106" rx="8" fill="#fff" stroke="#CC79A7" stroke-width="1.8"/>
  <text x="653" y="61" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9d174d">AXIS IV · Hybrid O(1)</text>
  <text x="653" y="80" text-anchor="middle" font-size="10" fill="#1f2937">3:1 DeltaNet : FullAttn</text>
  <text x="653" y="96" text-anchor="middle" font-size="10" font-weight="700" fill="#9d174d">84% → 99.99% D Cut</text>
  <text x="653" y="114" text-anchor="middle" font-size="9.5" fill="#4b5563">Frozen-KV cost +0.25%</text>
  <text x="653" y="132" text-anchor="middle" font-size="9" fill="#5B6472">75% layers length-indep.</text>

  <!-- Bottom Hard Floor Bar -->
  <rect x="22" y="166" width="716" height="72" rx="8" fill="#fff7ed" stroke="#D55E00" stroke-width="2"/>
  <text x="380" y="188" text-anchor="middle" font-size="11.5" font-weight="700" fill="#D55E00">THE UNBREAKABLE IRREDUCIBILITY FLOOR (KV.U2 / KV.U2-R)</text>
  <text x="380" y="207" text-anchor="middle" font-size="10.5" fill="#1f2937">K independent passkeys require ≥ K log₂ A bits &amp; b ≥ K slots (32 → 8 hits RMS ≥ 0.8648 exact!)</text>
  <text x="380" y="225" text-anchor="middle" font-size="10" font-style="italic" fill="#9a3412">Compounding all 4 axes: 4,096 MiB → 48 MiB (85.3× incl. metadata) when K_needle + r_smooth ≪ L.</text>
</svg>"""
)
