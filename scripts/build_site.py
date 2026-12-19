#!/usr/bin/env python3
"""build_github_io_site.py — Generate the publication-ready GitHub Pages (github.io) static web book."""
from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from svg_figures import FIGURES

ROOT = Path(__file__).resolve().parent.parent
BOOK_DIR = ROOT / "book"
SITE_DIR = ROOT / "docs"
ASSETS_DIR = SITE_DIR / "assets"

PART_FILES = [
    ("Part I", "When Your Data Contains an Answer Your Model Cannot See", "PART_1_DATA_MODELS.md"),
    ("Part II", "Enough Information Is Not the Same as Reliable Information", "PART_2_RELIABLE_INFORMATION.md"),
    ("Part III", "Why Neural Activations See Different Shapes", "PART_3_ACTIVATION_GEOMETRY.md"),
    ("Part IV", "How Neural Networks Learn Hidden Information", "PART_4_NEURAL_LEARNING.md"),
    ("Part V", "How to Change a Neural Network Without Losing What Matters", "PART_5_HIDDEN_SYMMETRIES.md"),
    ("Part VI", "Why Transformer KV Caches Can Be Much Smaller", "PART_6_KV_CACHE_REDUCTION.md"),
]

BADGE_CLASSES = {
    "PROVED": "badge-proved",
    "FORMALIZED": "badge-formal",
    "NUMERICALLY CHECKED": "badge-num",
    "PREREGISTERED": "badge-prereg",
    "EMPIRICAL": "badge-emp",
    "COUNTEREXAMPLE": "badge-ce",
    "FAILED GATE": "badge-fail",
    "OPEN": "badge-open",
    "OPEN / EMPIRICAL": "badge-open",
}


# ---------------------------------------------------------------------------
# Lightweight, math-safe Markdown -> HTML renderer
# ---------------------------------------------------------------------------

def _inline_md(text: str) -> str:
    """Convert inline Markdown while keeping KaTeX math ($...$, $$...$$) 100% untouched."""
    tokens: list[str] = []

    def stash(raw_html: str) -> str:
        idx = len(tokens)
        tokens.append(raw_html)
        return f"\x00TOK{idx}\x00"

    # 1. Escape literal currency \$ BEFORE math detection so KaTeX never triggers on prose prices!
    text = text.replace(r"\$", "\x01DOLLAR\x01")

    # 2. Stash inline code `...`
    def repl_code(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", "$")
        return stash(f"<code>{html.escape(inner)}</code>")
    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 3. Stash display math $$...$$ and inline math $...$ (restore \$ inside math for KaTeX!)
    def repl_dmath(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", r"\$")
        return stash(f'<span class="math-display">$${html.escape(inner)}$$</span>')
    text = re.sub(r"\$\$(.+?)\$\$", repl_dmath, text, flags=re.DOTALL)

    def repl_imath(m: re.Match) -> str:
        inner = m.group(1).replace("\x01DOLLAR\x01", r"\$")
        return stash(f'<span class="math-inline">${html.escape(inner)}$</span>')
    text = re.sub(r"\$(?!\s)([^\$\n]+?)(?<!\s)\$", repl_imath, text)

    # 4. Escape HTML in remaining prose
    text = html.escape(text)
    text = text.replace("\x01DOLLAR\x01", "&#36;")

    # 5. Links [label](url)
    def repl_link(m: re.Match) -> str:
        lbl, url = m.group(1), m.group(2)
        ext = ' target="_blank" rel="noopener"' if url.startswith("http") else ""
        return f'<a href="{url}"{ext}>{lbl}</a>'
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 6. Bold & italic
    text = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    # 7. Restore stashed tokens
    for i, val in enumerate(tokens):
        text = text.replace(f"\x00TOK{i}\x00", val)
    return text


def _render_badges_from_line(line: str) -> str:
    found = re.findall(r"`\[([^\]]+)\]`", line)
    if not found:
        return ""
    pills = []
    for b in found:
        cls = BADGE_CLASSES.get(b.upper(), "badge-open")
        pills.append(f'<span class="badge {cls}">{html.escape(b)}</span>')
    return '<div class="badge-bar" aria-label="Evidence status">' + "".join(pills) + "</div>"


def md_to_html(md: str) -> str:
    """Convert structured chapter/appendix Markdown to publication HTML."""
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Embedded SVG figure marker <!-- FIG:key -->
        m_fig = re.match(r"^<!--\s*FIG:([a-zA-Z0-9_]+)\s*-->$", stripped)
        if m_fig:
            key = m_fig.group(1)
            if key in FIGURES:
                cap, svg = FIGURES[key]
                out.append(
                    f'<figure class="book-figure" id="fig-{key}">'
                    f'<div class="svg-wrap">{svg}</div>'
                    f'<figcaption>{html.escape(cap)}</figcaption></figure>'
                )
            i += 1
            continue

        # Collapsible proof / research drawer <!-- PROOF_START: title -->
        m_pf = re.match(r"^<!--\s*PROOF_START:\s*(.*?)\s*-->$", stripped)
        if m_pf:
            title = m_pf.group(1)
            i += 1
            buf = []
            while i < n and not re.match(r"^<!--\s*PROOF_END\s*-->$", lines[i].strip()):
                buf.append(lines[i])
                i += 1
            i += 1  # consume PROOF_END
            inner_html = md_to_html("\n".join(buf))
            out.append(
                f'<details class="proof-drawer"><summary>{_inline_md(title)}</summary>'
                f'<div class="proof-body">{inner_html}</div></details>'
            )
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "text"
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_str = "\n".join(code_lines)
            label = {"python": "Python · Executable NumPy Lab", "sql": "SQL", "yaml": "YAML", "text": "Text"}.get(lang, lang.upper())
            out.append(
                f'<div class="code-wrap"><div class="code-head">'
                f'<span class="code-lang">{html.escape(label)}</span>'
                f'<button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button></div>'
                f'<pre><code class="language-{html.escape(lang)}">{html.escape(code_str)}</code></pre></div>'
            )
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2]
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                math_body = "\n".join(math_lines)
            out.append(f'<div class="math-block">$${html.escape(math_body)}$$</div>')
            continue

        # Headings
        m_h = re.match(r"^(#{1,5})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            slug = re.sub(r"[^a-z0-9]+", "-", htxt.lower()).strip("-")[:60]
            out.append(f'<h{lvl} id="{slug}">{_inline_md(htxt)}</h{lvl}>')
            i += 1
            continue

        # Blockquotes (Badges, TL;DR Diagnostic Card, Theorem Box, Sidebar, or normal quote)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            first = q_lines[0] if q_lines else ""
            if first.startswith("**Badges:**"):
                out.append(_render_badges_from_line(first))
            elif "TL;DR" in first or "Diagnostic Card" in first:
                inner = md_to_html("\n".join(q_lines[1:]))
                out.append(f'<aside class="tldr-card"><div class="card-kicker">TL;DR · Diagnostic Card</div>{inner}</aside>')
            elif first.startswith("**Theorem "):
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<div class="theorem-box">{inner}</div>')
            elif first.startswith("**Sidebar"):
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<aside class="sidebar-note">{inner}</aside>')
            else:
                inner = md_to_html("\n".join(q_lines))
                out.append(f'<blockquote class="callout">{inner}</blockquote>')
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            hdr_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for ac in align_cells:
                if ac.endswith(":") and ac.startswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows_html = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = []
                for idx_c, cell in enumerate(cells):
                    al = aligns[idx_c] if idx_c < len(aligns) else "left"
                    tds.append(f'<td style="text-align:{al}">{_inline_md(cell)}</td>')
                rows_html.append("<tr>" + "".join(tds) + "</tr>")
                i += 1
            ths = "".join(
                f'<th style="text-align:{aligns[k] if k < len(aligns) else "left"}">{_inline_md(h)}</th>'
                for k, h in enumerate(hdr_cells)
            )
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead>'
                f'<tbody>{"".join(rows_html)}</tbody></table></div>'
            )
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and (re.match(r"^[-*]\s+", lines[i].strip()) or (lines[i].startswith("  ") and items)):
                if re.match(r"^[-*]\s+", lines[i].strip()):
                    items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            lis = "".join(f"<li>{_inline_md(it)}</li>" for it in items)
            out.append(f"<ul>{lis}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and (re.match(r"^\d+\.\s+", lines[i].strip()) or (lines[i].startswith("   ") and items)):
                if re.match(r"^\d+\.\s+", lines[i].strip()):
                    items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            lis = "".join(f"<li>{_inline_md(it)}</li>" for it in items)
            out.append(f"<ol>{lis}</ol>")
            continue

        # Paragraph (collect consecutive non-special lines)
        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt.startswith("<!--")
                or nxt.startswith("|")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            p_lines.append(nxt)
            i += 1
        out.append(f"<p>{_inline_md(' '.join(p_lines))}</p>")

    return "\n".join(out)


def strip_plain_text(md: str) -> str:
    txt = re.sub(r"```.*?```", " ", md, flags=re.DOTALL)
    txt = re.sub(r"<!--.*?-->", " ", txt)
    txt = re.sub(r"[#*_`>|]", " ", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()


# ---------------------------------------------------------------------------
# Parse Chapters from PART_*.md
# ---------------------------------------------------------------------------

def parse_all_chapters() -> list[dict]:
    chapters: list[dict] = []
    for part_num, part_title, fname in PART_FILES:
        raw = (BOOK_DIR / fname).read_text(encoding="utf-8")
        # Split on "## Chapter N — ..."
        splits = re.split(r"(?=^## Chapter \d+\s+—)", raw, flags=re.MULTILINE)
        part_intro = splits[0].strip()
        for idx_s, chunk in enumerate(splits[1:]):
            lines = chunk.strip().splitlines()
            m_hdr = re.match(r"^## Chapter (\d+)\s+—\s+(.*)$", lines[0].strip())
            if not m_hdr:
                continue
            ch_num = int(m_hdr.group(1))
            ch_title = m_hdr.group(2).strip()
            ch_sub = ""
            body_start = 1
            if len(lines) > 1 and lines[1].strip().startswith("### "):
                ch_sub = lines[1].strip()[4:].strip().strip("*")
                body_start = 2
            body_md = "\n".join(lines[body_start:]).strip()
            # Drop trailing --- separator if present
            body_md = re.sub(r"\n---\s*$", "", body_md).strip()
            words = len(body_md.split())
            read_min = max(3, math.ceil(words / 210))
            chapters.append({
                "num": ch_num,
                "slug": f"ch{ch_num:02d}.html",
                "part_num": part_num,
                "part_title": part_title,
                "part_intro": part_intro if idx_s == 0 else "",
                "title": ch_title,
                "subtitle": ch_sub,
                "body_md": body_md,
                "words": words,
                "read_min": read_min,
            })
    chapters.sort(key=lambda c: c["num"])
    assert len(chapters) == 21, f"Expected 21 chapters, found {len(chapters)}"
    return chapters


# ---------------------------------------------------------------------------
# Reference Hub Builders (Theorems, Negative Results, Evidence)
# ---------------------------------------------------------------------------

def build_theorems_md() -> str:
    return r"""# Formal Theorem & Machine-Verification Index
### *Exact Assumptions, Proof Status, Lean 4.33 Correspondence, and Cross-Domain Seams*

> **Badges:** `[PROVED]` · `[FORMALIZED]` · `[NUMERICALLY CHECKED]`

Every headline result in *Hidden Information* is listed below with its exact mathematical scope and formal verification boundary. **A formalized algebraic core proves an exact statement under stated hypotheses; it does not certify empirical neural-network assumptions outside Lean.**

---

## 1. Master Theorem Registry (Pillars I–VIII + Edition 2 Extensions)

| ID | Result Name | Chapter | Status | Formal / Verification Artifact | Honest Scope Boundary |
|---|---|---|---|---|---|
| **`U.1-R`** | Exact Recoverability (`E_M ⊆ E_T`) & First-Loss Breakpoint | Ch. 1 | `[PROVED]` `[FORMALIZED]` | `Filtered.lean` | Exact collisions; continuous near-collisions need `U.2-L` |
| **`U.2-R`** | Robust Fiber Obstruction (`≥ ½ d_Y` floor) | Ch. 1, 5 | `[PROVED]` | Elementary triangle inequality | Universal lower bound; not always tight in high-D |
| **`U.2`** | Transportation Cycles (`rank(P_I C P_J)`), Temporal $R_{\mathrm{ord}}$, Post-Pooling Floor, Shannon Supermodularity | Ch. 2–4 | `[PROVED]` `[NUMERICALLY CHECKED]` | Labs A–B, `REL-NEURAL-05` | Nonnegativity/FDs can shrink continuous cycle space |
| **`CODE.U1`** | Exact Fault-Tolerant Probe Classification (`d_T ≥ 2t + s + 1`) | Ch. 5 | `[PROVED]` `[FORMALIZED]` | `Signs.lean` (`[18,13,3]_2`), `Recovery.lean` (11 axiom-free), Lab C | Discrete alphabets; > t faults can mis-correct |
| **`CODE.U2-A`** | Joint Agreement Union Bound & Proximity-Gap Meaning | Ch. 5 | `[PROVED]` | Union bound | Plain-language bridge; specialized RS proofs live in research archive |
| **`CODE.U3-A`** | Factorial-Free Hasse Derivatives (`D^[j] f`, mod-2 $X^2$) | Ch. 5 | `[PROVED]` | Binomial identity | Elementary identity, not a proximity-gap security proof |
| **`U.2-L`** | Linear Target-Recovery Minimax (`R_ε* = ε ||B A⁺||_2`) | Ch. 6 | `[PROVED]` | Exact 5-line proof | Unrestricted $x$, bounded $\ell_2$ noise |
| **`U.5`** | Saturated-Core Target-Specific Stable Dilworth (`q_*(b; ℓ)`, `30→35→40`) | Ch. 6 | `[PROVED]` `[FORMALIZED]` `[EMPIRICAL]` | `Budget.lean`, `Price.lean`, `Superposition.lean` (17 decls), Lab D | Exact $1/\chi^2_{r+1}$ assumes Gaussian measurement rows |
| **`ACT.1`** | Exact Activation Quotient (Parity Decoupling & Finite Ridge Cancellation) | Ch. 7–8 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (`silent_parity_decouple`) | Finite set $V$, unrestricted weights $w \in \mathbb{R}^d$ |
| **`ACT.1g+`** | One-Sided Smooth-at-Zero Dilation Rigidity (`ACT.ORDINARY`) | Ch. 8 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (4 contraction lemmas) + FP64 | Requires complete expansion at $0^+$; fails for log-periodic `ACT.1d/1e` |
| **`ACT.2a–2g`** | Affine Lift, Gating Pullback (`P ↔ D`), Deep Bias-Free ReLU Ray Wall | Ch. 9 | `[PROVED]` `[FORMALIZED]` | `ActivationStructure.lean` (`silent_gate_iff`, `pos_homog_ray_blind`) | Homogeneity stops when biases or RMSNorm enter |
| **`ACT.3–4`** | Normalized Probe Gram $C_\phi$, 3-Pt Identities, `199×` Outlier Dominance, Small-Bias $\Theta(b)$, Radon/Hermite/Walsh | Ch. 10–11 | `[PROVED]` `[FORMALIZED]` `[NUMERICALLY CHECKED]` | `ActivationStructure.lean` (`three_point_identities`), Lab E | No globally dominant activation; requires pairing to data geometry |
| **`U.6`** | Fixed-Feature Spectral Speed, SwiGLU Binding Leap (`-6c_2 α`), Riccati Starvation, Unit-Norm Env Agreement, 4-Gate FWER | Ch. 12–14 | `[PROVED]` `[EMPIRICAL]` | `PARITY-DYN-02`, `SHORTCUT-CAP-03B`, `NEURAL-DISTILL-04` | Fidelity debt $\alpha_{\mathrm{eff}}^{-2}$; zero-variance shortcuts unidentifiable |
| **`Q.3 / Q.3b`** | Optimal $\mathrm{GL}_d$ Hankel Balancing ($H_d M_{\mathrm{bal}}$) & Latent Truncation ($\sum_{j>r}\sigma_j^2$) | Ch. 15, 20 | `[PROVED]` `[FORMALIZED]` | `OperatorQuotientV2.lean` | Continuous surrogate; verify discrete codebooks separately (`Q.DISC-A`) |
| **`Q.2 / Q.2b / Q.8`** | 2D Kronecker-GPTQ Schur Exactness, Compensation-Shadow Inversion, Balanced-GMD | Ch. 16 | `[PROVED]` `[FORMALIZED]` `[NUMERICALLY CHECKED]` | `OperatorQuotientV2.lean` (`1.26e-14` FP64) | Exact for local quadratic surrogate, not end-to-end model KL |
| **`Q.DISC-A`** | Gauge-Equivariant Discrete Projection (`iff C' = G C`) | Ch. 16 | `[PROVED]` `[COUNTEREXAMPLE]` | Exact 4-line proof + 1D counterexample $Q(0.8)/2 \neq Q(0.4)$ | Explains stock native GGML gauge failures vs. PyTorch |
| **`Q.2-PULLBACK / SINK`** | Downstream KL Pullback, Attention-Key Derivative, Trace-Normalized Stratum Weights ($\omega_g^* = L_g / \sum L_j$) | Ch. 17 | `[PROVED]` `[EMPIRICAL]` | Lab F + `Qwen3-4B` v2.1 `100K` `T` certification | `(0.65, 0.25, 0.10)` is an empirical surrogate, not universal optimum |
| **`Q.MARGIN / Q.KL-FLIP / Q.RD`** | Option-Margin Bound, Exact Argmax-Flip KL Threshold, Uniform Surrogate Regret (`+2ε`) | Ch. 17 | `[PROVED]` `[NUMERICALLY CHECKED]` | `audit_round3.py` (`0.00253` nats flip example) | Explains `IQ3_XXS` `-3.6 pp` failure & MILP `+9.16%` regression |
| **`L.1–L.5 / Q.10`** | Spherical Step, Disjoint-Memory Obstruction, $\chi_{\mathrm{key}}$, Coherent Perturbation $\mathcal{R}_T \in [0, T]$, 2D Stability | Ch. 18 | `[PROVED]` `[FORMALIZED]` `[EMPIRICAL]` | `RecurrentDepthTheorems.lean` (24 Lean 4.33 decls) | $\mathcal{R}_T > 1$ is the positive-resonance regime, not universal |
| **`S.1–S.6 / U.L1–U.L4`** | Observability Filtration, Frozen-KV Cut (`U.L2`), Paired Codebook 17-Wt Witness (`U.L3`), Finite Horizon $T^\star(\sigma)$ (`U.L4`) | Ch. 18, 20 | `[PROVED]` `[FORMALIZED]` `[EMPIRICAL]` | `RunStructure.lean` (18) + `UniversalLooper` (49 decls), Labs G–H | Stage 3 tested `M_9 down_proj`; Stage 2 reasoning remains `[OPEN]` |
| **`KV.U1-E / KV.U1`** | Exponential-Ratio Equality, Sharp TV Chord (`KV.U1a+`), Cubic `MOM.3` ($1/(36\sqrt{3})$), `PA-AM`, Coupled EB, 4-Axis Composition | Ch. 19–21 | `[PROVED]` `[FORMALIZED]` `[EMPIRICAL]` | `ActivationStructure.lean` + `MomentMatchedAttention.lean`, Lab I | Architectural seams apply for RoPE, GQA, QK-Norm, causal masks |
| **`KV.U2 / KV.U2-R`** | Metric Covering Floor, $K\log_2 A$ Passkey Floor, Rank-Limited Output Floor (`≥ n - r`), Calibration-Nullspace Minimax | Ch. 21 | `[PROVED]` `[FORMALIZED]` `[NUMERICALLY CHECKED]` | `ActivationStructure.lean` + Lab I (`0.8648` exact) | Natural-Context Low-Complexity Hypothesis remains `[OPEN / EMPIRICAL]` |

---

## 2. Lean 4.33 Machine-Verification Summary

All cited Lean 4.33 modules compiled with **`0` errors, `0` warnings, `0` `sorry`**, and strictly standard axioms (`[propext, Classical.choice, Quot.sound]`, or axiom-free where noted):
- `Vor.Gnomon.ActivationStructure` (`22` declarations): parity decoupling, origin visibility, flat dilation contraction, multiplicative gating pullback, deep bias-free ReLU ray blindness, 3-point exact identities, 4-axis KV error composition, support deletion, calibration-nullspace minimax, sharp TV chord, and `MOM.3` cubic peak.
- `Vor.Gnomon.RecurrentDepthTheorems` (`24` decls), `Vor.Gnomon.RunStructure` (`18` decls), and `Vor.Gnomon.UniversalLooper` (`49` decls across `LoopShortcut`, `LateWriteSidecar`, `PairedQuantization`, `ObservabilityHorizon`) = **`91` recurrent-depth declarations**.
- `Kernels.lean` (`17` decls), `Signs.lean` (`[18,13,3]_2`), `Recovery.lean` (`11` **axiom-free** decls), `Budget.lean`, `Price.lean`, `Superposition.lean` (`17` decls), `OperatorQuotientV2.lean`, `MomentMatchedAttention.lean`.

---

## 3. Honest Cross-Domain Seams Table

| Property | Continuous Neural Approximation | Fault-Tolerant Coding | Randomized Structured Agreement |
|---|---|---|---|
| **State geometry** | Real vector spaces | Finite alphabets | Structured families over a specified field/domain |
| **Typical discrepancy** | Euclidean, KL, task margin | Hamming distance | Agreement or proximity event |
| **Failure mechanism** | Amplification or distortion | Intersecting corruption balls | Lack of a common structured explanation |
| **Recovery guarantee** | Often approximate ($\varepsilon\|BA^\dagger\|_2$) | Exact ($d_T \ge 2t + s + 1$) | Probabilistic under explicit hypotheses |
| **What does NOT equate** | Singular values $\neq$ Hamming distance; KL $\neq$ decision margin; Hasse derivative $\neq$ Hessian; observable rank $\neq$ learned reasoning | — | — |
"""


def build_negative_results_md() -> str:
    return r"""# Negative Results, Failed Gates & Counterexamples
### *Why Every Disproven Hypothesis and Failed Preregistered Gate Belongs on Page One*

> **Badges:** `[COUNTEREXAMPLE]` · `[FAILED GATE]` · `[EMPIRICAL]`

Most machine-learning books hide failed experiments and inconvenient counterexamples. This registry places every major failure, disproven shortcut, and negative control discovered across our research directly in plain sight — because **knowing exactly where a clean theory breaks is what makes a book trustworthy in production.**

---

## 1. Failed Preregistered LLM & Benchmark Gates (`[FAILED GATE]`)

| # | Chapter | Experiment / Hypothesis | What Actually Happened (Exact Measurement) | Root Cause & Lesson |
|---:|---|---|---|---|
| **N1** | Ch. 17 | `Gnomon v2.1 IQ3_XXS` vs. Stock `L` (`Qwen3-4B`, `0` byte delta) | Won **`-25.10%` mean KL** (all 5 domains) & `-3.71%` `WT103` PPL, **yet LOST `-3.6 pp` on `MMLU-Pro`** (`30` wins vs `48` losses, two-sided sign test `p = 0.0535`, `-1.17` mean margin nats) — **Guardrail FAILED**. | `Q.KL-FLIP`: average token KL reduction does not guarantee preserving narrow 10-way discrete decision margins (`0.00253` nats suffices to flip a `0.52/0.45` argmax). |
| **N2** | Ch. 17 | `Gnomon-RD` MILP Reallocation vs. Uniform `Gnomon v2.1` (`Qwen3-4B`, `0` byte delta) & `27B` 3-Tier Reallocation | 4B MILP **increased `T` KL by `+9.16%`** (`0.45781 → 0.49972`, $I_{\mathrm{KL}} = -9.16\%$) and lost `-1.2 pp` `MMLU-Pro`; `RD_at_U_UD_IQ3_XXS` lost `-5.6 pp`; 27B 3-tier regressed validation KL **`+16.87%` / `+12.92%`**. | `Q.RD` ($L(\widehat a) \le \min L + 2\epsilon$) + `Q.JOINT`: an optimizer over noisy separable probes selects estimation noise and misses cross-tensor interactions. Better encoding beat reallocation! |
| **N3** | Ch. 16 | Pre-quantization gauges on Stock Native `llama.cpp` IQ (`Qwen3-4B`) | Norm folding **`+288.7%`**, Block Hadamard **`+1362.6%`**, Signed Paley **`+283.3%`**, SwiGLU perm **`+7.84%`** on `IQ2_XS` PPL (`+0.778 GB` untied confound on C–E; `F1` RMS eq neutral `+0.43%`). | `Q.DISC-A`: real-valued functional equivalence does NOT survive fixed discrete vector codebooks (`Q(2·0.4)/2 ≠ Q(0.4)`). Gauge utility is strictly conditional on the encoder! |
| **N4** | Ch. 16 | Continuous `PA-AM` SwiGLU `down_proj` repair + discrete `IQ2_XS` encoding (`Qwen3-4B`) | Degraded `V` KL from `0.35524 → 0.39048` once projected back onto 2-bit GGML superblocks. | Continuous ridge updates do not automatically survive final discrete projection. |
| **N5** | Ch. 18 | Stochastic 3-Bit Antithetic Loop Quantization (`Qwen3.8-27B`, `EXT-14A`) | Beat tied 3-bit (`-81.2%` NLL excess), **yet cost `4.58 bpw` packed and LOST `~4.5×` on KL to single-codebook `TIED_4bit_RTN` (`4.00 bpw`)**. | Iso-bit honesty! Stochastic rounding doubles per-step variance and 2-codebook metadata eats bits; motivated deterministic equal-storage `PQ4` instead. |
| **N6** | Ch. 18 | Stage 2 `Qwen3-4B` Looped Reasoning & Sidecar Ablation (`S_5` register swaps) | `G3` beat equal-param `B3` (`+5.86–11.33 pp`) and sidecar reopened causal cut (`0.0 → 0.496`), **yet NLL stalled at `≈ ln(5)` (active-set filtering), ablating sidecar did NOT hurt accuracy (`23.4%` vs `21.1%`), depth peaked at `T=2`, and `T=4` WT103 drifted `+0.149`**. | **Communication channel ≠ learned reasoning circuit!** Passing information across a causal cut does not prove the downstream predictor learned a multi-hop algorithm. |
| **N7** | Ch. 13 | Stage 2 v1 Register-Tracking Benchmark (`Qwen3-4B`) | Both `B3` and `G3` hit **`100.0%` ID & `100.0%` ShiftFmt** — then crashed to **`0.0%` on `ShiftDepth`**! | Generator bug caused `target_var` to inherit the first printed digit whenever `hops < n_vars`. Caught ONLY because of equal-param `B3` + `ShiftDepth` anti-shortcut gate! |
| **N8** | Ch. 14 | Raw `BF16` Factorial Causal-Cut Measurement (`Qwen3.8-27B`, `EXT-13`) | Raw `BF16` inflated sanity `Gate 3 = 1.34` and faked huge non-additive interaction `I = 1.34`; FP32 core slashed `Gate 3` **`~450×` (`M_9: 0.0030`) / `~890×` (`M_8: 0.0015`)** and `I → 8.3×10⁻⁶`. | `BF16` 1-ULP near unity (`~0.0078125`) + cuBLAS GEMM tiling overwhelmed a `~0.004` single-token suffix signal. |
| **N9** | Ch. 3 | Full Word-Position Recovery Under Shift (`TREC`, `Banking77`, `MNIST`) | Adding `"please"` crashed `TREC` **`424 → 222`** (bag `421 → 419`); `Banking77` lost **`-4.74 pp`** (`p = 1.85e-14`); `MNIST` 1px shift erased clean gain (`926 vs 925`). | Two-Fiber Sandwich (`E_N ⊆ E_M ⊆ E_T`): shrinking blindness while opening nuisance leakage strictly worsens shifted risk. |
| **N10** | Ch. 19 | Single-Anchor Moment-Matched Attention (`MMA`) on Deep Pretrained `GPT-2` | Degraded deep layers `L5` (`-105%` to `-3935%`) and `L10` (`-469%` to `-2899%`) relative to sparse baselines. | Confirmed `MMA.6` boundary: deep heads with large logit span $R_g \gg 8$ operate in the tropical needle regime, NOT the smooth Taylor regime! |
| **N11** | Ch. 18 | `PQ4_MARGINAL` (Paired 4-bit ignoring cross-pass `Q.10` coherence) | **Degraded KL** (`1.0165×` vs `TIED_RTN4` at $\alpha = 1.00$) while cross-pass `PQ4_Q10_ALT` improved KL (`0.9211×`). | Omitting cross-pass interference terms (`Q.JOINT`) causes paired tables to hurt instead of cancel. |

---

## 2. Mathematical Counterexamples & Obstructions (`[COUNTEREXAMPLE]`)

1. **Hartley Max-Fiber Breaks Supermodularity (Ch. 4):** On the 3-row universe $\{(0,0), (1,0), (0,1)\}$, $c_{\mathrm{disc}}(\{1,2\}) = \log_2 3 \approx 1.585 < 1 + 1 = 2$ (`200/200` violations on random 4-source schemas; Shannon $H_{\mathrm{Sh}}$ has `0/200`).
2. **Infinite Dilation Span $\not\Rightarrow$ DIP (`ACT.1d / 1e`, Ch. 8):** $f(s) = |s|^{1.3}\exp(\cos(2\pi\log_2|s|))$ is continuous with infinite dilation span yet satisfies $f(2s) = 2^{1.3}f(s)$ (`1.60e-15` exact collision); $f_2 + f_3$ has zero pairwise scale symmetries yet obeys a 4-radius collision (`1.52e-15`). No finite smoothness $C^K(\mathbb{R})$ rules this out (`ACT.1l`).
3. **Deep Bias-Free ReLU Ray Wall (`ACT.2f`, Ch. 9):** At arbitrary width and depth (verified 5 layers, `0.0` output), bias-free ReLU is permanently blind to $(+2\text{ at }v,\; -1\text{ at }2v)$.
4. **Small-Bias Grid Collapse (`ACT.3h`, Ch. 10):** Adding positive bias $b > 0$ makes continuous ReLU full-rank `7`, yet on any finite weight grid of step $\Delta$, $0 < b \le \Delta$ suffers exact rank collapse `7 → 5`.
5. **1D Discrete Gauge Counterexample (`Q.DISC-A`, Ch. 16):** On $\mathcal{C} = \{-1, 0, 1\}$, $Q(0.4) = 0$ whereas $Q(2 \cdot 0.4)/2 = 0.5 \neq 0$.
6. **Mod-2 Ordinary Calculus Collapse (`CODE.U3-A`, Ch. 5):** Over $\mathbb{F}_2$, $f(X) = X^2$ has ordinary derivative $f'(X) = 2X \equiv 0$, yet Hasse coefficient $D^{[2]}f = 1$.
7. **Orthogonal-Needle Unbreakable KV Wall (`KV.U2-R`, Ch. 21):** Compressing $K = 32$ orthogonal passkeys at logit scale $s = 10$ into $b = 8$ slots hits an unbreakable RMS error floor of **`0.8648`** (`1e-12` precision).
"""


def build_evidence_md_and_json() -> tuple[str, dict]:
    manifest = {
        "edition": "2.0-public",
        "organization": "LocalSymmetry / Gnomon Research Series",
        "note": "Reported preregistered results from the companion research archive. Once inspected (e.g., Qwen3-4B 100K T split), splits become historical certification suites; new iterations require fresh untouched confirmation splits.",
        "claims": [
            {
                "claim_id": "Q-SINK-IQ2XXS-001",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ2_XXS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ2_XXS (same 32K 5-domain C)",
                "candidate_bytes": 1240664064,
                "comparator_bytes": 1240664064,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 37.962,
                "kl_ci95_pct": [33.033, 42.91],
                "cvar95_improvement_pct": 26.543,
                "wt103_ppl_rel_pct": -20.546,
                "mmlu_pro_dacc_pp": 4.4,
                "mmlu_pro_wins_losses": [43, 21],
                "mmlu_pro_mean_margin_delta_nats": 7.17602,
                "tg128_ratio": 1.0014,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-IQ2XS-002",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ2_XS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ2_XS",
                "candidate_bytes": 1348143104,
                "comparator_bytes": 1348143104,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 24.998,
                "kl_ci95_pct": [23.375, 26.669],
                "cvar95_improvement_pct": 12.614,
                "wt103_ppl_rel_pct": -6.9,
                "mmlu_pro_dacc_pp": 6.6,
                "mmlu_pro_wins_losses": [49, 16],
                "mmlu_pro_mean_margin_delta_nats": 5.30293,
                "tg128_ratio": 1.001,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-Q4KM-003",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-Q4_K_M (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_Q4_K_M",
                "candidate_bytes": 2491323904,
                "comparator_bytes": 2491323904,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 21.467,
                "kl_ci95_pct": [19.001, 23.854],
                "cvar95_improvement_pct": 18.323,
                "wt103_ppl_rel_pct": -4.004,
                "mmlu_pro_dacc_pp": 3.8,
                "mmlu_pro_wins_losses": [25, 6],
                "mmlu_pro_mean_margin_delta_nats": 0.75056,
                "tg128_ratio": 0.9904,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "Q-SINK-IQ3XXS-004-FAIL",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-IQ3_XXS (encE Woodbury r=32)",
                "comparator": "Stock llama.cpp L_IQ3_XXS",
                "candidate_bytes": 1664231424,
                "comparator_bytes": 1664231424,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": 25.104,
                "kl_ci95_pct": [23.611, 26.608],
                "cvar95_improvement_pct": 19.652,
                "wt103_ppl_rel_pct": -3.71,
                "mmlu_pro_dacc_pp": -3.6,
                "mmlu_pro_wins_losses": [30, 48],
                "mmlu_pro_sign_test_two_sided_p": 0.05354,
                "mmlu_pro_mean_margin_delta_nats": -1.16957,
                "guardrails_pass": False,
                "status": "PREREGISTERED / FAILED GATE (MMLU-Pro guardrail)",
            },
            {
                "claim_id": "Q-RD-MILP-005-FAIL",
                "chapter": 17,
                "model": "Qwen/Qwen3-4B",
                "candidate": "Gnomon-v2.1-RD MILP at L_IQ2_XS bytes",
                "comparator": "Uniform Gnomon-v2.1-IQ2_XS",
                "candidate_bytes": 1348143104,
                "comparator_bytes": 1348143104,
                "delta_bytes": 0,
                "split": "T (100,000 scored positions, 5 domains)",
                "kl_improvement_pct": -9.155,
                "kl_ci95_pct": [-10.69, -7.615],
                "mmlu_pro_dacc_pp": -1.2,
                "guardrails_pass": False,
                "status": "PREREGISTERED / FAILED GATE (Uniform encoder beat MILP)",
            },
            {
                "claim_id": "LOOP-PQ4-27B-006",
                "chapter": 18,
                "model": "Qwen/Qwen3.8-27B (M_9 down_proj, 356.5M weights)",
                "candidate": "PQ4_Q10_ALT (equal-storage paired 4-bit)",
                "comparator": "TIED_RTN4 & TIED_FIT16",
                "candidate_bytes": 183828768,
                "comparator_bytes": 183828768,
                "delta_bytes": 0,
                "kraft_4bpw_pages_passed": "64/64 (100.0%, 0.0 roundtrip err)",
                "split": "24 unseen WT103 512-token blocks [100, 124)",
                "alpha_030_kl_ratio_vs_rtn4": 0.9249,
                "alpha_100_kl_ratio_vs_rtn4": 0.9211,
                "alpha_100_nll_delta_vs_fit16": -0.00688,
                "alpha_100_wins_vs_fit16": "19/24 (Wilcoxon p=0.00175; 1-sided sign test p=0.00331)",
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS at alpha=1.00 (Gates 3.1-3.2 PASS at alpha=0.30)",
            },
            {
                "claim_id": "KV-EB-VFREEZE-007",
                "chapter": 20,
                "model": "Qwen/Qwen3-4B (32Q:8KV GQA + QK-Norm)",
                "candidate": "eb_coupled_del_vfreeze (+1.56% per-head beta)",
                "comparator": "PA-AM & TopK",
                "split": "WikiText-103/test (24 blocks) & NYU QuALITY (179 MCQs)",
                "wt103_4x_ppl": 11.3444,
                "wt103_8x_ppl": 11.5235,
                "wt103_16x_ppl": 12.0751,
                "wins_vs_pa_am_4x_8x_16x": ["23/24 (p=2.38e-7)", "24/24 (p=1.19e-7)", "21/24 (p=1.67e-6)"],
                "quality_10x_prefill_acc_pct": 59.22,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS",
            },
            {
                "claim_id": "KV-HYBRID-CUT-008",
                "chapter": 20,
                "model": "Qwen/Qwen3.8-27B (3:1 GatedDeltaNet:FullAttn, FP32 core)",
                "candidate": "3-Way Factorial Causal Cut (D, C, K) at cut=24",
                "split": "24 unseen WT103 blocks [60, 84)",
                "M9_live_D_K_C": [0.839, 0.161, 0.000],
                "M8_live_D_K_C": [0.783, 0.215, 0.001],
                "M9_frozen_kv_t2_D_K_C": [0.9999, 0.0000, 0.0001],
                "frozen_kv_T3_ppl_cost_nats": 0.00247,
                "guardrails_pass": True,
                "status": "PREREGISTERED / PASS (Gate 3 FP32 max=0.0030)",
            },
        ],
    }

    md = r"""# Preregistered Empirical Evidence Ledger
### *Exact Byte Budgets, Splits, Paired Statistical Tests, and Guardrail Verdicts*

> **Badges:** `[PREREGISTERED]` · `[EMPIRICAL]` · `[FAILED GATE]`

Every major empirical claim in *Hidden Information* maps directly to the structured manifest below (also downloadable as machine-readable [`evidence.json`](evidence.json)).

---

## 1. Native GGUF Quantization (`Qwen/Qwen3-4B`, Untouched 100K 5-Domain `T` + `MMLU-Pro-500`)

*All `Stock L` comparisons occupy exact identical serialized active bytes (`0` byte delta) calibrated on the exact same `32,768`-token 5-domain stream `C`. All `Unsloth U` comparisons are strictly smaller in serialized bytes.*

| Claim ID | Format | Comparator | Byte Delta | Mean KL Impr. $I_{\mathrm{KL}}$ (95% CI) | `CVaR95` Impr. | `WT103` PPL | `MMLU-Pro` ($\Delta\text{acc}$, Wins–Losses, $\Delta\bar m$) | Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Q-SINK-IQ2XXS-001` | `IQ2_XXS` | Stock `L` (`1.241 GB`) | `0 B` | **`+37.96%`** `[33.0, 42.9]` | `+26.54%` | `-20.55%` | `+4.4 pp` (`43–21`, `+7.18 nats`) | **PASS** |
| `Q-SINK-IQ2XS-002` | `IQ2_XS` | Stock `L` (`1.348 GB`) | `0 B` | **`+25.00%`** `[23.4, 26.7]` | `+12.61%` | `-6.90%` | `+6.6 pp` (`49–16`, `+5.30 nats`) | **PASS** |
| `Q-SINK-Q4KM-003` | `Q4_K_M` | Stock `L` (`2.491 GB`) | `0 B` | **`+21.47%`** `[19.0, 23.9]` | `+18.32%` | `-4.00%` | `+3.8 pp` (`25–6`, `+0.75 nats`) | **PASS** |
| `Q-SINK-IQ3XXS-004` | `IQ3_XXS` | Stock `L` (`1.664 GB`) | `0 B` | **`+25.10%`** `[23.6, 26.6]` | `+19.65%` | `-3.71%` | **`-3.6 pp`** (`30–48`, $p=0.0535$, `-1.17`) | **FAIL** |
| `Q-RD-MILP-005` | `RD MILP` | Uniform `v2.1 IQ2_XS` | `0 B` | **`-9.16%`** `[-10.7, -7.6]` | `-5.88%` | `-5.09%` | `-1.2 pp` (`41–47`, `-4.15 nats`) | **FAIL** |
| `Q-SINK-U-IQ2XXS` | `IQ2_XXS` | Unsloth `UD_IQ2_XXS` | `-8.7 MB` | **`+40.11%`** `[34.8, 45.3]` | `+29.78%` | `-25.92%` | `+3.2 pp` (`55–39`, `+10.73 nats`) | **PASS** |
| `Q-SINK-U-IQ3XXS` | `IQ3_XXS` | Unsloth `UD_IQ3_XXS` | `-4.2 MB` | **`+30.83%`** `[29.5, 32.2]` | `+25.78%` | `-8.96%` | `+1.2 pp` (`29–23`, `+0.71 nats`) | **PASS** |
| `Q-SINK-U-Q4KM` | `Q4_K_M` | Unsloth `UD_Q4_K_XL` | `-49.1 MB` | **`+16.01%`** `[13.3, 18.7]` | `+15.54%` | `-1.83%` | `+1.0 pp` (`18–13`, `+0.52 nats`) | **PASS** |

---

## 2. Looped Transformer Equal-Storage Paired 4-Bit Showdown (`Qwen/Qwen3.8-27B`, `M_9 down_proj`)

*Exact serialized storage across all 7 arms: `183,828,768` bytes (`4.12501 bpw` Track A; `64/64` literal `4.000 bpw` Kraft pages verified with `0.0` roundtrip error). Evaluated on `24` completely unseen 512-token `WT103` blocks `[100, 124)`.*

| Arm (`183,828,768 B` Exact) | Regime $\alpha = 0.30$ KL (Ratio vs `RTN4`) | Regime $\alpha = 1.00$ KL (Ratio vs `RTN4`) | Regime $\alpha = 1.00$ Held-Out NLL ($\Delta$ vs `RTN4`) |
|---|---:|---:|---:|
| `TIED_GPTQ4` | `0.002915` (`1.0441×`) | `0.016159` (`1.0350×`) | `2.842900` (`+0.00139`) |
| `PQ4_MARGINAL` (no `Q.10`) | `0.002801` (`1.0031×`) | `0.015871` (`1.0165×`) | `2.830273` (`-0.01124`) |
| `TIED_RTN4` (baseline) | `0.002792` (`1.0000×`) | `0.015612` (`1.0000×`) | `2.841512` (`0.00000`) |
| `TIED_FIT16` ($v = 0$ exact) | `0.002623` (`0.9394×`) | `0.014727` (`0.9433×`) | `2.841495` (`-0.00002`, `p=0.417`) |
| **`PQ4_Q10_ALT`** | **`0.002582` (`0.9249×`, `p=0.00295`)** | **`0.014381` (`0.9211×`, `p=0.00972`)** | **`2.834613` (`-0.00690`, `p=0.0212`)** |

*Pure $v \neq 0$ isolation (`PQ4_Q10_ALT` vs. `TIED_FIT16` at $\alpha = 1.00$):* `-3.67%` core-exit MSE $E_H$, `-2.35%` KL, `-0.00688` NLL (`19/24` blocks, Wilcoxon `p = 0.00175`; one-sided exact binomial sign test `p = 0.00331`).

---

## 3. KV-Cache Compaction & Hybrid Causal Cuts (`Qwen3-4B` & `Qwen3.8-27B`)

| Claim ID | Model & Task | Key Verified Numbers | Paired Significance |
|---|---|---|---|
| `KV-EB-VFREEZE-007` | `Qwen3-4B` `WikiText-103/test` (`4× / 8× / 16×`) | PPL **`11.34 / 11.52 / 12.08`** vs `PA-AM` `12.10/12.61/13.06` & `TopK` `11.76/12.28/12.91` | Beats `PA-AM` `23/24`, `24/24`, `21/24` ($p \le 1.67\times 10^{-6}$) |
| `KV-QUALITY-007b` | `Qwen3-4B` NYU `QuALITY` (`179` MCQs, `10×` prefill) | MIT AM `35.20%` → `PA-AM` `57.54%` → **`eb_coupled_del_vfreeze` `59.22%`** (Full KV `67.60%`) | `PA-AM` vs MIT AM $+22.34$ pp ($p = 4.71\times 10^{-6}$) |
| `KV-HYBRID-CUT-008` | `Qwen3.8-27B` `3:1` Hybrid Causal Cut (`cut=24`, FP32 core) | Live `M_9`: **`83.9% D / 16.1% K`** (`M_8`: `78.3% D / 21.5% K`); Frozen `t=2` KV: **`99.99% D / 0.00% K`** at `+0.00247` nats (`+0.25%` PPL) | `D > K` `20/24` (`M_9`), `22/24` (`M_8`); `Gate 3 ≤ 0.0030` |

*Download raw structured manifest:* [`evidence.json`](evidence.json).
"""
    return md, manifest


# ---------------------------------------------------------------------------
# Page Shell (Molnar + Tufte + Nielsen GitBook UX)
# ---------------------------------------------------------------------------

def build_sidebar_html(chapters: list[dict], active_slug: str) -> str:
    by_part: dict[str, list[dict]] = {}
    for ch in chapters:
        by_part.setdefault(ch["part_num"], []).append(ch)

    parts_html = []
    home_cls = "nav-link active" if active_slug == "index.html" else "nav-link"
    parts_html.append(f'<a class="{home_cls}" href="index.html"><strong>Preface &amp; Reading Tracks</strong></a>')

    for pnum, ptitle, _ in PART_FILES:
        items = []
        for ch in by_part[pnum]:
            cls = "nav-link active" if ch["slug"] == active_slug else "nav-link"
            items.append(
                f'<li><a class="{cls}" href="{ch["slug"]}">'
                f'<span class="ch-num">{ch["num"]}.</span> {html.escape(ch["title"])}</a></li>'
            )
        parts_html.append(
            f'<div class="nav-part">'
            f'<div class="nav-part-title">{html.escape(pnum)} · {html.escape(ptitle)}</div>'
            f'<ul>{"".join(items)}</ul></div>'
        )

    hubs = [
        ("appendix.html", "Appendix · Toolkit & Glossary"),
        ("theorems.html", "Formal Theorem & Lean Index"),
        ("negative-results.html", "Negative Results & Failed Gates"),
        ("evidence.html", "Empirical Evidence Ledger"),
    ]
    hub_lis = []
    for slug, lbl in hubs:
        cls = "nav-link active" if slug == active_slug else "nav-link"
        hub_lis.append(f'<li><a class="{cls}" href="{slug}">{html.escape(lbl)}</a></li>')
    parts_html.append(f'<div class="nav-part"><div class="nav-part-title">Reference Hubs</div><ul>{"".join(hub_lis)}</ul></div>')
    return "\n".join(parts_html)


def render_page(
    *,
    title: str,
    meta_desc: str,
    active_slug: str,
    chapters: list[dict],
    body_html: str,
    prev_link: tuple[str, str] | None = None,
    next_link: tuple[str, str] | None = None,
    kicker: str = "",
    read_min: int | None = None,
) -> str:
    sidebar = build_sidebar_html(chapters, active_slug)
    prev_html = (
        f'<a class="pager-card prev" href="{prev_link[0]}"><span class="pager-dir">← Previous</span>'
        f'<span class="pager-title">{html.escape(prev_link[1])}</span></a>'
        if prev_link else "<div></div>"
    )
    next_html = (
        f'<a class="pager-card next" href="{next_link[0]}"><span class="pager-dir">Next →</span>'
        f'<span class="pager-title">{html.escape(next_link[1])}</span></a>'
        if next_link else "<div></div>"
    )
    kicker_html = f'<div class="page-kicker">{html.escape(kicker)}</div>' if kicker else ""
    read_html = f'<div class="read-meta">Estimated reading time: ~{read_min} min · Second Edition (Public Release)</div>' if read_min else ""

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light" data-font="sans">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} — Hidden Information</title>
  <meta name="description" content="{html.escape(meta_desc)}">
  <link rel="stylesheet" href="assets/style.css">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script defer src="assets/book.js"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="icon-btn" id="menu-toggle" aria-label="Toggle table of contents">☰</button>
      <a class="brand" href="index.html"><strong>Hidden Information</strong> <span class="brand-ed">2nd Ed.</span></a>
    </div>
    <div class="topbar-right">
      <div class="search-box">
        <input type="search" id="search-input" placeholder="Search chapters… (press /)" aria-label="Search book">
        <div id="search-results" class="search-results" hidden></div>
      </div>
      <button type="button" class="icon-btn" id="font-toggle" title="Toggle serif / sans typography">Aa</button>
      <button type="button" class="icon-btn" id="theme-toggle" title="Toggle light / dark theme">◐</button>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar" id="sidebar" aria-label="Table of Contents">
      <div class="sidebar-inner">
        {sidebar}
      </div>
    </aside>

    <main class="content">
      <article class="prose">
        {kicker_html}
        {read_html}
        {body_html}
      </article>
      <nav class="pager" aria-label="Chapter navigation">
        {prev_html}
        {next_html}
      </nav>
      <footer class="site-footer">
        <div><strong>Hidden Information</strong> · LocalSymmetry / Gnomon Research Series (Second Edition, Dec 2026)</div>
        <div><a href="theorems.html">Theorem Index</a> · <a href="negative-results.html">Negative Results</a> · <a href="evidence.html">Evidence Ledger</a> · <a href="appendix.html">Appendix</a></div>
      </footer>
    </main>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CSS & JS Assets (Tufte editorial calm + Molnar GitBook ergonomics)
# ---------------------------------------------------------------------------

STYLE_CSS = """/* Hidden Information — Editorial Open-Web Textbook Stylesheet (Tufte + Molnar aesthetic) */
:root {
  --bg: #fcfbf8;
  --surface: #ffffff;
  --fig-bg: #f6f4ee;
  --sidebar-bg: #f5f3ec;
  --ink: #1b2028;
  --muted: #5b6472;
  --border: #e3dfd6;
  --accent: #24487a;
  --accent-soft: #eef4fb;
  --code-bg: #f3f1eb;
  --warn-bg: #fff7ed;
  --warn-border: #d55e00;
  --ok-bg: #edf8f3;
  --ok-border: #009e73;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-serif: Georgia, Cambria, "Times New Roman", Times, serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

[data-theme="dark"] {
  --bg: #11151b;
  --surface: #171c24;
  --fig-bg: #1c222c;
  --sidebar-bg: #141920;
  --ink: #e7ebf2;
  --muted: #98a3b3;
  --border: #2a3240;
  --accent: #6ea8fe;
  --accent-soft: #1b2738;
  --code-bg: #1b212b;
  --warn-bg: #2a1d14;
  --warn-border: #f08a4b;
  --ok-bg: #122821;
  --ok-border: #34c399;
}

[data-font="serif"] body { font-family: var(--font-serif); }

* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 16.5px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}

/* Top bar */
.topbar {
  position: sticky; top: 0; z-index: 50;
  height: 56px; padding: 0 18px;
  display: flex; align-items: center; justify-content: space-between;
  background: var(--surface); border-bottom: 1px solid var(--border);
}
.topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; }
.brand { text-decoration: none; color: var(--ink); font-size: 16px; letter-spacing: -0.01em; }
.brand-ed { font-size: 11px; font-weight: 700; color: var(--accent); background: var(--accent-soft); padding: 2px 7px; border-radius: 999px; margin-left: 4px; }
.icon-btn {
  background: transparent; color: var(--ink); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 10px; font-size: 14px; cursor: pointer;
}
.icon-btn:hover { background: var(--accent-soft); border-color: var(--accent); }

/* Search */
.search-box { position: relative; }
#search-input {
  width: 230px; padding: 6px 11px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--bg); color: var(--ink);
  font-size: 13.5px;
}
#search-input:focus { outline: 2px solid var(--accent); border-color: transparent; }
.search-results {
  position: absolute; right: 0; top: 38px; width: 380px; max-height: 420px; overflow-y: auto;
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  box-shadow: 0 10px 28px rgba(0,0,0,0.14); padding: 6px; z-index: 100;
}
.search-item {
  display: block; padding: 8px 10px; border-radius: 6px; text-decoration: none; color: var(--ink);
  border-bottom: 1px solid var(--border);
}
.search-item:last-child { border-bottom: none; }
.search-item:hover { background: var(--accent-soft); }
.search-item-title { font-weight: 700; font-size: 13.5px; color: var(--accent); }
.search-item-snip { font-size: 12px; color: var(--muted); margin-top: 2px; }

/* Layout */
.layout { display: flex; min-height: calc(100vh - 56px); }
.sidebar {
  width: 300px; flex-shrink: 0; background: var(--sidebar-bg);
  border-right: 1px solid var(--border);
  position: sticky; top: 56px; height: calc(100vh - 56px); overflow-y: auto;
  transition: margin-left 0.2s ease;
}
.sidebar.collapsed { margin-left: -300px; }
.sidebar-inner { padding: 16px 14px 40px; }
.nav-part { margin-top: 16px; }
.nav-part-title {
  font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--muted); padding: 0 8px 6px;
}
.sidebar ul { list-style: none; margin: 0; padding: 0; }
.nav-link {
  display: block; padding: 5px 8px; border-radius: 6px; text-decoration: none;
  color: var(--ink); font-size: 13.5px; line-height: 1.4;
}
.nav-link:hover { background: var(--accent-soft); }
.nav-link.active { background: var(--accent); color: #ffffff; font-weight: 600; }
.nav-link.active .ch-num { color: #dbeafe; }
.ch-num { color: var(--muted); font-variant-numeric: tabular-nums; margin-right: 3px; }

/* Main Content */
.content { flex: 1; min-width: 0; padding: 34px 28px 64px; }
.prose { max-width: 72ch; margin: 0 auto; }
.page-kicker { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 4px; }
.read-meta { font-size: 13px; color: var(--muted); margin-bottom: 18px; }

h1 { font-size: 2.05rem; line-height: 1.2; margin: 0 0 8px; letter-spacing: -0.02em; }
h2 { font-size: 1.45rem; line-height: 1.28; margin: 2.1rem 0 0.7rem; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
h3 { font-size: 1.15rem; line-height: 1.35; margin: 1.5rem 0 0.5rem; color: var(--muted); font-weight: 600; }
h4 { font-size: 1.05rem; margin: 1.35rem 0 0.45rem; color: var(--ink); }
h5 { font-size: 0.96rem; margin: 1.1rem 0 0.35rem; color: var(--accent); }
a { color: var(--accent); }
hr { border: none; border-top: 1px solid var(--border); margin: 2rem 0; }

/* Evidence badges */
.badge-bar { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0 18px; }
.badge {
  display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.04em;
  padding: 3px 9px; border-radius: 999px; border: 1px solid transparent;
}
.badge-proved { background: #e8f3fa; color: #005b8f; border-color: #b7daf0; }
.badge-formal { background: #e6f6f0; color: #006b4e; border-color: #a9e2cd; }
.badge-num    { background: #ecfeff; color: #0e7490; border-color: #a5f3fc; }
.badge-prereg { background: #eef2ff; color: #3730a3; border-color: #c7d2fe; }
.badge-emp    { background: #f5f3ff; color: #6d28d9; border-color: #ddd6fe; }
.badge-ce     { background: #fffbeb; color: #b45309; border-color: #fde68a; }
.badge-fail   { background: #fff1ed; color: #c2410c; border-color: #fdba74; }
.badge-open   { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }
[data-theme="dark"] .badge { filter: brightness(0.92); }

/* Callout cards */
.tldr-card {
  background: var(--accent-soft); border-left: 4px solid var(--accent);
  border-radius: 0 8px 8px 0; padding: 14px 18px; margin: 18px 0 24px;
}
.card-kicker { font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 6px; }
.tldr-card ul { margin: 6px 0 0; padding-left: 18px; }
.tldr-card li { margin-bottom: 4px; font-size: 15px; }

.theorem-box {
  background: var(--surface); border: 1px solid var(--border); border-left: 4px solid #009e73;
  border-radius: 8px; padding: 14px 18px; margin: 18px 0;
  box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}
.sidebar-note {
  background: var(--warn-bg); border-left: 4px solid var(--warn-border);
  border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 18px 0; font-size: 15px;
}
.callout {
  margin: 18px 0; padding: 12px 16px; border-left: 3px solid var(--muted);
  background: var(--fig-bg); border-radius: 0 6px 6px 0;
}

/* Proof drawers */
.proof-drawer {
  margin: 18px 0; border: 1px solid var(--border); border-radius: 8px; background: var(--surface);
}
.proof-drawer summary {
  padding: 11px 16px; cursor: pointer; font-weight: 700; font-size: 14.5px; color: var(--accent);
  list-style: none;
}
.proof-drawer summary::before { content: "▸ "; display: inline-block; margin-right: 4px; }
.proof-drawer[open] summary::before { content: "▾ "; }
.proof-body { padding: 4px 18px 16px; border-top: 1px solid var(--border); font-size: 15px; }

/* Figures */
.book-figure { margin: 24px 0; padding: 0; }
.svg-wrap { overflow-x: auto; border-radius: 10px; }
.svg-wrap svg { display: block; width: 100%; height: auto; max-width: 860px; margin: 0 auto; }
.book-figure figcaption {
  margin-top: 8px; font-size: 13.5px; color: var(--muted); line-height: 1.5; text-align: center;
}

/* Tables */
.table-wrap { overflow-x: auto; margin: 18px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; background: var(--surface); }
th, td { padding: 9px 11px; border-bottom: 1px solid var(--border); vertical-align: top; }
thead th { background: var(--fig-bg); font-weight: 700; border-bottom: 2px solid var(--border); }
tbody tr:hover { background: var(--accent-soft); }

/* Code blocks */
.code-wrap { margin: 18px 0; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--code-bg); }
.code-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 6px 12px; background: var(--fig-bg); border-bottom: 1px solid var(--border);
  font-size: 12px; color: var(--muted); font-weight: 600;
}
.copy-btn {
  background: var(--surface); color: var(--ink); border: 1px solid var(--border);
  border-radius: 5px; padding: 2px 9px; font-size: 11.5px; cursor: pointer;
}
.copy-btn:hover { border-color: var(--accent); color: var(--accent); }
pre { margin: 0; padding: 14px 16px; overflow-x: auto; font-family: var(--font-mono); font-size: 13.5px; line-height: 1.5; }
code { font-family: var(--font-mono); font-size: 0.89em; background: var(--code-bg); padding: 1px 5px; border-radius: 4px; }
pre code { background: transparent; padding: 0; font-size: inherit; }

/* Math */
.math-block { overflow-x: auto; padding: 8px 0; text-align: center; }

/* Track cards on index */
.track-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin: 18px 0 26px; }
.track-card {
  display: block; text-decoration: none; color: var(--ink);
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 15px 16px; transition: border-color 0.15s, transform 0.15s;
}
.track-card:hover { border-color: var(--accent); transform: translateY(-2px); }
.track-tag { font-size: 11px; font-weight: 800; text-transform: uppercase; color: var(--accent); letter-spacing: 0.05em; }
.track-card h4 { margin: 5px 0 6px; font-size: 15.5px; }
.track-card p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.45; }

/* Pager & Footer */
.pager {
  max-width: 72ch; margin: 44px auto 0; padding-top: 22px; border-top: 1px solid var(--border);
  display: grid; grid-template-columns: 1fr 1fr; gap: 14px;
}
.pager-card {
  display: flex; flex-direction: column; padding: 12px 15px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--surface); text-decoration: none; color: var(--ink);
}
.pager-card:hover { border-color: var(--accent); background: var(--accent-soft); }
.pager-card.next { text-align: right; }
.pager-dir { font-size: 11.5px; color: var(--muted); font-weight: 700; text-transform: uppercase; }
.pager-title { font-size: 14.5px; font-weight: 700; color: var(--accent); margin-top: 2px; }

.site-footer {
  max-width: 72ch; margin: 36px auto 0; padding-top: 16px; border-top: 1px solid var(--border);
  font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
}

@media (max-width: 920px) {
  .sidebar { position: fixed; left: 0; top: 56px; z-index: 45; margin-left: -300px; box-shadow: 4px 0 20px rgba(0,0,0,0.18); }
  .sidebar.open { margin-left: 0; }
  .sidebar.collapsed { margin-left: -300px; }
  #search-input { width: 150px; }
  .search-results { width: 300px; }
  .content { padding: 22px 16px 48px; }
  .pager { grid-template-columns: 1fr; }
}

@media print {
  .topbar, .sidebar, .pager, .copy-btn { display: none !important; }
  .content { padding: 0; }
  .prose { max-width: 100%; }
  .proof-drawer { break-inside: avoid; }
}
"""

BOOK_JS = """// Hidden Information — Static Book UX (KaTeX, Theme/Font, Sidebar, Client Search, Copy Code)
(function () {
  const htmlEl = document.documentElement;
  const savedTheme = localStorage.getItem("hi-theme");
  const savedFont = localStorage.getItem("hi-font");
  if (savedTheme) htmlEl.setAttribute("data-theme", savedTheme);
  if (savedFont) htmlEl.setAttribute("data-font", savedFont);

  document.addEventListener("DOMContentLoaded", function () {
    // 1. Render KaTeX safely
    if (typeof renderMathInElement === "function") {
      renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false,
        strict: false
      });
    }

    // 2. Theme & Font toggles
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        htmlEl.setAttribute("data-theme", nxt);
        localStorage.setItem("hi-theme", nxt);
      });
    }
    const fontBtn = document.getElementById("font-toggle");
    if (fontBtn) {
      fontBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-font") === "serif" ? "sans" : "serif";
        htmlEl.setAttribute("data-font", nxt);
        localStorage.setItem("hi-font", nxt);
      });
    }

    // 3. Sidebar toggle
    const menuBtn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", function () {
        if (window.innerWidth <= 920) {
          sidebar.classList.toggle("open");
        } else {
          sidebar.classList.toggle("collapsed");
        }
      });
    }

    // 4. Instant client-side search
    const searchInput = document.getElementById("search-input");
    const searchBox = document.getElementById("search-results");
    let indexCache = null;

    async function loadIndex() {
      if (indexCache) return indexCache;
      try {
        const resp = await fetch("search-index.json");
        indexCache = await resp.json();
      } catch (e) {
        indexCache = [];
      }
      return indexCache;
    }

    if (searchInput && searchBox) {
      searchInput.addEventListener("input", async function () {
        const q = searchInput.value.trim().toLowerCase();
        if (q.length < 2) {
          searchBox.hidden = true;
          searchBox.innerHTML = "";
          return;
        }
        const docs = await loadIndex();
        const terms = q.split(/\\s+/).filter(Boolean);
        const hits = [];
        for (const d of docs) {
          const hay = (d.title + " " + d.subtitle + " " + d.text).toLowerCase();
          if (terms.every(t => hay.includes(t))) {
            const pos = d.text.toLowerCase().indexOf(terms[0]);
            const start = Math.max(0, pos - 45);
            const snip = (start > 0 ? "…" : "") + d.text.slice(start, start + 130) + "…";
            hits.push({ d, snip });
          }
        }
        if (hits.length === 0) {
          searchBox.innerHTML = '<div class="search-item"><span class="search-item-snip">No matching sections found.</span></div>';
        } else {
          searchBox.innerHTML = hits.slice(0, 10).map(h =>
            `<a class="search-item" href="${h.d.slug}"><div class="search-item-title">${h.d.title}</div><div class="search-item-snip">${h.snip}</div></a>`
          ).join("");
        }
        searchBox.hidden = false;
      });

      document.addEventListener("click", function (ev) {
        if (!searchBox.contains(ev.target) && ev.target !== searchInput) {
          searchBox.hidden = true;
        }
      });

      document.addEventListener("keydown", function (ev) {
        if (ev.key === "/" && document.activeElement !== searchInput && document.activeElement.tagName !== "INPUT") {
          ev.preventDefault();
          searchInput.focus();
        } else if (ev.key === "Escape") {
          searchBox.hidden = true;
          searchInput.blur();
        }
      });
    }
  });

  window.copyCode = function (btn) {
    const code = btn.closest(".code-wrap").querySelector("code").innerText;
    navigator.clipboard.writeText(code).then(function () {
      const old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function () { btn.innerText = old; }, 1400);
    });
  };
})();
"""

BIBTEX = """@book{localsymmetry2026hiddeninfo,
  title     = {Hidden Information: What Data, Neural Networks, and Transformers Can See -- and What They Cannot},
  author    = {{LocalSymmetry / Gnomon Research Series}},
  edition   = {2nd (Public Open-Web Edition)},
  year      = {2026},
  month     = {December},
  url       = {https://localsymmetry.github.io/hidden-information-book/}
}"""

CITATION_CFF = """cff-version: 1.2.0
message: "If you cite this open-web book or its accompanying laboratories, please use the metadata below."
title: "Hidden Information: What Data, Neural Networks, and Transformers Can See — and What They Cannot"
authors:
  - name: "LocalSymmetry / Gnomon Research Series"
version: "2.0.0"
date-released: "2026-12-19"
url: "https://localsymmetry.github.io/hidden-information-book/"
keywords:
  - hidden information
  - neural network activations
  - quantization
  - attention sinks
  - looped transformers
  - kv cache compression
  - data modeling
"""

DEPLOY_README = """# Deploying *Hidden Information* to GitHub Pages (`github.io`)

This `site/` directory is a **100% static, zero-build-step** GitHub Pages release (`.nojekyll`, HTML5, CSS3, vanilla JS, KaTeX, inline vector SVGs, client-side `search-index.json`, and machine-readable `evidence.json`).

## Three-Command Publish to `https://localsymmetry.github.io/hidden-information-book/`

```bash
# 1. Create a public repo named `hidden-information-book` under your GitHub org/account, then:
cd site
git init -b main
git add .
git commit -m "Publish Hidden Information (2nd Edition, Public Open-Web Release)"
git remote add origin https://github.com/LocalSymmetry/hidden-information-book.git
git push -u origin main
```

Then in GitHub → **Settings → Pages → Build and deployment**:
- **Source:** `Deploy from a branch`
- **Branch:** `main` / `/ (root)` → click **Save**.

Your live book will publish cleanly at `https://localsymmetry.github.io/hidden-information-book/` within ~60 seconds.

## Local Preview

```bash
python -m http.server 8000 --directory site
# Open http://localhost:8000/
```
"""


def main() -> None:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (ASSETS_DIR / "style.css").write_text(STYLE_CSS, encoding="utf-8")
    (ASSETS_DIR / "book.js").write_text(BOOK_JS, encoding="utf-8")
    (ROOT / "CITATION.cff").write_text(CITATION_CFF, encoding="utf-8")

    chapters = parse_all_chapters()
    search_docs: list[dict] = []

    # 1. Build Index / Landing Page (Preface + SVG Roadmap + 4 Reading Tracks + BibTeX)
    preface_raw = (BOOK_DIR / "00_PREFACE_AND_TOC.md").read_text(encoding="utf-8")
    # Extract Preface prose (before Table of Contents, since sidebar + roadmap provide TOC)
    preface_part = preface_raw.split("## Table of Contents")[0].strip()
    # Drop top 3 header lines since hero replaces them cleanly
    preface_lines = preface_part.splitlines()
    pref_start = next((idx for idx, l in enumerate(preface_lines) if l.startswith("## Preface")), 0)
    preface_body_html = md_to_html("\n".join(preface_lines[pref_start:]))

    roadmap_cap, roadmap_svg = FIGURES["roadmap"]
    index_body = f"""
    <div class="hero">
      <div class="page-kicker">LocalSymmetry · Gnomon Research Series · Open-Web Edition</div>
      <h1>Hidden Information</h1>
      <h3 style="margin-top:4px; color:var(--ink); font-weight:500;">What Data, Neural Networks, and Transformers Can See — and What They Cannot</h3>
      <p style="color:var(--muted); margin-top:10px;">A free, practitioner-first mathematical guide assuming strictly <strong>linear algebra, calculus, probability, and statistics</strong> — taking you from SQL fibers and fault-tolerant probes to the General Activation Structure Theorem, attention-sink quantization, looped computation, and KV-cache compression.</p>
      <div class="badge-bar">
        <span class="badge badge-proved">21 Chapters · 6 Parts</span>
        <span class="badge badge-formal">Lean 4.33 Verified Cores</span>
        <span class="badge badge-num">9 Executable NumPy Labs</span>
        <span class="badge badge-fail">Dedicated Negative-Results Hub</span>
      </div>
    </div>

    <figure class="book-figure">
      <div class="svg-wrap">{roadmap_svg}</div>
      <figcaption>{html.escape(roadmap_cap)}</figcaption>
    </figure>

    <h2 id="reading-tracks">Choose Your Reading Track</h2>
    <div class="track-grid">
      <a class="track-card" href="ch01.html">
        <div class="track-tag">Track 1 · Data &amp; Analytics</div>
        <h4>Data &amp; Feature Pipelines</h4>
        <p>Chapters 1–6, then 13–14. Fix silent SQL loss, join fanout, distribution shift, coded sensor banks, and noisy design matrices.</p>
      </a>
      <a class="track-card" href="ch07.html">
        <div class="track-tag">Track 2 · Deep Learning</div>
        <h4>Activations &amp; Training</h4>
        <p>Chapters 1, 4, 6–14. Master ReLU vs. Sigmoid vs. GELU vs. SwiGLU, outlier dominance, Riccati starvation, and 4-gate certification.</p>
      </a>
      <a class="track-card" href="ch15.html">
        <div class="track-tag">Track 3 · LLM Systems</div>
        <h4>Quantization &amp; Loops</h4>
        <p>Chapters 1, 6, 10, 14–18. Gauge falsification, the 0.0004% attention-sink rescue, MILP regret, equal-storage paired codebooks, and finite loop depth.</p>
      </a>
      <a class="track-card" href="ch19.html">
        <div class="track-tag">Track 4 · Full Climax</div>
        <h4>KV-Cache Compression</h4>
        <p>Chapters 1–21 end to end. Smooth virtual slots, prior-anchored dual-ridge, GQA empirical Bayes, 3:1 hybrid cuts, and the exact needle floor.</p>
      </a>
    </div>

    {preface_body_html}

    <h2 id="cite">Cite This Book</h2>
    <div class="code-wrap">
      <div class="code-head"><span class="code-lang">BibTeX</span><button type="button" class="copy-btn" onclick="copyCode(this)">Copy</button></div>
      <pre><code>{html.escape(BIBTEX)}</code></pre>
    </div>
    """

    index_html = render_page(
        title="Home & Preface",
        meta_desc="A practitioner's mathematical guide to hidden information, activation geometry, quantization, looped transformers, and KV-cache compression.",
        active_slug="index.html",
        chapters=chapters,
        body_html=index_body,
        next_link=("ch01.html", "Chapter 1 — " + chapters[0]["title"]),
    )
    (SITE_DIR / "index.html").write_text(index_html, encoding="utf-8")
    search_docs.append({
        "slug": "index.html",
        "title": "Preface & Reading Tracks",
        "subtitle": "Book home, 6-part roadmap, 4 reading tracks, citation",
        "text": strip_plain_text(preface_part)[:2500],
    })

    # 2. Build All 21 Chapter Pages
    for idx, ch in enumerate(chapters):
        prev_l = ("index.html", "Preface & Reading Tracks") if idx == 0 else (
            chapters[idx - 1]["slug"], f"Chapter {chapters[idx - 1]['num']} — {chapters[idx - 1]['title']}"
        )
        next_l = ("appendix.html", "Appendix — Toolkit & Glossary") if idx == len(chapters) - 1 else (
            chapters[idx + 1]["slug"], f"Chapter {chapters[idx + 1]['num']} — {chapters[idx + 1]['title']}"
        )
        part_banner = ""
        if ch["part_intro"]:
            # Render brief part opener cleanly without duplicating the H1
            intro_lines = [l for l in ch["part_intro"].splitlines() if not l.startswith("# ") and l.strip() != "---"]
            if intro_lines:
                part_banner = f'<div class="callout"><strong>{html.escape(ch["part_num"])} — {html.escape(ch["part_title"])}:</strong> {md_to_html(chr(10).join(intro_lines))}</div>'

        ch_html_body = (
            f"{part_banner}"
            f"<h1>Chapter {ch['num']} — {html.escape(ch['title'])}</h1>"
            f"<h3>{_inline_md(ch['subtitle'])}</h3>"
            f"{md_to_html(ch['body_md'])}"
        )
        page_html = render_page(
            title=f"Chapter {ch['num']}: {ch['title']}",
            meta_desc=f"{ch['title']} — {ch['subtitle']}",
            active_slug=ch["slug"],
            chapters=chapters,
            body_html=ch_html_body,
            prev_link=prev_l,
            next_link=next_l,
            kicker=f"{ch['part_num']} · {ch['part_title']}",
            read_min=ch["read_min"],
        )
        (SITE_DIR / ch["slug"]).write_text(page_html, encoding="utf-8")
        search_docs.append({
            "slug": ch["slug"],
            "title": f"Ch. {ch['num']}: {ch['title']}",
            "subtitle": ch["subtitle"],
            "text": strip_plain_text(ch["body_md"]),
        })

    # 3. Build 4 Reference Hubs (Appendix, Theorems, Negative Results, Evidence)
    app_md = (BOOK_DIR / "APPENDIX_TOOLKIT_AND_GLOSSARY.md").read_text(encoding="utf-8")
    thm_md = build_theorems_md()
    neg_md = build_negative_results_md()
    ev_md, ev_manifest = build_evidence_md_and_json()
    (SITE_DIR / "evidence.json").write_text(json.dumps(ev_manifest, indent=2), encoding="utf-8")

    hubs = [
        ("appendix.html", "Appendix — Toolkit & Glossary", app_md, ("ch21.html", "Chapter 21 — " + chapters[-1]["title"]), ("theorems.html", "Formal Theorem & Lean Index")),
        ("theorems.html", "Formal Theorem & Lean Index", thm_md, ("appendix.html", "Appendix — Toolkit & Glossary"), ("negative-results.html", "Negative Results & Failed Gates")),
        ("negative-results.html", "Negative Results & Failed Gates", neg_md, ("theorems.html", "Formal Theorem & Lean Index"), ("evidence.html", "Empirical Evidence Ledger")),
        ("evidence.html", "Empirical Evidence Ledger", ev_md, ("negative-results.html", "Negative Results & Failed Gates"), ("index.html", "Back to Book Home")),
    ]
    for slug, title, md_txt, pv, nx in hubs:
        pg = render_page(
            title=title,
            meta_desc=title,
            active_slug=slug,
            chapters=chapters,
            body_html=md_to_html(md_txt),
            prev_link=pv,
            next_link=nx,
            kicker="Reference Hub",
        )
        (SITE_DIR / slug).write_text(pg, encoding="utf-8")
        search_docs.append({
            "slug": slug,
            "title": title,
            "subtitle": "Reference Hub",
            "text": strip_plain_text(md_txt),
        })

    (SITE_DIR / "search-index.json").write_text(json.dumps(search_docs, ensure_ascii=False), encoding="utf-8")
    print(f"BUILT STATIC GITHUB.IO SITE: {SITE_DIR}")
    print(f"Pages: {len(chapters) + 5} HTML files + search-index.json ({len(search_docs)} docs) + evidence.json + CSS/JS")


if __name__ == "__main__":
    main()
