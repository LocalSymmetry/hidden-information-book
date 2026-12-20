"""Rebuild the continuous manuscript from the same sources as the web edition."""
from pathlib import Path
import re

FIG_CAPTIONS = {
    "fig01_fibers": "*Figure 1.1 — Fiber Collisions & First-Loss Breakpoint: Bank A (Fraud) and Bank B (Normal) collapse into the exact same summary bucket `(2, $1,010, 1)` at stage `M1`, making recovery impossible downstream.* *(Interactive SVG rendered in the web edition.)*",
    "fig02_sandwich": "*Figure 3.1 — The Two-Fiber Inclusion Sandwich (`E_N <= E_M <= E_T`): eliminating blindness without opening nuisance leakage (`TREC 'please' shift: 424 -> 222 vs. bag 421 -> 419`).* *(Interactive SVG rendered in the web edition.)*",
    "fig03_codes_svd": "*Figure 5.1 — Discrete vs. Continuous Reliability: Hamming corruption balls (`d_T >= 2t + s + 1`, `[18,13,3]_2`) alongside SVD ellipse stretching (`R_eps* = eps * ||B A^+||_2`) and the `30 -> 35 -> 40` surplus cliff.* *(Interactive SVG rendered in the web edition.)*",
    "fig04_activations": "*Figure 7.1 — Geometric Quotients of Zero-Bias Activations: unoriented lines (ReLU), oriented rays (deep bias-free ReLU), radius-resolved antipodal contrasts (Sigmoid/tanh), and antipodal sums (SiLU/GELU).* *(Interactive SVG rendered in the web edition.)*",
    "fig05_outliers_rmsnorm": "*Figure 10.1 — Why Tiny Directions Dominate: `199x` outlier variance hijack on ReLU vs. bounded tanh, `Theta(b)` small-bias rarity decay, and RMSNorm `1/r(k)` tangential amplification.* *(Interactive SVG rendered in the web edition.)*",
    "fig06_attention_sink": "*Figure 17.1 — The `0.0004%` Attention-Sink Disaster & Rescue: unweighted Hessian `H_0` drops final attention output `0.9849 -> 0.0004`, while trace-normalized `H_sink` restores `0.9885` with zero extra calibration tokens.* *(Interactive SVG rendered in the web edition.)*",
    "fig07_loops_horizon": "*Figure 18.1 — Looped Computation: Coherent Perturbation Resonance (`R_4 = 3.2 -> 0.0` via equal-index paired codebooks) and Finite Optimal Depth `T*(sigma)` even as observability `sigma_min(O_T)` strictly rises.* *(Interactive SVG rendered in the web edition.)*",
    "fig08_kv_axes": "*Figure 19.1 — Four-Axis KV-Cache Reduction vs. The Irreducible Floor: Smooth Moment Collapse (`R_g <= 8`, `120 -> 4` slots) vs. Tropical Needle Retention (`R_g > 8`, `32 -> 8` unbreakable `0.8648` RMS wall).* *(Interactive SVG rendered in the web edition.)*",
}


def render_markdown_directives(text: str) -> str:
    def repl_fig(m: re.Match) -> str:
        key = m.group(1).strip()
        cap = FIG_CAPTIONS.get(key, f"*[Figure: {key}]*")
        return f"\n> {cap}\n"

    text = re.sub(r"<!--\s*FIG:([a-zA-Z0-9_]+)\s*-->", repl_fig, text)
    text = re.sub(
        r"<!--\s*PROOF_START:\s*(.*?)\s*-->",
        lambda m: f"<details>\n<summary><strong>{m.group(1).strip()}</strong></summary>\n",
        text,
    )
    text = re.sub(r"<!--\s*PROOF_END\s*-->", "</details>", text)
    def repl_prob(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split("|")]
        if len(parts) == 3:
            pid, diff, title = parts
            return f"#### Problem {pid} ({diff}) — {title}\n"
        return f"#### Problem {m.group(1).strip()}\n"
    text = re.sub(r"<!--\s*PROBLEM_START:\s*(.*?)\s*-->", repl_prob, text)
    text = re.sub(r"<!--\s*PROBLEM_END\s*-->", "", text)
    text = re.sub(
        r"<!--\s*SOLUTION_START:\s*(.*?)\s*-->",
        lambda m: f"<details>\n<summary><strong>{m.group(1).strip()}</strong></summary>\n",
        text,
    )
    text = re.sub(r"<!--\s*SOLUTION_END\s*-->", "</details>", text)
    return text


def main() -> None:
    book = Path(__file__).resolve().parents[1] / 'book'
    files = [book / '00_PREFACE_AND_TOC.md', *sorted(book.glob('PART_*.md')), book / 'APPENDIX_TOOLKIT_AND_GLOSSARY.md']
    chapters = [render_markdown_directives(f.read_text(encoding='utf-8').strip()) for f in files]
    (book / 'BOOK_HIDDEN_INFORMATION_COMPLETE.md').write_bytes(('\n\n---\n\n'.join(chapters) + '\n').encode('utf-8'))


if __name__ == '__main__':
    main()
