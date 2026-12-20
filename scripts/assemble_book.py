"""Rebuild the continuous manuscript from the same sources as the web edition."""
from pathlib import Path
import re
from interactive_figures import FIGURES as INTERACTIVE

from svg_figures import FIGURES


def render_markdown_directives(text: str) -> str:
    def repl_fig(m: re.Match) -> str:
        key = m.group(1).strip()
        fig = FIGURES[key]
        takeaway = " ".join(filter(None, (fig.setup, fig.takeaway))).replace("$", r"\$")
        return f"> **Figure {fig.number} · {fig.question}** {takeaway}"

    text = re.sub(r"<!--\s*FIG:([a-zA-Z0-9_]+)\s*-->", repl_fig, text)
    def repl_experiment(m: re.Match) -> str:
        key = m.group(1)
        fig = INTERACTIVE[key]
        url = f"https://localsymmetry.github.io/hidden-information-book/ch{fig.chapter:02d}.html#fig-{key}"
        return f"> **[Figure {fig.number} · {fig.question}]({url})** {fig.example}"

    text = re.sub(r"<!--\s*EXPLORE:(\w+)\s*-->", repl_experiment, text)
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
