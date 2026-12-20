"""Render the chapter glossaries and short lookups from their Markdown sources."""
from dataclasses import dataclass
from html import escape
from pathlib import Path
import re

from guide_drawings import PLOTS, drawing

# Abbreviations and variants which actually occur in the chapters.
ALIASES = {
    "Singular value decomposition": "SVD|singular values|singular value",
    "Pseudoinverse": "Moore–Penrose|Moore-Penrose",
    "Nullspace": "kernel|null space", "DIP": "dilation-independent modulo polynomials",
    "Codeword": "codewords", "Antipodal pair": "antipodal pairs|antipodes",
    "Fiber": "fibers", "Quotient": "quotients", "Margin": "margins",
    "Transportation cycle": "transportation cycles", "Hamming distance": "Hamming",
    "Double centering": "double-centering", "Walsh coefficient": "Walsh coefficients",
    "Permutation": "permutations", "Sigmoid": "logistic sigmoid",
    "Even and odd parts": "even part|odd part|parity channels",
    "Positive homogeneity": "positively homogeneous", "Gate": "gating", "Tropical limit": "tropical",
    "Ridge function": "ridge functions", "Hermite polynomials": "Hermite",
    "Jacobian": "Jacobians", "Outlier": "outliers", "Log-periodicity": "log-periodic",
    "Normalized gain": "normalized probe gain", "Eigenmode": "eigenvalue|eigenvalues",
    "Riccati equation": "Riccati", "Readout": "reader|readouts",
    "KL divergence": "KL|Kullback–Leibler", "Intervention": "interventions",
    "Gauge symmetry": "gauge|gauges", "Tensor unfolding": "unfolding",
    "Projector": "projection|projectors", "Codebook": "codebooks",
    "Attention sink": "attention sinks", "Surrogate regret": "regret",
    "Krylov subspace": "Krylov plateau|Krylov", "Prefix code": "Kraft prefix code|Kraft|prefix codes",
    "Proximity gap": "proximity-gap guarantee|proximity gaps",
    "Ray": "rays|oriented ray", "Symmetric ring": "symmetric radial ring|ring",
    "Reduced Gram matrix": "reduced Gram matrices|Gram matrix",
    "Output gain": "minimum gain|gain", "Routed binary tree": "binary tree|pair tree",
    "Polynomial readout": "polynomial answer|binary products",
    "Private bits": "private information|conditional entropy",
    "Woodbury identity": "Woodbury", "Euler–Cauchy module": "dilation module",
    "Grouped-query attention": "GQA", "Ridge regression": "ridge|dual-ridge",
    "KV cache": "KV caches|key–value cache", "Cross-covariance": "cross covariance",
    "Singular-value tail": "singular values|singular value|rank floor",
    "Orthogonal needles": "needles|needle", "Covering number": "metric covering",
}


@dataclass
class Term:
    name: str
    definition: str
    example: str
    credit: str
    picture: str = ""

    @property
    def key(self):
        return re.sub("[^a-z0-9]+", "-", self.name.lower()).strip("-")

    @property
    def aliases(self):
        return ALIASES.get(self.name, "")

    def section(self, inline, *, in_chapter=False):
        name = escape(self.name)
        meaning = f'<p>{inline(self.definition)}</p>'
        example = f'<p>{inline(self.example)}</p>'
        picture = f"<figure>{self.picture}</figure>" if self.picture else ""
        credit = f'<p class="word-credit"><span class="track-tag">Credit</span> {inline(self.credit)}</p>'
        if in_chapter:
            label = "Example and diagram" if picture else "Worked example"
            return f'''<section id="glossary-{self.key}" class="definition" tabindex="-1">
              <h3>{name}</h3>{meaning}
              <details class="term-example">
                <summary aria-label="{label} for {name}">{label}</summary>
                <div class="word-body"><div>{example}</div>{picture}</div>
                {credit}
              </details>
            </section>'''
        return f'''<section id="{self.key}" class="definition">
          <h2>{name}</h2>
          <div class="word-body">
            <div>{meaning}{example}</div>
{picture}
          </div>
          {credit}
        </section>'''


@dataclass
class Guide:
    number: int
    title: str
    intro: str
    terms: list[Term]
    question: str
    answer: str

    @property
    def slug(self):
        return f"guide{self.number:02}.html"

    @property
    def chapter(self):
        return f"ch{self.number:02}.html"

    def links(self, context=False):
        items = []
        for term in self.terms:
            data = f' data-lookup="{term.key}"' if context else ""
            href = f"#glossary-{term.key}" if context else f"{self.slug}#{term.key}"
            items.append(f'<a href="{href}" data-aliases="{escape(term.aliases)}"{data}>{escape(term.name)}</a>')
        return '<div class="word-list">' + "".join(items) + '</div>'

    def heading(self):
        return (f'<nav class="guide-nav" aria-label="Chapter {self.number} glossary">'
                '<a class="guide-link" href="#glossary">Jump to glossary '
                '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">'
                '<path d="M8 1v13M2 8l6 6 6-6" stroke="currentColor" stroke-width="1.6" fill="none"/></svg></a>'
                f'{self.links(context=True)}</nav>')

    def chapter_glossary(self, inline):
        entries = "".join(t.section(inline, in_chapter=True) for t in self.terms)
        return f'''<section class="chapter-glossary" id="glossary" tabindex="-1" aria-labelledby="glossary-heading">
          <h2 id="glossary-heading">Chapter {self.number} glossary</h2>
          {entries}
          <nav class="guide-trail" aria-label="More glossary resources">
            <a class="full-guide" href="{self.slug}">Full guide and self-check →</a>
            <a href="glossary.html">All chapter guides</a>
          </nav>
        </section>'''

    def page(self, inline):
        sections = "".join(t.section(inline) for t in self.terms)
        return f'''<div class="guide-page">
          <nav class="guide-trail" aria-label="Guide navigation">
            <a href="glossary.html">All glossary guides</a>
            <a href="{self.chapter}">Read Chapter {self.number} →</a>
          </nav>
          <h1>{escape(self.title)}</h1><p class="guide-intro">{inline(self.intro)}</p>
          <nav aria-label="Terms in this guide">{self.links()}</nav>
          {sections}
          <section class="guide-check">
            <h2>Check yourself</h2><p>{inline(self.question)}</p>
            <details><summary>Show the reasoning</summary><p>{inline(self.answer)}</p></details>
          </section>
          <nav class="guide-trail" aria-label="Continue reading">
            <a href="{self.chapter}#sources-and-contributions-for-chapter-{self.number}">Chapter sources</a>
            <a href="{self.chapter}">Read Chapter {self.number} →</a>
          </nav>
        </div>'''

    def search(self):
        yield {"slug": self.slug, "title": f"Chapter {self.number} glossary · {self.title}",
               "subtitle": "Illustrated glossary", "text": self.intro}
        for t in self.terms:
            yield {"slug": f"{self.slug}#{t.key}", "title": f"{t.name} · Chapter {self.number} glossary",
                   "aliases": t.aliases.split("|") if t.aliases else [],
                   "subtitle": "Definition and example · " + t.aliases.replace("|", " "),
                   "text": re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", f"{t.definition} {t.example} {t.credit}")}


def load_guides(folder: Path, chapters):
    """Validate each entry. Write standalone light-background SVGs for Markdown."""
    guides, seen = {}, set()
    (folder / "plots").mkdir(exist_ok=True)
    for chapter in chapters:
        n = chapter["num"]
        content = (folder / f"{n:02}.md").read_text(encoding="utf-8")
        intro, *entries, check = content.strip().split("\n\n## ")
        title, lead = intro.removeprefix("# ").split("\n\n")
        heading, question, answer = check.split("\n\n")
        assert heading == "Check yourself" and len(entries) >= 4
        terms = []
        for item in entries:
            name, definition, example, *figures, credit = item.split("\n\n")
            if not credit.startswith("> ") or "](" not in credit or len(figures) > 1:
                raise ValueError(f"Check glossary entry {n}: {name}")
            credit = credit[2:]
            picture = ""
            if figures:
                m = re.fullmatch(r"!\[([^\]]+)\]\(plots/([\w-]+)\.svg\)", figures[0])
                if not m:
                    raise ValueError(figures[0])
                caption, key = m.groups()
                seen.add(key)
                (folder / "plots" / f"{key}.svg").write_text(drawing(key, caption, True)+"\n", encoding="utf-8", newline="\n")
                picture = drawing(key, caption) + f"<figcaption>{escape(caption)}</figcaption>"
            terms.append(Term(name, definition, example, credit, picture))
        assert len({t.key for t in terms}) == len(terms) and sum(bool(t.picture) for t in terms) >= 2
        guides[n] = Guide(n, title, lead, terms, question, answer)
    assert set(PLOTS) == seen, "Unused glossary plots"
    return guides


def directory(guides, chapters):
    rows = []
    for chapter in chapters:
        g = guides[chapter["num"]]
        preview = next(t.picture.split("<figcaption>")[0] for t in g.terms if t.picture)
        rows.append(f'''<section class="guide-row" id="chapter-{g.number}">
          <div><span class="track-tag">Chapter {g.number} · {escape(chapter["part_num"])}</span>
          <h2><a href="{g.slug}">{escape(g.title)}</a></h2>{g.links()}</div>
          <div class="guide-sample" aria-hidden="true">{preview}</div>
        </section>''')
    count = sum(len(g.terms) for g in guides.values())
    return f'''<div class="glossary">
      <h1>Illustrated glossary</h1>
      <p>Choose a term for a definition and worked example, or follow a chapter from its first idea to a question you can try. Credits identify the contribution each source made.</p>
      <div class="word-filter" hidden>
        <label for="find-term">Find a term or chapter</label>
        <input id="find-term" type="search" placeholder="Try SVD, sigmoid or 15" autocomplete="off">
        <span role="status">{count} entries in {len(rows)} chapters</span>
      </div>
      {"".join(rows)}
    </div>'''
