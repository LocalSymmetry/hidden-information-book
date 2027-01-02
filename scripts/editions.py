"""Navigation shared by the practitioner book and its research companion."""
import json
import math
import re
from functools import lru_cache
from html import escape
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1] / "book"
FRONT = BOOK / "companion" / "00.md"
CONTENTS = "companion.html"
RESEARCHER_GUIDE = "https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/researcher-guide.md"
COMPUTE_ACCESS = "https://github.com/LocalSymmetry/gnomon-public/blob/main/docs/research-compute-access.md"
# A study keeps the number of its source chapter for figures and citations.
# Within the second volume, studies have their own order, contents and dial.
GROUPS = (
    (6, "I", "Measurements under noise", (1,)),
    (14, "II", "Evidence for a hidden signal", (2, 3, 4)),
    (15, "III", "What a task forces a network to store", (5, 6, 7, 8, 9, 10)),
    (18, "IV", "Repeated computation", (11, 12, 13, 14)),
)
BOOKMARKS = json.loads((BOOK / "reference" / "bookmarks.json").read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def studies():
    items = []
    for group, (source, roman, label, numbers) in enumerate(GROUPS, 1):
        for number in numbers:
            path = FRONT.with_name(f"{number:02}.md")
            header, deck, body = path.read_text(encoding="utf8").split("\n", 2)
            assert header.startswith(f"# Study {number} · ") and deck.startswith("## "), path
            words = len(body.split())
            items.append(dict(
                study=number, num=source, slug=f"study{number:02}.html",
                title=header.split(" · ", 1)[1], subtitle=deck[3:], body_md=body.strip(),
                group=group, roman=roman, group_title=label, words=words,
                read_min=max(3, math.ceil(words / 210)),
            ))
    return items


def reading_units(chapters):
    """In figure order, with research figures following the source chapter."""
    for ch in chapters:
        yield ch
        for study in studies():
            if study["num"] == ch["num"]:
                yield {**ch, **study, "part_intro": ""}


def study_neighbors(n):
    sequence = [(CONTENTS, "Research companion")]
    sequence.extend((s["slug"], f'Study {s["study"]} · {s["title"]}') for s in studies())
    return sequence[n - 1], (sequence[n + 1] if n < len(studies()) else sequence[0])


def in_companion(slug):
    return slug in {CONTENTS, "feature-roles.html", "records.html"} or slug.startswith("study")


def study_nav(slug):
    if not in_companion(slug):
        return '<a class="nav-link volume" href="companion.html"><strong>Research companion</strong></a>'
    mark = " active" if slug == CONTENTS else ""
    rows = [f'<a class="nav-link volume{mark}" href="companion.html"><strong>Research companion</strong></a>']
    for group, (_, roman, label, _) in enumerate(GROUPS, 1):
        rows.append(f'<div class="nav-part"><div class="nav-part-title">{roman} · {escape(label)}</div><ul>')
        for s in studies():
            if s["group"] != group:
                continue
            mark = " active" if s["slug"] == slug else ""
            rows.append(f'<li><a class="nav-link{mark}" href="{s["slug"]}">'
                        f'<span class="ch-num">{s["study"]}.</span> {escape(s["title"])}</a></li>')
        rows.append('</ul></div>')
    rows.append('<a class="nav-link volume" href="index.html"><strong>Practitioner book</strong></a>')
    return "\n".join(rows)


ATLAS = "labs/reconstruction-atlas.html"


def research_entry():
    """Four direct starting points, one per part of the companion."""
    questions = (
        (1, "sensors-with-different-fields-of-view", "How many noisy sensors keep the expected squared error finite?"),
        (2, "are-fifteen-pairs-fifteen-trials", "Do six people give fifteen independent comparisons?"),
        (8, "same-blocks-different-order", "Can reordering layers amplify noise?"),
        (14, "the-control-that-won", "Does a learned edit beat a simple average?"),
    )
    links = "".join(
        f'<li><a href="study{n:02}.html#{fragment}"><span>Study {n}</span>'
        f'<strong>{escape(question)}</strong><span aria-hidden="true">→</span></a></li>'
        for n, fragment, question in questions
    )
    return f"""
    <section class="research-entry" aria-labelledby="research-companion">
      <aside class="compute-access" aria-labelledby="compute-access-title">
        <a id="compute-access-title" href="{COMPUTE_ACCESS}">Research compute access directory</a>
        <p>Returning to research? Find grants, open-source programs, accelerators and allocations.
        Check the directory's prominent last-updated and last-checked dates before applying.</p>
        <a class="compute-companion" href="companion.html#research-access-and-funding">Read the companion's research access guide</a>
      </aside>
      <div>
        <p class="page-kicker">Volume II · {len(studies())} studies</p>
        <h2 id="research-companion">Research companion</h2>
        <p>A compendium for mathematicians and other STEM researchers.
        Follow a proof, test an assumption or check a recorded experiment.</p>
        <p><a class="all-studies" href="{CONTENTS}">Browse all {len(studies())} studies <span aria-hidden="true">→</span></a></p>
        <p><strong><a href="{ATLAS}">What survives? A reconstruction atlas</a></strong></p>
        <p>Can every pair agree while the whole picture changes?
        Explore OpenAI’s mathematics catalogue and the Golden Library collaboration with Anthropic.</p>
      </div>
      <ul>{links}</ul>
      <div class="join-research">
        <a href="{RESEARCHER_GUIDE}">Want to join us in open source research?</a>
        <span>Open the researcher guide for a first experiment, a brief for your AI agent and low-cost compute options.</span>
      </div>
    </section>"""


def bridge(unit):
    """Show the related studies without changing the chapter paging order."""
    n = unit["num"]
    if unit.get("study"):
        return (f'<nav class="study-bridge" aria-label="Related chapter">'
                f'<a href="companion.html">All studies</a><span>·</span>'
                f'<a href="ch{n:02}.html">Back to Chapter {n}</a></nav>')
    for source, _, _, nums in GROUPS:
        if source == n:
            label = f"Studies {nums[0]}–{nums[-1]}" if len(nums) > 1 else f"Study {nums[0]}"
            related = [f'<a href="{s["slug"]}">Study {s["study"]} · {escape(s["title"])}</a>'
                       for s in studies() if s["study"] in nums]
            if len(related) == 1:
                choices = related[0]
            else:
                items = "".join(f"<li>{link}</li>" for link in related)
                choices = f'<details><summary>{label}</summary><ul>{items}</ul></details>'
            return (f'<nav class="study-bridge chapter-studies" aria-label="Related research">'
                    f'<a href="{CONTENTS}">Research companion</a>{choices}</nav>')
    return ""


def legacy_links(slug):
    """Old fragments work with JavaScript, and provide a real link without it."""
    return "".join(
        f'<a class="moved-heading" id="{old.split("#")[1]}" href="{dest}">'
        f'Continue to this section {"in the research companion" if dest.startswith("study") else "in this chapter"} →</a>'
        for old, dest in BOOKMARKS.items() if old.startswith(slug + "#")
    )


def canonical_html(text, slug):
    def update(m):
        dest = m[1]
        if dest.startswith("#"):
            dest = slug + dest
        return f'href="{BOOKMARKS[dest]}"' if dest in BOOKMARKS else m[0]
    return re.sub(r'href="([^"]+)"', update, text)


def atlas_reading():
    """A short route into the release atlas for people and research agents."""
    return f"""<section aria-labelledby="reconstruction-atlas">
<h3 id="reconstruction-atlas"><a href="{ATLAS}">What survives? A reconstruction atlas</a></h3>
<p>Two worlds agree on the sizes of three sets and every pairwise intersection.
In one world a point belongs to all three sets. In the other no point does.
<a href="{ATLAS}#experiment">Change the measurement</a> to see what separates them.</p>
<p>The <a href="{ATLAS}#catalogue">31 December 2026 OpenAI catalogue</a> groups 821 manuscripts
in 386 families across 17 subjects. For 803 manuscripts in 380 families, you can go straight
to a selected passage in that manuscript’s TeX source. The remaining 18 titles in six families have
bibliographic entries only. These links help you check the statements. A proof still needs its own review.</p>
<p>What can two measurements tell us about a shared input?
<a href="{ATLAS}#sac-intersection">Five readings on synthetic arithmetic intersection theory and cohomology</a>
pair each discussion with a small experiment. Try the <a href="{ATLAS}#sac-IV">16-point grid</a>.
Switch the second rule from <var>a + 2ξb</var> to <var>−a + 2ξb</var>, with <var>ξ = √2</var>.
You still get seven classes. Which points stay in the same class as (1, 2)?</p>
<p>The atlas also follows selected collaborations, including
<a href="{ATLAS}#release-golden">David Jordan’s account of the Golden Library</a>
and work with Anthropic engineers.
A comparison that uses just one colour can still require many compatible maps.</p>
<details><summary><strong>How do I find a useful distinction?</strong></summary>
<p>Write down two possible answers and the observations they share.
Ask a research agent to find the smallest example it can in the
<a href="{ATLAS}#tree">reading tree</a>, give one observation that distinguishes the answers
and cite the passage that permits it. Check that you can actually make that observation.
A short interval can hide measurements of every order, as in
<a href="{ATLAS}#paper-IV">Paper IV</a>.</p></details>
<details><summary><strong>What did the proof checker verify?</strong></summary>
<p>Compare the exact statement, definitions, assumptions and revision with the claim you want to use.
The <a href="{ATLAS}#tworeports">two reports with 88 checks each</a> cover different collections.
Each checks eleven formal targets. For instance, the proposed recovery from counts in
<a href="{ATLAS}#paper-XX">Paper XX</a> goes beyond the targets checked for that series.</p></details>
</section>
"""


def companion_intro(render):
    raw = FRONT.read_text(encoding="utf8")
    title, subtitle, body = raw.strip().split("\n", 2)
    intro, plots = body.strip().split("\n\n", 1)
    # Reproduce the three readouts from the donor example, including the one
    # that fails. The verbal version and a direct link also appear in print.
    comparison = """<nav class="box-comparison" aria-label="Read the two-box experiment">
      <a href="study03.html#can-we-change-one-fact">
        <span></span><span>Box 1</span><span>Box 2</span><span>Match?</span>
        <span>Before</span><b>A</b><b>A</b><strong>Yes</strong>
        <span>After edit</span><b class="changed">B</b><b>A</b><strong class="unexpected">Yes</strong>
      </a></nav>"""
    resources = '<h3 id="research-access-and-funding">'
    text = render(plots)
    if text.count(resources) != 1:
        raise ValueError("Expected one research access section in the companion")
    text = text.replace(resources, atlas_reading() + resources, 1)
    return (f'<h1>{escape(title[2:])}</h1><p class="study-deck">{escape(subtitle[3:])}</p>'
            + render(intro) + comparison + text)

# Each definition appears beside its first use in just one of the volumes.
# The separate guide pages continue to cover the complete set of terms.
STUDY_TERMS = {
    1: "saturated-core",
    2: "whitening kl-divergence holdout",
    3: "separating-question",
    5: "projector",
    6: "tensor-unfolding reduced-gram-matrix",
    7: "linear-readout polynomial-readout routed-binary-tree",
    8: "residual-connection suffix-map antichain key-contrast",
    9: "shared-path",
    10: "future-equivalence addressed-read read-budget",
    11: "prefix-code",
}
TERM_PAGE = {}
for study in studies():
    for term in STUDY_TERMS.get(study["study"], "").split():
        chapter = f'ch{study["num"]:02}.html'
        TERM_PAGE[(study["num"], term)] = study["study"]
        key = f"glossary-{term}"
        BOOKMARKS[chapter + "#" + key] = study["slug"] + "#" + key


def local_guide(guide, study):
    from dataclasses import replace
    return replace(guide, terms=[t for t in guide.terms if TERM_PAGE.get((guide.number, t.key)) == study])


def lab_links(raw):
    def update(m):
        href, text = m.groups()
        dest = BOOKMARKS.get(href)
        if not dest:
            return m[0]
        if dest.startswith("study"):
            n = int(dest[5:7])
            text = re.sub(r"Chapter \d+", f"Study {n}", text)
            text = text.replace("Hidden Information / 15", f"Research companion / {n}")
        return f'href="../{dest}">{text}</a>'
    return re.sub(r'href="\.\./(ch\d\d\.html#[^"]+)">([^<]*(?:<span>[^<]*</span>)?)</a>', update, raw)



@lru_cache(maxsize=1)
def proof_index():
    """Read each status once, from the public, human-editable theorem index."""
    path = BOOK / "reference" / "THEOREMS.md"
    block = path.read_text(encoding="utf8").split("## What Lean checks\n", 1)[1]
    results = {}
    for section in block.split("\n### ")[1:]:
        heading = section.splitlines()[0]
        for key, status in re.findall(r"^\| \[(\d+\.\d+|U\.5)\]\([^)]+\) \| ([^|]+?) \|", section, re.M):
            if key in results or status not in {"On paper", "Partly verified", "Fully verified"}:
                raise ValueError(f"Check the Lean index entry for {key} in {path}")
            results[key] = status, heading
    if "U.5" not in results or len(results) != 46:
        raise ValueError("Expected 45 theorem labels and the Gaussian family rule in the proof index")
    return results
