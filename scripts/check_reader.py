"""Offline structural regression tests for the book and its recorded examples."""

import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
BOOK = ROOT / "book"


class Links(HTMLParser):
    def __init__(self, f):
        super().__init__()
        self.ids = []
        self.paths = []
        self.feed(f.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, name, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        for key in ("src", "href", "poster"):
            if a.get(key):
                self.paths.append(a[key])


def check_manuscript(full, pages, idx):
    """Compare the paper, search and HTML destinations without a browser."""
    assert not re.search(r"<!--\s*(FIG|EXPLORE|PROOF|SOLUTION|PROBLEM)", full)
    anchors = re.findall(r'<a id="([^"]+)"', full)
    assert len(anchors) == len(set(anchors))
    headings = set(
        re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-")
        for t in re.findall(r"^#{1,6} (.+)$", full, re.M)
    )
    missing = set(re.findall(r"\]\(#([^)]+)\)", full)) - set(anchors) - headings
    assert not missing, missing
    parts = ("i", "ii", "iii", "iv", "v", "vi")
    assert all("chapter-" + str(i) in anchors for i in range(1, 22))
    assert all("practice-" + part in anchors for part in parts)
    assert full.count("<details>") == full.count("</details>")
    assert len([k for k in anchors if k.startswith("problem-")]) == 24
    assert "](https://localsymmetry.github.io/hidden-information-book/" not in full
    for p in [BOOK / "BOOK_HIDDEN_INFORMATION_COMPLETE.md", ROOT / "README.md"]:
        for href in re.findall(r"\]\(([^)\s]+)\)", p.read_text(encoding="utf8")):
            url = urlsplit(href)
            if not url.scheme and url.path:
                target = (p.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), href
                if target.name == "BOOK_HIDDEN_INFORMATION_COMPLETE.md" and url.fragment:
                    assert url.fragment in anchors, href
                if target in pages and url.fragment:
                    assert unquote(url.fragment) in pages[target].ids, href

    chapters = {p.name: page for p, page in pages.items() if re.fullmatch(r"ch\d\d\.html", p.name)}
    assert len(chapters) == 21
    all_ids = [id_ for ch in chapters.values() for id_ in ch.ids]
    theorem_ids = [id_ for id_ in all_ids if re.fullmatch(r"theorem-\d+-\d+", id_)]
    assert len(theorem_ids) == len(set(theorem_ids)) == 42
    cited = {urlsplit(link).fragment for link in pages[SITE / "theorems.html"].paths}
    assert set(theorem_ids) == {s for s in cited if s.startswith("theorem-")}
    assert set(theorem_ids) <= set(anchors)
    labs = [id_ for id_ in all_ids if re.fullmatch(r"lab-[a-i]", id_)]
    assert sorted(labs) == [f"lab-{letter}" for letter in "abcdefghi"]
    assert set(labs) <= set(anchors) and full.count("```python") == 9

    figures = [e for e in idx if "#fig-" in e["slug"]]
    assert len(figures) == 39
    assert sum(e["subtitle"] == "Interactive figure" for e in figures) == 19
    assert all(any(s.startswith("fig-") for s in ch.ids) for ch in chapters.values())
    targets = [href for href in pages[SITE / "figures.html"].paths if "#fig-" in href]
    assert targets[1:] == [e["slug"] for e in figures]
    nums = Counter()
    for e in figures:
        page, key = e["slug"].split("#fig-")
        n = int(page[2:4])
        nums[n] += 1
        assert e["title"].startswith(f"Figure {n}.{nums[n]} · "), e["title"]
        assert f"figure-{key}" in anchors
        assert f"](figures/{key}.png)" in full
        assert (BOOK / "figures" / (key + ".png")).read_bytes().startswith(b"\x89PNG")
    assert len(re.findall(r"^!\[", full, re.M)) == len(figures)
    assert not re.search(r"\u2014|&mdash;|&#(?:8212|x2014);", full, re.I)
    for f in pages:
        assert not re.search(r"\u2014|&mdash;|&#(?:8212|x2014);", f.read_text(encoding="utf8"), re.I), (
            f.name
        )
    print("21 illustrated chapters, 39 figures, 42 theorems, 9 labs and 24 problems checked")


def check():
    problems = []
    pages = {p.resolve(): Links(p) for p in SITE.rglob("*.html")}
    count = 0

    def route(f, href):
        nonlocal count
        url = urlsplit(href)
        if url.scheme or url.netloc:
            return
        count += 1
        dest = (f.parent / unquote(url.path)).resolve() if url.path else f
        if not dest.is_relative_to(SITE) or (dest not in pages and not dest.is_file()):
            problems.append(f"{f.name} cannot reach {href}")
        elif url.fragment and dest in pages and unquote(url.fragment) not in pages[dest].ids:
            problems.append(f"{f.name} missing target {href}")

    for f, page in pages.items():
        bad = [item for item, n in Counter(page.ids).items() if n > 1]
        if bad:
            problems.append(f"{f.name} duplicate ids {bad}")
        for href in page.paths:
            route(f, href)

    search = (SITE / "search-index.json").read_text(encoding="utf-8")
    assert (SITE / "assets/local-index.js").read_text(
        encoding="utf8"
    ) == "window.localBookIndex=" + search + ";\n"
    idx = json.loads(search)
    for entry in idx:
        route(SITE / "index.html", entry["slug"])
    full = (BOOK / "BOOK_HIDDEN_INFORMATION_COMPLETE.md").read_text(encoding="utf8")
    assert len(re.findall("^## Chapter [0-9]+ ", full, re.M)) == 21
    assert len(list(SITE.glob("part*-problems.html"))) == 6
    assert full.count("#### Problem ") == 24
    assert sum(1 for _ in SITE.glob("guide[0-9][0-9].html")) == 21
    check_manuscript(full, pages, idx)
    claims = json.loads((SITE / "evidence.json").read_bytes())["claims"]
    assert len(claims) == len({c["claim_id"] for c in claims}) == 19
    for c in claims:
        assert c["claim_id"] in full and c["status"].strip(), c["claim_id"]
        assert c["section"].startswith(f"ch{int(c['chapter']):02d}.html#")
        route(SITE / "evidence.html", c["section"])
        if c.get("source"):
            assert (ROOT / c["source"]).is_file(), c["source"]
    for issue in problems:
        print(issue)
    print(
        len(pages),
        "pages,",
        count,
        "internal references,",
        len(idx),
        "search destinations,",
        len(problems),
        "issues",
    )
    assert not problems


if __name__ == "__main__":
    check()
