"""Offline structural regression tests for the book and its recorded examples."""

import json
from hashlib import sha256
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import editions

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
BOOK = ROOT / "book"


def atlas_routes(source):
    """Resolve the atlas's generated links to concrete rows in its pinned data."""
    assert sha256(source).hexdigest() == "061d601ac4f62784cd98acb4188fa0b664b91046878ca5bb1d48b037c7e9c3a1"
    assert (ROOT / "labs" / "atlas" / "index.html").read_bytes() == source
    payload = source.split(b'<script id="data" type="application/json">', 1)[1].split(b'</script>', 1)[0]
    data = json.loads(payload)
    assert len(data["books"]) == 386
    assert sum(len(book["papers"]) for book in data["books"]) == 821
    assert sum(bool(book.get("locator")) for book in data["books"]) == 380
    by_family = {book["id"]: book for book in data["books"]}
    assert len(by_family) == 386
    papers = [m for b in data["books"] for m in b["papers"]]
    passages = [m["passage"] for m in papers if m.get("passage")]
    assert len(set(passages)) == len(passages) == 803
    assert len(papers) - len(passages) == 18
    assert all(bool(m.get("passage")) == (b["role"] != "index") for b in data["books"] for m in b["papers"])
    assert "invariant prime and radical ideals" in by_family["311"]["note"]
    assert "attain the same minimum" in by_family["354"]["clarification"]
    assert "tensor automorphisms" in by_family["208"]["clarification"]
    readings = data["arithmetic"]
    keys = ["intersection", "I", "II", "III", "IV"]
    assert [r["key"] for r in readings] == keys
    assert [r["family"] for r in readings] == ["386"] + ["387"] * 4
    assert [len(r["labels"]) for r in readings] == [3, 2, 2, 2, 3]
    assert [len(r["refs"]) for r in readings] == [5, 4, 3, 4, 4]
    paths = {data["root"] + p["passage"].split("#")[0]
             for k in ("386", "387") for p in by_family[k]["papers"]}
    sources, selections = set(), set()
    for reading in readings:
        assert 0 <= reading["start"] < len(reading["labels"])
        for label, href, marker, encoded in reading["refs"]:
            path, fragment = href.split("#")
            span = re.fullmatch(r"L(\d+)-L(\d+)", fragment)
            assert label and marker and unquote(encoded) == marker
            assert path in paths and span and 0 < int(span[1]) <= int(span[2])
            sources.add(path)
            selections.add(href)
        yield "sac-" + reading["key"]
    assert len(sources) == 6 and len(selections) == 20
    assert len(data["series"]) == 39
    assert sum(paper["pages"] for paper in data["series"]) == 19125
    leaves = [q["key"] for _, group in data["branches"] for q in group]
    assert len(leaves) == len(set(leaves)) == 8
    for key in leaves:
        yield "question-" + key
    for name, items, field in (("family", "books", "id"), ("paper", "series", "id"),
                               ("release", "releases", "key")):
        for row in data[items]:
            yield name + "-" + row[field]


class Links(HTMLParser):
    def __init__(self, f):
        super().__init__()
        self.ids = []
        self.redirects = {}
        self.paths = []
        self.feed(f.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, name, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
            if a.get("class") == "moved-heading":
                self.redirects[a["id"]] = a["href"]
        for key in ("src", "href", "poster"):
            if a.get(key):
                self.paths.append(a[key])


def check_manuscript(full, pages, idx):
    """Compare the paper, search and HTML destinations without a browser."""
    main, research = "BOOK_HIDDEN_INFORMATION_COMPLETE.md", "RESEARCH_COMPANION.md"
    volumes = {main: full, research: (BOOK / research).read_text(encoding="utf8")}
    anchors = {}
    for name, md in volumes.items():
        assert not re.search(r"<!--\s*(FIG|EXPLORE|WORKED|PROOF|SOLUTION|PROBLEM)", md)
        names = re.findall(r'<a id="([^"]+)"', md)
        assert len(names) == len(set(names)), (name, Counter(names).most_common(2))
        anchors[name] = set(names)
        headings = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                    for h in re.findall(r"^#{1,6} (.+)$", md, re.M)}
        missing = set(re.findall(r"\]\(#([^)]+)\)", md)) - anchors[name] - headings
        assert not missing, (name, missing)
        assert md.count("<details>") == md.count("</details>")
        assert "](https://localsymmetry.github.io/hidden-information-book/" not in md
    assert all("chapter-" + str(i) in anchors[main] for i in range(1, 22))
    assert all("study-" + str(i) in anchors[research] for i in range(1, 15))
    # Preface shortcuts open the requested study at the top even if the browser
    # is still typesetting the rest of the continuous manuscript.
    preface = (BOOK / "00_PREFACE_AND_TOC.md").read_text(encoding="utf8")
    studies = re.findall(
        r"\]\(https://localsymmetry\.github\.io/hidden-information-book/study(\d\d)\.html\)",
        preface,
    )
    opening = full.partition("\n---\n")[0]
    assert studies and re.findall(r"\]\(companion/(\d\d)\.md\)", opening) == studies
    assert f"]({research})" in opening
    for n in studies:
        study = (BOOK / "companion" / f"{n}.md").read_text(encoding="utf8")
        assert study.startswith(f"# Study {int(n)} · "), n
    assert all("practice-" + p in anchors[main] for p in ("i", "ii", "iii", "iv", "v", "vi"))
    assert len([k for k in anchors[main] if k.startswith("problem-")]) == 24
    sources = [*(BOOK / name for name in volumes), ROOT / "README.md",
               ROOT / "labs" / "README.md", ROOT / "formal" / "NEON.md",
               ROOT / "labs" / "chapter18" / "README.md",
               *sorted((ROOT / "labs" / "attribution").glob("*.md"))]
    for p in sources:
        for href in re.findall(r"\]\(([^)\s]+)\)", p.read_text(encoding="utf8")):
            if href.startswith("https://localsymmetry.github.io/hidden-information-book/"):
                local = urlsplit(href.split("/hidden-information-book/", 1)[1])
                path = SITE / (local.path or "index.html")
                assert path.is_file(), (p.name, href)
                if local.fragment:
                    assert unquote(local.fragment) in pages[path].ids, (p.name, href)
                continue
            url = urlsplit(href)
            if not url.scheme and not url.netloc and url.path:
                target = (p.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), href
                if target.name in anchors and url.fragment:
                    assert url.fragment in anchors[target.name], href
                if target in pages and url.fragment:
                    assert unquote(url.fragment) in pages[target].ids, href

    # The proof index is shared. Every result has exactly one status link
    # both at the statement online and in the appropriate printed source.
    expected = {key: value[0] for key, value in editions.proof_index().items()}
    status_link = re.compile(r'<a class="proof-status" href="theorems.html#[^"]+" '
                             r'data-result="([^"]+)">Lean · ([^<]+)</a>')
    web_statuses = []
    for p in pages:
        text = p.read_text(encoding="utf-8")
        web_statuses.extend(status_link.findall(text))
    assert len(web_statuses) == len(expected) and dict(web_statuses) == expected
    printed = []
    for md in volumes.values():
        for block in re.findall(r"^> (?:\*\*Theorem |\*\*The Gaussian family rule).*"
                                r"(?:\n>[^\n]*)*", md, re.M):
            match = re.match(r"^> \*\*Theorem (\d+\.\d+)\b", block)
            key = match[1] if match else "U.5"
            assert block.count("> [Lean · ") == 1 and f"> [Lean · {expected[key]}](" in block, key
            printed.append(key)
    assert Counter(printed) == Counter(expected.keys())
    assert set(expected) == {"U.5"} | set(re.findall(r"\[Theorem (\d+\.\d+)\]",
                                                 (BOOK / "reference" / "THEOREMS.md").read_text(), re.M))

    actual = {f"{p.name}#{key}": dest for p, page in pages.items() for key, dest in page.redirects.items()}
    assert actual == editions.BOOKMARKS
    assert not set(actual) & set(actual.values()), "Chained redirects"
    full = "\n".join(volumes.values())
    all_ids = []
    for prefix, filename, count, numbers, nfig, labs in (
        ("ch", main, 21, 18, 33, "abcdefhi"), ("study", research, 14, 27, 9, "g"),
    ):
        group = {p.name: pg for p, pg in pages.items() if re.fullmatch(prefix + r"\d\d\.html", p.name)}
        assert len(group) == count
        ids = [k for pg in group.values() for k in pg.ids if k not in pg.redirects]
        all_ids.extend(ids)
        theorems = [k for k in ids if re.fullmatch(r"theorem-\d+-\d+", k)]
        assert len(theorems) == len(set(theorems)) == numbers
        assert set(theorems) == {k for k in anchors[filename] if k.startswith("theorem-")}
        assert len([k for k in ids if k.startswith("fig-")]) == nfig
        lab_ids = sorted(k for k in ids if re.fullmatch(r"lab-[a-i]", k))
        assert lab_ids == [f"lab-{k}" for k in labs]
        assert set(lab_ids) <= anchors[filename] and volumes[filename].count("```python") == len(labs)
    for n, number in [(14, 2), (15, 1), (18, 2)]:
        ch = pages[SITE / f"ch{n:02}.html"]
        assert {k for k in ch.ids if k.startswith("theorem-") and k not in ch.redirects} == {f"theorem-{n}-{number}"}
    anchors = anchors[main] | anchors[research]
    theorem_ids = [k for k in all_ids if re.fullmatch(r"theorem-\d+-\d+", k)]
    assert len(theorem_ids) == len(set(theorem_ids)) == 45
    cited = {urlsplit(link).fragment for link in pages[SITE / "theorems.html"].paths}
    assert set(theorem_ids) == {s for s in cited if s.startswith("theorem-")}
    assert all(any(k.startswith("fig-") for k in pg.ids if k not in pg.redirects)
               for p, pg in pages.items() if re.fullmatch(r"ch\d\d\.html", p.name))

    figures = [e for e in idx if "#fig-" in e["slug"]]
    assert len(figures) == 42
    assert sum(e["subtitle"] == "Interactive figure" for e in figures) == 23
    targets = [href for href in pages[SITE / "figures.html"].paths if "#fig-" in href]
    assert targets[1:] == [e["slug"] for e in figures]
    nums = Counter()
    for e in figures:
        page, key = e["slug"].split("#fig-")
        n = editions.studies()[int(page[5:7])-1]["num"] if page.startswith("study") else int(page[2:4])
        nums[n] += 1
        assert e["title"].startswith(f"Figure {n}.{nums[n]} · "), e["title"]
        assert f"figure-{key}" in anchors
        assert f"](figures/{key}.png)" in full
        assert (BOOK / "figures" / (key + ".png")).read_bytes().startswith(b"\x89PNG")
    assert len(re.findall(r"^!\[", full, re.M)) == len(figures)
    assert not re.search(r"\u2014|&mdash;|&#(?:8212|x2014);", full, re.I)
    for f in pages:
        text = f.read_text(encoding="utf8")
        if f == SITE / editions.ATLAS:
            # The pinned atlas uses two literal code points in JavaScript, one
            # as a table placeholder and one for punctuation normalization.
            # Every other character still goes through the book's check.
            for expr in ("r.path||'\u2014'", "replace(/[–\u2014-]/g,' ')"):
                assert text.count(expr) == 1 and text.rfind("<script", 0, text.index(expr)) > text.rfind("</script>", 0, text.index(expr))
                text = text.replace(expr, "", 1)
        assert not re.search(r"\u2014|&mdash;|&#(?:8212|x2014);", text, re.I), (
            f.name
        )
    print("21 illustrated chapters, 14 research studies, 42 figures, 45 theorems, 46 Lean labels, 9 labs and 24 problems checked")


def check():
    problems = []
    pages = {p.resolve(): Links(p) for p in SITE.rglob("*.html")}
    atlas = SITE / editions.ATLAS
    pages[atlas].ids.extend(atlas_routes(atlas.read_bytes()))
    assert editions.atlas_reading().strip() in (SITE / editions.CONTENTS).read_text(encoding="utf8")
    for start in ("index.html", "companion.html"):
        assert editions.ATLAS in pages[SITE / start].paths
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
    assert sum(row["slug"] == editions.ATLAS for row in idx) == 1
    for entry in idx:
        route(SITE / "index.html", entry["slug"])
    full = (BOOK / "BOOK_HIDDEN_INFORMATION_COMPLETE.md").read_text(encoding="utf8")
    assert len(re.findall("^## Chapter [0-9]+ ", full, re.M)) == 21
    assert len(list(SITE.glob("part*-problems.html"))) == 6
    assert full.count("#### Problem ") == 24
    assert sum(1 for _ in SITE.glob("guide[0-9][0-9].html")) == 21
    check_manuscript(full, pages, idx)
    # Keep the living compute directory discoverable in both editions.
    assert editions.COMPUTE_ACCESS in pages[SITE / "index.html"].paths
    assert "companion.html#research-access-and-funding" in pages[SITE / "index.html"].paths
    assert "research-access-and-funding" in pages[SITE / "companion.html"].ids
    assert editions.COMPUTE_ACCESS in pages[SITE / "companion.html"].paths
    assert editions.COMPUTE_ACCESS in full
    assert editions.COMPUTE_ACCESS in (BOOK / "RESEARCH_COMPANION.md").read_text(encoding="utf8")
    assert editions.COMPUTE_ACCESS in (ROOT / "README.md").read_text(encoding="utf8")
    claims = json.loads((SITE / "evidence.json").read_bytes())["claims"]
    assert len(claims) == len({c["claim_id"] for c in claims}) == 25
    for c in claims:
        assert c["claim_id"] in full and c["status"].strip(), c["claim_id"]
        locations = [f"ch{int(c['chapter']):02d}.html#"] + [
            s["slug"] + "#" for s in editions.studies() if s["num"] == int(c["chapter"])]
        assert c["section"].startswith(tuple(locations)), c["section"]
        route(SITE / "evidence.html", c["section"])
        if c.get("source"):
            assert (ROOT / c["source"]).is_file(), c["source"]
    retired = json.loads((SITE / "evidence.json").read_bytes())["withdrawn"]
    assert [entry["claim_id"] for entry in retired] == ["LOOP-PQ4-27B-006"]
    assert not {e["claim_id"] for e in retired} & {c["claim_id"] for c in claims}
    for item in retired:
        route(SITE / "evidence.html", item["section"])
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
