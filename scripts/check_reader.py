"""Offline structural regression tests for the book and its recorded examples."""
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import json
import re


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'
BOOK = ROOT / 'book'


class Links(HTMLParser):
    def __init__(self, f):
        super().__init__()
        self.ids = []
        self.paths = []
        self.feed(f.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, name, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.append(a['id'])
        for key in ('src', 'href', 'poster'):
            if a.get(key):
                self.paths.append(a[key])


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
        bad = [item for item,n in Counter(page.ids).items() if n>1]
        if bad:
            problems.append(f"{f.name} duplicate ids {bad}")
        for href in page.paths:
            route(f, href)

    search = (SITE / 'search-index.json').read_text(encoding='utf-8')
    assert (SITE / "assets/local-index.js").read_text(encoding="utf8") == "window.localBookIndex=" + search + ";\n"
    idx = json.loads(search)
    for entry in idx:
        route(SITE / 'index.html', entry['slug'])
    full = (BOOK / 'BOOK_HIDDEN_INFORMATION_COMPLETE.md').read_text(encoding='utf8')
    assert len(re.findall('^## Chapter [0-9]+ ',full,re.M)) == 21
    assert len(list(SITE.glob('part*-problems.html'))) == 6
    assert full.count('#### Problem ') == 24
    assert sum(1 for _ in SITE.glob('guide[0-9][0-9].html')) == 21
    for claim in json.loads((SITE / 'evidence.json').read_bytes())['claims']:
        if 'section' in claim and isinstance(claim['section'], str) and '.html#' in claim['section']:
            route(SITE / 'evidence.html', claim['section'])
    for issue in problems:
        print(issue)
    print(len(pages), 'pages,', count, 'internal references,', len(idx), 'search destinations,', len(problems), 'issues')
    assert not problems


if __name__ == '__main__':
    check()
