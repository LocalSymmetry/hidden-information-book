"""Verify the destinations and physical pages of an exported print edition."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import fitz


def check_book(path):
    index = json.loads((Path(__file__).resolve().parents[1] / "docs" / "search-index.json").read_bytes())
    expected = {entry["title"] for entry in index if re.search(r"#(?:fig-|theorem-)", entry["slug"])}
    with fitz.open(path) as doc:
        assert not doc.is_repaired and not doc.is_encrypted
        assert doc.metadata["title"].startswith("Hidden Information")
        toc = doc.get_toc(simple=False)
        figures, theorems, parts = {}, {}, []
        entries, page_text, links = [], [], []
        counts = Counter()
        for number, page in enumerate(doc, start=1):
            assert page.rect == fitz.Rect(0, 0, 612, 792), number
            text = page.get_text()
            assert len(text.strip()) > 45 and not re.search(r"[\x00\ufffd\u2014]", text), number
            page_text.append(" ".join(text.split()))
            counts["solutions"] += text.count("Worked solution")
            if number > 2:
                assert str(number) in text.splitlines()[-7:], ("folio", number)
                check_typesetting(number, page)
            actions = page.get_links()
            links.append(actions)
            for action in actions:
                box = action["from"]
                assert box in page.rect and not box.is_empty, (number, action)
                if action["kind"] == fitz.LINK_GOTO:
                    assert 0 <= action["page"] < len(doc) and action["to"] in page.rect, (number, action)
                    counts["internal"] += 1
                else:
                    assert action["kind"] == fitz.LINK_URI, action
                    href = urlsplit(action["uri"])
                    assert href.scheme in ("https", "http", "mailto") and href.hostname not in {
                        "127.0.0.1",
                        "localhost",
                        "book.invalid",
                    }, action
                    counts["external"] += 1
            if number > 2:
                assert any(l.get("page") == 2 and l["from"].y0 > 740 for l in actions), (
                    "contents",
                    number,
                )

        for level, title, number, dest in toc:
            assert 1 <= number <= len(doc) and dest["page"] == number - 1, title
            assert 0 <= dest["to"].y <= 792 and not re.search(r"[\u2014\ufffd]", title)
            if level == 1 and re.match(r"Part [IVX]+ ·", title):
                parts.append(number)
            counts["chapters"] += bool(re.match(r"Chapter \d+ ·", title))
            counts["problems"] += bool(re.match(r"Problem \d+\.\d+", title, re.I))
            if re.match(r"(?:Figure|Theorem) \d+\.\d+", title):
                label = title.split(" · ", 1)[0]
                entries.append(title)
                assert label in page_text[number - 1], (label, number)
                table = figures if title.startswith("Figure") else theorems
                table[label] = number
        assert set(entries) == expected and len(entries) == len(expected)
        assert len(parts) == 6 and counts["chapters"] == 21
        assert counts["problems"] == counts["solutions"] == 24, counts
        assert len(theorems) == 44 and len(figures) == 41
        assert set(figures.values()) <= {l.get("page", -1) + 1 for n in parts for l in links[n - 1]}
        preface = next(n for _, title, n, _ in toc if title == "Preface")
        first, second = page_text[preface - 1 : preface + 1]
        for phrase in ("Why this book exists", "Tuesday afternoon", "Four reading tracks", "How to use this book"):
            assert phrase in first, phrase
        for phrase in ("What can you afford to forget?", "Monday", "Tuesday", "Five questions to take back to work"):
            assert phrase in second, phrase
        targets = {link.get("page", -1) + 1 for link in links[preface - 1]}
        assert {figures["Figure " + key] for key in ("1.1", "12.1", "17.1", "20.1")} <= targets
        assert "A set of readings for Figure 8.3" in page_text[figures["Figure 8.3"]]
        assert "Index of terms" in page_text[-1]
        glossary = [l for actions in links[-2:] for l in actions if l["from"].y0 < 735]
        assert len(glossary) == 122 and all(0 < l["page"] < len(doc) - 2 for l in glossary)
        print(
            f"PASS {len(doc)} pages, {len(toc)} bookmarks, {counts['internal']} internal destinations "
            f"and {counts['external']} external link annotations"
        )
        print(
            "PASS 21 chapters, 24 solutions, all figures and theorem targets, 122 term links and page bounds"
        )


def check_typesetting(number, page):
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            x, y, right, bottom = line["bbox"]
            body = "".join(span["text"] for span in line["spans"]).strip()
            if y < 50 or y > 736 or not body:
                continue
            # Include a small allowance for italic overhang and list markers.
            assert x >= 60 and right <= 547 and bottom <= 742, (number, line["bbox"], body[:50])
            if x < 89 and body[0] in ",.;:?!":
                assert re.match(r"[.,:]\d|\.\.\.", body), ("stray punctuation", number, body[:60])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    check_book(ap.parse_args().path)
