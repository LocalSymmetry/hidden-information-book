"""Verify the destinations and physical pages of an exported print edition."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import fitz

from editions import proof_index


def check_book(path):
    index = json.loads((Path(__file__).resolve().parents[1] / "docs" / "search-index.json").read_bytes())
    with fitz.open(path) as doc:
        assert not doc.is_repaired and not doc.is_encrypted
        assert doc.metadata["title"].startswith("Hidden Information")
        research = "Research companion" in doc.metadata["title"]
        expected = {entry["title"] for entry in index if re.search(r"#(?:fig-|theorem-)", entry["slug"])
                    and entry["slug"].startswith("study") == research}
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
            counts["studies"] += bool(re.match(r"Study \d+ ·", title))
            counts["problems"] += bool(re.match(r"Problem \d+\.\d+", title, re.I))
            if re.match(r"(?:Figure|Theorem) \d+\.\d+", title):
                label = title.split(" · ", 1)[0]
                entries.append(title)
                assert label in page_text[number - 1], (label, number)
                table = figures if title.startswith("Figure") else theorems
                table[label] = number
        assert set(entries) == expected and len(entries) == len(expected)
        assert len(parts) == (4 if research else 6)
        assert counts["chapters"] == (0 if research else 21)
        assert counts["studies"] == (14 if research else 0)
        assert counts["problems"] == counts["solutions"] == (0 if research else 24), counts
        assert len(theorems) == (27 if research else 18) and len(figures) == (9 if research else 33)
        assert set(figures.values()) <= {l.get("page", -1) + 1 for n in parts for l in links[n - 1]}
        marks = re.findall(r"Lean · (?:Partly verified|On paper|Fully verified)", " ".join(page_text))
        assert len(marks) == len(theorems) + int(research), len(marks)
        # The companion opens with the unnumbered Gaussian rule. The remaining
        # statements occur in bookmark order, sometimes together on one page.
        labels = proof_index()
        expected_marks = ["Lean · " + labels["U.5"][0]] if research else []
        for title, number in theorems.items():
            mark = "Lean · " + labels[title.split()[1]][0]
            assert mark in page_text[number-1], title
            expected_marks.append(mark)
        assert marks == expected_marks, "The printed Lean labels differ from the proof index"
        if research:
            assert "Research companion" in page_text[0] and "The sign comes last" in page_text[1]
            assert "How to read the studies" in page_text[2]
            assert "Gaussian family rule" in " ".join(page_text)
            for _, name, n, _ in toc:
                if re.match(r"Study \d+ ·", name):
                    assert any(l.get("page") == n-1 for l in links[2]), name
        else:
            preface = next(n for _, title, n, _ in toc if title == "Preface")
            first, second, third = page_text[preface - 1:preface + 2]
            for phrase in ("Why this book exists", "Tuesday afternoon", "Four reading tracks", "How to use this book"):
                assert phrase in first, phrase
            for phrase in ("Who made this book", "What can you afford to forget?", "Monday", "Tuesday"):
                assert phrase in second, phrase
            assert "Five questions to take back to work" in second + third
            targets = {link.get("page", -1) + 1 for link in links[preface - 1]}
            assert {figures["Figure " + key] for key in ("1.1", "12.1", "17.1", "20.1")} <= targets
            assert "A set of readings for Figure 8.3" in page_text[figures["Figure 8.3"]]
        assert "Index of terms" in page_text[-1]
        tail = 1 if research else 2
        glossary = [l for actions in links[-tail:] for l in actions if l["from"].y0 < 735]
        assert len(glossary) == (20 if research else 102)
        assert all(0 < l["page"] < len(doc) - tail for l in glossary)
        print(
            f"PASS {len(doc)} pages, {len(toc)} bookmarks, {counts['internal']} internal destinations "
            f"and {counts['external']} external link annotations"
        )
        print(
            f"PASS {len(theorems)} theorems, {len(figures)} figures, {len(glossary)} term links, "
            f"{len(marks)} Lean labels, contents and page bounds"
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
