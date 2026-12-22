"""Vector plates, running heads and navigation for the print edition."""

import re
from io import BytesIO
from math import cos, pi, sin
from pathlib import Path

import fitz
from reading_nav import list_figures, preview
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

TYPE = Path(__file__).resolve().parent / "vendor" / "type"
W, H = 612, 792
L, R = 67.5, 544.5
INK, GREEN, VIOLET = "#0c292e", "#005c56", "#7046a0"
GREY, LIGHT, GOLD = "#3c545a", "#b9cdcb", "#e4b500"
BLUE, PAPER = "#eaf4f2", "#faf9f3"
ROMAN, BOLD, ITALIC = "STIX", "STIX-Semibold", "STIX-Italic"
SERIES = "LocalSymmetry · Gnomon Research Series"
PART_BRIEF = (
    "Data and representation",
    "Reliable measurements",
    "Activation geometry",
    "Learning and evidence",
    "Model changes",
    "Transformer memory",
)
REFERENCES = (
    ("appendix.html", "Calculations, notation and evidence"),
    ("theorems.html", "Theorems and proof checks"),
    ("evidence.html", "Experiments and measurements"),
    ("negative-results.html", "Failed predictions and counterexamples"),
    ("sources.html", "Sources and contributions"),
    ("glossary.html", "Index of terms"),
)
STUDY_NOTES = (
    ("feature-roles.html", "Research note on feature roles"),
    ("records.html", "Notes on the recorded experiments"),
)


def register_fonts():
    for name, variant in ((ROMAN, "Regular"), (ITALIC, "Italic"), (BOLD, "SemiBold")):
        pdfmetrics.registerFont(TTFont(name, str(TYPE / f"STIXTwoText-{variant}.ttf")))


def measure(s, size, face=ROMAN):
    return pdfmetrics.stringWidth(s, face, size)


def lines(s, size, face, max_width):
    current = ""
    for word in s.split():
        longer = (current + " " + word).strip()
        if measure(longer, size, face) > max_width:
            yield current
            current = word
        else:
            current = longer
    if current:
        yield current


def diagram_svg(key):
    picture = preview(key).replace(
        "<svg ", '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="40" '
    )
    for var, ink in (
        ("green", GREEN),
        ("violet", VIOLET),
        ("yellow", GOLD),
        ("rule", LIGHT),
        ("slate", GREY),
        ("ink", INK),
    ):
        picture = picture.replace(f"var(--{var})", ink)
    picture = picture.replace("currentColor", INK)
    with fitz.open(stream=picture.encode("utf8"), filetype="svg") as drawing:
        return drawing.convert_to_pdf()


class Plates:
    """Coordinates run down the page, in points, like the browser link boxes."""

    running_parts = PART_BRIEF
    running_title = "Hidden Information"
    item_label = "CHAPTER"

    def __init__(self, sections, targets, chapters, terms):
        register_fonts()
        self.stream = BytesIO()
        self.c = Canvas(
            self.stream, pagesize=(W, H), pageCompression=1, invariant=1, initialFontName=ROMAN
        )
        self.sections, self.targets = sections, targets
        self.chapters, self.terms = chapters, terms
        self.links, self.previews = [], []
        self.page = 0

    def label(self, x, y, s, size=11, face=ROMAN, color=INK, align="left", track=0):
        line_width = measure(s, size, face) + max(0, len(s) - 1) * track
        if align == "right":
            x -= line_width
        elif align == "center":
            x -= line_width / 2
        assert x > 15 and x + line_width < W - 15, (x, y, s, line_width)
        label = self.c.beginText(x, H - y)
        label.setFillColor(HexColor(color))
        label.setFont(face, size)
        label.setCharSpace(track)
        label.textOut(s)
        self.c.drawText(label)
        return line_width

    def para(self, x, y, message, size=12, step=17, max_width=450, face=ROMAN, color=INK):
        for s in lines(message, size, face, max_width):
            self.label(x, y, s, size, face, color)
            y += step
        return y

    def rule(self, x0, y0, x1, y1, color=LIGHT, weight=0.55, dashed=None):
        self.c.saveState()
        self.c.setLineWidth(weight)
        self.c.setStrokeColor(HexColor(color))
        if dashed:
            self.c.setDash(dashed)
        self.c.line(x0, H - y0, x1, H - y1)
        self.c.restoreState()

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def circle(self, x, y, r, color, fill=False, width=1):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(HexColor(color))
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, H - y, r, stroke=int(not fill), fill=int(fill))

    def link(self, x0, y0, x1, y1, to):
        assert x0 < x1 and y0 < y1 and x1 <= W and y1 <= H
        self.links.append((self.page, (x0, y0, x1, y1), to))

    def folio(self, to):
        return str(self.targets[to][0] + 1)

    def cover(self):
        self.rect(0, 0, W, H, PAPER)
        # Three similar squares form the Gnomon mark in the web edition.
        self.rect(L, 43, 19, 19, GREEN)
        self.rect(L, 50, 12, 12, PAPER)
        self.rect(L, 56, 6, 6, INK)
        self.label(L + 29, 58, "GNOMON RESEARCH SERIES", 10, BOLD, GREEN, track=1.28)
        self.label(R, 58, "PRACTITIONER BOOK   /   SECOND EDITION", 10, ROMAN, INK, "right", track=1)
        self.rule(L, 76, R, 76, GREEN, 0.9)
        self.label(L - 3, 151, "Hidden", 71, BOLD, INK, track=-1.35)
        self.label(L - 3, 216, "Information", 71, BOLD, INK, track=-1.35)
        self.label(L, 258, "What Data, Neural Networks, and Transformers", 21, ROMAN)
        self.label(L, 284, "Can and Cannot See", 21, ROMAN)
        # The exact signed pattern used in Figures 7.3, 8.3 and 9.1.
        x, y, radius = W / 2, 503, 151
        v = [(x + radius * cos(i * pi / 3), y - radius * sin(i * pi / 3)) for i in range(6)]
        self.circle(x, y, radius + 23, "#d3ded9", width=0.6)
        self.circle(x, y, radius, "#9eb6b4", width=1)
        self.circle(x, y, radius / 2, "#c4d1cd", width=0.6)
        for k in range(3):
            dx, dy = cos(k * pi / 3), -sin(k * pi / 3)
            self.rule(x - 201 * dx, y - 201 * dy, x + 201 * dx, y + 201 * dy, "#b8c9c7", 0.55, [3, 3])
        for k in range(36):
            dx, dy = cos(k * pi / 18), sin(k * pi / 18)
            self.rule(x + 174 * dx, y + 174 * dy, x + 180 * dx, y + 180 * dy, "#afc1be", 0.65)
        for offset, color in enumerate((GREEN, VIOLET)):
            vertices = [v[i + offset] for i in (0, 2, 4)]
            for a, b in zip(vertices, vertices[1:] + vertices[:1]):
                self.rule(*a, *b, PAPER, 7)
                self.rule(*a, *b, color, 2.6)
        self.circle(x, y, 4.2, INK, True)
        for k, (cx, cy) in enumerate(v):
            self.circle(cx, cy, 18, PAPER, True)
            self.circle(cx, cy, 15.3, (GREEN, VIOLET)[k % 2], True)
            self.rule(cx - 6, cy, cx + 6, cy, PAPER, 1.85)
            if k % 2 == 0:
                self.rule(cx, cy - 6, cx, cy + 6, PAPER, 1.85)
        self.rule(L, 715, R, 715, GREEN, 0.9)
        self.label(L, 743, "LocalSymmetry", 15, BOLD)
        self.label(R, 743, "2026", 13, ROMAN, GREEN, "right")
        self.link(75, 315, 535, 700, "ch08.html#fig-activation_atlas")

    def cover_question(self):
        self.label(L, 80, "THE COVER PROBLEM", 10.5, BOLD, GREEN, track=1.3)
        self.label(L, 124, "Can you tell the triangles apart?", 26.5, BOLD)
        self.para(
            L,
            157,
            "Place the six points on a circle of radius 1. Give each green vertex mass +1 "
            "and each violet vertex mass −1. Read the horizontal coordinate at each point. Replace "
            "negative readings by zero. What is the signed sum?",
            size=13.2,
            step=19,
            max_width=467,
        )
        # The two projected triples in parallel, before and after ReLU.
        for j, (color, name, vals, total) in enumerate(
            (
                (GREEN, "Green triangle", (-0.5, -0.5, 1), "1"),
                (VIOLET, "Violet triangle", (-1, 0.5, 0.5), "½ + ½ = 1"),
            )
        ):
            cx, y = L + 111 + 250 * j, 321
            self.label(cx, 261, name, 13, BOLD, color, "center")
            self.rule(cx - 103, y, cx + 103, y, INK, 0.8)
            for v, label in ((-1, "−1"), (-0.5, "−½"), (0, "0"), (0.5, "½"), (1, "1")):
                self.rule(cx + 90 * v, y - 4, cx + 90 * v, y + 4, INK, 0.8)
                self.label(cx + 90 * v, y + 21, label, 10, ROMAN, GREY, "center")
            for a in set(vals):
                for i in range(vals.count(a)):
                    self.circle(cx + 90 * a, y - 11 - 14 * i, 5.6, color, True)
            self.label(cx, 380, total, 18, BOLD, color, "center")
        self.para(
            L,
            420,
            "The two sums agree. Subtract them and you get zero. Would tilting the axis help? "
            "What if we squared the positive readings before we added them?",
            size=13.2,
            step=19,
            max_width=457,
        )
        for i, (dest, label) in enumerate(
            (
                ("ch07.html#fig-turn_triangles", "Try another angle"),
                ("ch08.html#fig-activation_atlas", "Compare twelve families of measurements"),
                ("ch08.html#fig-activation_reference", "Check what each family keeps"),
                ("ch09.html#fig-ray_wall", "Add a second ReLU layer"),
            )
        ):
            y = 497 + 25 * i
            self.label(L, y, label, 12.4, BOLD, GREEN)
            self.label(R, y, self.folio(dest), 12.4, ROMAN, INK, "right")
            self.link(L, y - 15, R, y + 5, dest)
            self.rule(L, y + 7, R, y + 7)
        self.rule(L, 625, R, 625, GREEN, 0.8)
        self.label(L, 647, SERIES, 11.4, BOLD)
        self.label(L, 665, "Second edition · Illustrated revision · December 2026", 10.5, ROMAN, GREY)
        self.label(
            L,
            683,
            "Text and figures licensed under CC BY 4.0. Code licensed under MIT.",
            10.5,
            ROMAN,
            GREY,
        )
        self.link(L, 671, 302, 686, "https://creativecommons.org/licenses/by/4.0/")
        self.link(
            302,
            671,
            500,
            686,
            "https://github.com/LocalSymmetry/hidden-information-book/blob/main/LICENSE",
        )
        self.label(L, 707, "localsymmetry.github.io/hidden-information-book/", 10.7, ROMAN, GREEN)
        self.link(L, 693, 366, 712, "https://localsymmetry.github.io/hidden-information-book/")
        self.link(L, 715, R, 752, "contents")
        self.label(R, 745, "Contents  ·  3", 10.8, ROMAN, INK, "right")

    def contents(self, second):
        self.label(L, 78, "Contents", 29, BOLD)
        self.label(R, 76, "II" if second else "I", 17, ITALIC, GREEN, "right")
        self.rule(L, 94, R, 94, INK, 0.85)
        y = 122
        if not second:
            for where, label in (
                ("cover-task", "The cover problem"),
                ("index.html", "Preface and reading tracks"),
            ):
                self.label(L, y, label, 12.3, ROMAN)
                self.label(R, y, self.folio(where), 12.3, ROMAN, INK, "right")
                self.link(L, y - 13, R, y + 4, where)
                y += 21
            y += 11
        for part in (4, 5, 6) if second else (1, 2, 3):
            chapters = [c for c in self.chapters if c["part_idx"] == part]
            first = chapters[0]
            to = f"part-{part}"
            num = first["part_num"].split()[-1]
            self.label(L, y, num, 13.8, BOLD, GREEN)
            h = first["part_title"]
            size = min(13.8, 419 / measure(h, 1, BOLD))
            self.label(L + 32, y, h, size, BOLD, GREEN)
            self.label(R, y, self.folio(to), 13, BOLD, GREEN, "right")
            self.link(L, y - 16, R, y + 5, to)
            y += 23 if second else 25
            for chapter in chapters:
                to = chapter["slug"]
                self.label(L + 2, y, str(chapter["num"]), 11, ROMAN, GREY)
                self.label(L + 32, y, chapter["title"], 11.65, ROMAN)
                self.label(R, y, self.folio(to), 11.65, ROMAN, INK, "right")
                self.link(L, y - 13, R, y + 4, to)
                y += 19.2 if second else 23.8
            to = f"part{part}-problems.html"
            self.label(L + 32, y, f"Part {num} problems and solutions", 11.6, ITALIC, GREY)
            self.label(R, y, self.folio(to), 11.65, ROMAN, INK, "right")
            self.link(L, y - 13, R, y + 4, to)
            y += 31 if second else 43
        if second:
            self.label(L, y, "Reference", 13.8, BOLD, GREEN)
            y += 21
            for dest, h in REFERENCES:
                self.label(L + 32, y, h, 11.65, ROMAN)
                self.label(R, y, self.folio(dest), 11.65, ROMAN, INK, "right")
                self.link(L, y - 13, R, y + 4, dest)
                y += 18
        else:
            self.rule(L, 637, R, 637, GREEN, 0.8)
            self.label(L, 662, "Looking for a picture?", 13.5, BOLD, GREEN)
            self.para(
                L,
                686,
                "Each part opens with a visual index. Follow a drawing to its worked example. "
                "The index of terms leads to the definitions and examples at the end of each chapter.",
                size=11.6,
                step=16.5,
                max_width=457,
            )
            self.link(L, 645, R, 674, "part-1")
            self.link(L, 688, R, 711, "glossary.html")
            self.label(L, 728, "Research companion   /   Fourteen studies and longer proofs online", 11.3, BOLD, GREEN)
            self.link(L, 716, R, 736, "companion.html")
        assert y < 735, y

    def part(self, number):
        group = [c for c in self.chapters if c["part_idx"] == number]
        first = group[0]
        self.label(L, 82, first["part_num"].upper(), 13, BOLD, GREEN, track=1.6)
        self.rule(L, 100, R, 100, INK, 0.9)
        y = self.para(L, 145, first["part_title"], 29, 32, 448, BOLD)
        intro = "\n".join(
            line
            for line in first["part_intro"].splitlines()
            if not line.startswith("# ") and line.strip() != "---"
        ).strip()
        intro = intro.replace("**", "")
        assert not re.search(r"[$`*]|\]\(", intro)
        y = self.para(L, y + 2, intro, 13.3, 18, 460)
        pictures = [
            (c["slug"] + "#fig-" + k, k, f.number, f.question)
            for c in group
            for k, f in list_figures(c["body_md"])
        ]
        # Keep a 30-point row for every diagram. Give the directory the
        # extra vertical space when a part has twelve drawings.
        intro_end = y
        y = min(max(intro_end + 33, 303), 669 - 12 - 30 * len(pictures))
        assert y >= intro_end + 12, (number, intro_end, len(pictures))
        self.label(L, y, "FIGURES IN THIS PART", 10, BOLD, GREEN, track=1.1)
        self.label(R, y, "PAGE", 9.25, ROMAN, GREY, "right", 0.8)
        self.rule(L, y + 12, R, y + 12, GREEN, 0.8)
        y += 12
        step = min((669 - y) / len(pictures), 81)
        assert step >= 30, (number, step)
        for dest, key, num, question in pictures:
            cy = y + step * 0.5
            self.previews.append((self.page, (L + 1, cy - 13, L + 42.6, cy + 13), key))
            self.label(L + 59, cy + 4, num, 11.8, BOLD, GREEN)
            self.label(L + 101, cy + 4, question, 12.3, ROMAN)
            self.label(R, cy + 4, self.folio(dest), 12, ROMAN, INK, "right")
            self.link(L, y + 1, R, y + step - 1, dest)
            self.rule(L, y + step, R, y + step)
            y += step
        for x, to, s in (
            (L, first["slug"], f"Chapter {first['num']}"),
            (L + 247, f"part{number}-problems.html", "Practice problems"),
        ):
            self.rule(x, 683, x + 230, 683, INK, 1)
            self.label(x, 707, s, 12, BOLD, INK)
            self.label(x + 230, 707, self.folio(to), 12, ROMAN, GREEN, "right")
            self.link(x, 682, x + 230, 716, to)

    def terms_page(self, offset):
        items = self.terms[62 * offset : 62 * (offset + 1)]
        self.label(L, 82, "Index of terms", 27, BOLD)
        self.label(
            R, 79, items[0][0][0].upper() + "  to  " + items[-1][0][0].upper(), 15, ITALIC, GREEN, "right"
        )
        self.rule(L, 95, R, 95, INK, 0.82)
        self.label(
            L, 118, "Each page number leads to a definition and a worked example.", 11.5, ROMAN, GREY
        )
        self.rule(306, 143, 306, 713, LIGHT, 0.55)
        half = (len(items) + 1) // 2
        for col, group in enumerate((items[:half], items[half:])):
            x = L + col * 253
            last = ""
            step = 562 / (half - 1)
            for j, (word, where) in enumerate(group):
                y = 147 + j * step
                first = word[0].upper()
                if first != last:
                    self.label(x, y, first, 10.6, BOLD, GREEN)
                    if j:
                        self.rule(x + 19, y - 12, x + 224, y - 12, LIGHT, 0.4)
                last = first
                size = min(11.2, 175 / measure(word, 1, ROMAN))
                self.label(x + 19, y, word, size)
                self.label(x + 224, y, self.folio(where), 10.8, ROMAN, GREEN, "right")
                self.link(x, y - 11, x + 224, y + 5, where)

    def frame(self, section, k):
        name = section["slug"]
        p = self.page + 1
        idx = section.get("part")
        if name in {"cover", "cover-task"}:
            return
        if section["kind"] == "unit":
            if k and idx:
                n = section.get("number", section.get("study"))
                if p % 2 == 1 and n:
                    left, right = f"{self.item_label} {n}", section["title"]
                else:
                    left, right = section["part_num"].upper(), self.running_parts[idx - 1]
            elif k:
                left, right = "HIDDEN INFORMATION", section["title"]
            else:
                left, right = "", ""
            if left:
                self.label(L, 37, left, 9, BOLD, GREEN, track=0.7)
                size = min(10, 337 / measure(right, 1, ITALIC))
                self.label(R, 37, right, size, ITALIC, GREY, "right")
                self.rule(L, 46, R, 46, LIGHT, 0.6)
        self.rule(L, 746, R, 746, LIGHT, 0.5)
        if p % 2:
            num_x = R
            self.label(num_x, 765, str(p), 11, BOLD, INK, "right")
            self.label(L, 765, self.running_title, 10, ITALIC, GREY)
            self.link(L, 748, L + 118, 774, "contents")
        else:
            num_x = L
            self.label(num_x, 765, str(p), 11, BOLD)
            self.label(R, 765, "LocalSymmetry", 10, ITALIC, GREY, "right")
            self.link(R - 108, 748, R, 774, "contents")
        if idx:
            for i in range(len(self.running_parts)):
                dx = 6 * (6 - len(self.running_parts))
                self.rect(272 + dx + i * 12, 758, 8, 3.6, GREEN if i == idx - 1 else LIGHT)
                self.link(270 + dx + i * 12, 749, 281.6 + dx + i * 12, 770, "part-" + str(i + 1))
        self.link(num_x - 15, 748, num_x + 15, 774, "contents")

    def draw(self):
        for s in self.sections:
            for offset in range(s["pages"]):
                if s["slug"] == "cover":
                    self.cover()
                elif s["slug"] == "cover-task":
                    self.cover_question()
                elif s["slug"] == "contents":
                    self.contents(offset > 0)
                elif s["kind"] == "part":
                    self.part(s["part"])
                elif s["slug"] == "glossary.html":
                    self.terms_page(offset)
                self.frame(s, offset)
                self.c.showPage()
                self.page += 1
        self.c.save()
        return self.stream.getvalue(), self.links, self.previews


class StudyPlates(Plates):
    """A second route through the book, starting with the read graph of Study 10."""

    running_parts = ("Sensor budgets", "Hidden signals", "Storage and edits", "Repeated computation")
    running_title = "Hidden Information · Research companion"
    item_label = "STUDY"

    def cover(self):
        self.rect(0, 0, W, H, PAPER)
        self.rect(L, 43, 19, 19, VIOLET)
        self.rect(L, 50, 12, 12, PAPER)
        self.rect(L, 56, 6, 6, INK)
        self.label(L + 29, 58, "GNOMON RESEARCH SERIES", 10, BOLD, VIOLET, track=1.28)
        self.label(R, 58, "SECOND EDITION", 10, ROMAN, INK, "right", track=1)
        self.rule(L, 76, R, 76, VIOLET, 0.9)
        self.label(L - 3, 151, "Hidden", 71, BOLD, INK, track=-1.35)
        self.label(L - 3, 216, "Information", 71, BOLD, INK, track=-1.35)
        self.label(L, 268, "Research companion", 30, ITALIC, VIOLET)
        x, y = W / 2, 499
        for r in (75, 145, 174):
            self.circle(x, y, r, "#cfcadc", width=.72)
        for k in range(48):
            dx, dy = cos(k * pi / 24), sin(k * pi / 24)
            self.rule(x + 174 * dx, y + 174 * dy, x + 180 * dx, y + 180 * dy, "#a79cb8", .75)
        # Each edge is a possible pair of reads. The gold mark selects (x, b).
        for k, variable in enumerate("abcdef"):
            dx, dy = cos((k - 1) * pi / 3), sin((k - 1) * pi / 3)
            cx, cy = x + 145 * dx, y + 145 * dy
            self.rule(x, y, cx, cy, GOLD if k == 1 else GREEN, 4.5 if k == 1 else 2)
            self.circle(cx, cy, 22, PAPER, True)
            self.circle(cx, cy, 19, GREEN, True)
            self.label(cx, cy + 6.8, variable, 23, ITALIC, PAPER, "center")
        self.circle(x, y, 35, PAPER, True)
        self.circle(x, y, 30, VIOLET, True)
        self.label(x, y + 8, "x", 30, ITALIC, PAPER, "center")
        self.rule(L, 715, R, 715, VIOLET, 0.9)
        self.label(L, 743, "LocalSymmetry", 15, BOLD)
        self.label(R, 743, "2026", 13, ROMAN, VIOLET, "right")
        self.link(L, 305, R, 696, "cover-task")

    def cover_question(self):
        self.label(L, 64, "THE COVER PROBLEM", 10, BOLD, VIOLET, track=1.3)
        self.rule(L, 78, R, 78, INK, .85)
        self.label(L, 124, "The sign comes last", 29, BOLD)
        self.para(L, 161, "A machine keeps seven real numbers in seven cells. One number is the "
                  "current balance x. The others are possible adjustments, a through f.",
                  13.3, 18)
        self.para(L, 217, "We ask for adjustment b. The machine reads two cells. Only then do we "
                  "tell it whether to add b or subtract it. What must those two readings reveal?", 13.3, 18)
        self.rect(L, 288, R - L, 121, BLUE)
        for pos, (label, reading) in enumerate((("Balance", "10"), ("Adjustment", "3"),
                                                ("Add", "13"), ("Subtract", "7"))):
            cx = L + (pos + .5) * (R-L) / 4
            if pos:
                self.rule(cx - (R-L)/8, 302, cx - (R-L)/8, 395, LIGHT)
            self.label(cx, 326, label, 12, ROMAN, GREY, "center")
            self.label(cx, 375, reading, 35, BOLD, (VIOLET, GREEN, INK, INK)[pos], "center")
        self.para(L, 450, "The same readings have to support 13 and 7. Their average recovers 10. "
                  "Half their difference recovers 3. A machine that can answer both questions "
                  "has enough information to recover both numbers.", 13.3, 18)
        self.para(L, 530, "The cover shows one solution. Every request reads the center and one "
                  "outer cell. Could a machine with a continuous encoding avoid having a common "
                  "center by storing mixtures? Study 10 takes up that question.", 13.3, 18)
        key = "study10.html#fig-read_graphs"
        self.label(L, 616, "Try the star, chain and triangle", 13.8, BOLD, GREEN)
        self.label(R, 616, self.folio(key), 13.8, ROMAN, GREEN, "right")
        self.link(L, 597, R, 622, key)
        self.rule(L, 653, R, 653, LIGHT)
        self.label(L, 677, "Text and figures licensed under CC BY 4.0. Code licensed under MIT.", 10.5, ROMAN, GREY)
        self.link(L, 661, 302, 681, "https://creativecommons.org/licenses/by/4.0/")
        self.link(302, 661, 500, 681, "https://github.com/LocalSymmetry/hidden-information-book/blob/main/LICENSE")
        self.label(L, 702, "localsymmetry.github.io/hidden-information-book/companion.html", 10.7, ROMAN, GREEN)
        self.link(L, 689, R, 705, "https://localsymmetry.github.io/hidden-information-book/companion.html")
        self.label(R, 745, "Contents  ·  3", 10.8, ROMAN, INK, "right")
        self.link(L, 718, R, 754, "contents")

    def contents(self, second):
        self.label(L, 72, "Contents", 29, BOLD)
        self.label(R, 71, "Research companion", 15, ITALIC, VIOLET, "right")
        self.rule(L, 88, R, 88, INK, .85)
        y = 115
        for dest, title in (("cover-task", "The cover problem"), ("companion.html", "How to read the studies")):
            self.label(L, y, title, 12.6)
            self.label(R, y, self.folio(dest), 12.6, ROMAN, INK, "right")
            self.link(L, y-14, R, y+4, dest)
            y += 21
        for group in range(1, 5):
            studies = [s for s in self.chapters if s["group"] == group]
            where = "part-" + str(group)
            y += 11
            self.label(L, y, studies[0]["roman"], 14, BOLD, VIOLET)
            self.label(L+32, y, studies[0]["group_title"], 14, BOLD, VIOLET)
            self.label(R, y, self.folio(where), 13, BOLD, VIOLET, "right")
            self.link(L, y-16, R, y+5, where)
            y += 24
            for study in studies:
                self.label(L+2, y, str(study["study"]), 11.6, ROMAN, GREY)
                self.label(L+32, y, study["title"], 12.1)
                self.label(R, y, self.folio(study["slug"]), 12.1, ROMAN, INK, "right")
                self.link(L, y-14, R, y+4, study["slug"])
                y += 21
        self.rule(L, y, R, y, LIGHT)
        for dest, title in (*STUDY_NOTES, ("glossary.html", "Index of terms")):
            y += 21
            self.label(L, y, title, 12.5, BOLD)
            self.label(R, y, self.folio(dest), 12.5, BOLD, INK, "right")
            self.link(L, y-14, R, y+4, dest)
        self.label(L, y+33, "Practitioner book online", 11.4, ITALIC, GREEN)
        self.link(L, y+19, L+140, y+38, "index.html")
        self.label(R, y+33, "Theorems and proof checks online", 11.4, ITALIC, GREEN, "right")
        self.link(R-183, y+19, R, y+38, "theorems.html")
        assert y + 38 <= 735, y

    def part(self, number):
        group = [s for s in self.chapters if s["group"] == number]
        first = group[0]
        self.label(L, 82, "PART " + first["roman"], 13, BOLD, VIOLET, track=1.6)
        self.rule(L, 100, R, 100, INK, .9)
        y = self.para(L, 145, first["group_title"], 29, 32, 462, BOLD)
        intro = (
            "Two families of sensors overlap in one direction. More measurements can make "
            "reconstruction possible while leaving the average squared error infinite. "
            "To decide where to buy another row, count which directions each family alone can see.",
            "A new reader restores a lost answer. Does the original model still use the "
            "information? Try transferring it to a second prompt. A second question about "
            "the same fact may reveal that only one answer moved.",
            "A change of coordinates can preserve every clean score yet change the cost of noise. "
            "The next studies ask what has to survive a write, a change of reader or one more command.",
            "A small edit can return through a shared block and undo its earlier effect. "
            "Compare a single pass, a sum over passes and the actual winning answer on the same examples.",
        )[number-1]
        y = self.para(L, y + 4, intro, 13.3, 18, 463) + 30
        pictures = [(s["slug"] + "#fig-" + k, k, f.number, f.question)
                    for s in group for k, f in list_figures(s["body_md"])]
        if pictures:
            self.label(L, y, "FIGURES IN THIS PART", 10, BOLD, VIOLET, track=1)
            self.label(R, y, "PAGE", 9.5, ROMAN, GREY, "right", .75)
            self.rule(L, y+12, R, y+12, VIOLET, .8)
            y += 12
            step = min(93, (649 - y)/len(pictures))
            for dest, key, num, question in pictures:
                cy = y + step * .5
                self.previews.append((self.page, (L+1, cy-13, L+42.6, cy+13), key))
                self.label(L+56, cy+4, num, 12, BOLD, VIOLET)
                self.label(L+99, cy+4, question, min(12.3, 345/measure(question,1,ROMAN)), ROMAN)
                self.label(R, cy+4, self.folio(dest), 12, ROMAN, INK, "right")
                self.link(L, y+1, R, y+step-1, dest)
                self.rule(L, y+step, R, y+step)
                y += step
        else:
            self.label(L, y, "WHICH FAMILY CAN MEASURE EACH DIRECTION?", 10, BOLD, VIOLET, track=.8)
            self.rule(L, y+12, R, y+12, VIOLET, .8)
            for j in range(3):
                self.label(L+193+100*j, y+46, f"Axis {j+1}", 12, BOLD, INK, "center")
            for i in range(2):
                row = y+88+56*i
                self.label(L, row+4, "Family " + "AB"[i], 13, BOLD)
                for j in range(3):
                    x = L + 193 + 100*j
                    hit = i <= j <= i+1
                    self.circle(x, row, 10, GREEN if hit else LIGHT, hit, width=1.45)
                    if hit:
                        self.rule(x-4, row, x+4, row, PAPER, 1.25)
                        self.rule(x, row-4, x, row+4, PAPER, 1.25)
                self.rule(L, row+28, R, row+28, LIGHT)
            self.para(L, y+208, "If we lose family A, the first axis disappears. If we lose B, "
                      "the third disappears. The second is visible to both. Which row counts "
                      "protect the estimate of the second coordinate?", 13.3, 18, 460)
        self.rule(L, 683, R, 683, INK, 1)
        self.label(L, 708, "Study " + str(first["study"]) + "   /   " + first["title"], 12, BOLD)
        self.label(R, 708, self.folio(first["slug"]), 12, ROMAN, GREEN, "right")
        self.link(L, 682, R, 716, first["slug"])
