"""Scale drawings for the illustrated glossary. Units are in a 288 × 184 viewBox."""
from html import escape
from math import erf, exp, log, log2, sqrt, cos, tanh, pi

INK, GREEN, VIOLET, SLATE, PAPER, RULE, MIST, TINT = (
    f"var(--{s})" for s in ("ink", "green", "violet", "slate", "paper", "rule", "mist", "violet-tint"))
PALETTE = dict(zip((INK, GREEN, VIOLET, SLATE, PAPER, RULE, MIST, TINT),
                   ("#001A20", "#085550", "#7A4FB5", "#4C5B5F", "#FFFFFF", "#D1DBDD", "#F1F7F7", "#F1EBFE"),
                   strict=True))


def label(x, y, value, color=INK, size=16, anchor="middle"):
    s = escape(str(value)).replace("-", "−")
    return f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" fill="{color}" font-size="{size}">{s}</text>'


def path(d, color=INK, width=2, dashed=False):
    dash = ' stroke-dasharray="6 4"' if dashed else ''
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'


def line(x, y, u, v, *args):
    return path(f"M{x:g} {y:g}L{u:g} {v:g}", *args)


def dot(x, y, color=GREEN, r=4):
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}"/>'


def bar(x, y, width, height, color):
    return f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" fill="{color}"/>'


def arrow(x, y, u, v, color=SLATE):
    length = sqrt((u-x)**2+(v-y)**2)
    a, b = (u-x)/length, (v-y)/length
    return (line(x, y, u, v, color, 2) +
            path(f"M{u-8*a+4*b:g} {v-8*b-4*a:g}L{u:g} {v:g}L{u-8*a-4*b:g} {v-8*b+4*a:g}", color))


def chart(fn, xt, yt, name, second=None, other="", *, pins=(), xname="s"):
    """Both lines use the same coordinate transform. Positive y points up."""
    def X(x):
        return 42 + 228*(x-xt[0])/(xt[-1]-xt[0])

    def Y(y):
        return 142 - 110*(y-yt[0])/(yt[-1]-yt[0])

    s = line(14, 12, 36, 12, GREEN, 3) + label(42, 17, name, GREEN, 15, "start")
    if second:
        s += line(152, 12, 174, 12, VIOLET, 3, True) + label(180, 17, other, VIOLET, 15, "start")
    for y in yt:
        s += line(42, Y(y), 270, Y(y), SLATE if y == 0 else RULE, 1)
        s += label(34, Y(y)+5, y, SLATE, 14, "end")
    for x in xt:
        s += line(X(x), 32, X(x), 142, SLATE if x == 0 else RULE, 1)
        s += label(X(x), 159, x, SLATE, 14)
    s += label(156, 178, xname, SLATE, 15)
    for j, f in enumerate((fn, second)):
        if f is None:
            continue
        points = []
        for i in range(161):
            x = xt[0]+(xt[-1]-xt[0])*i/160
            y = f(x)
            assert yt[0]-1e-7 <= y <= yt[-1]+1e-7, (name, x, y)
            points.append(f"{X(x):.1f} {Y(y):.1f}")
        color = VIOLET if j else GREEN
        s += path('M' + 'L'.join(points), color, 2.7, bool(j))
        for x in pins:
            s += dot(X(x), Y(f(x)), color)
    return s


def binary_entropy(p):
    return 0 if p == 0 or p == 1 else -p*log2(p)-(1-p)*log2(1-p)


def growth(t, a):
    return a*.01 / (.01+(a-.01)*exp(-2*a*t))


def curves():
    pm = (-2, -1, 0, 1, 2)
    unit = (0, .5, 1)
    rectifier_x, rectifier_y = (-4, -2, -1, 0, 1, 2), (-.5, 0, 1, 2)
    bounded_x = (-4, -2, -1, 0, 1, 2, 4)

    def relu(s):
        return max(0, s)

    def sigmoid(s):
        return 1/(1+exp(-s))

    return {
        "surprise": chart(lambda p: -log2(p), (.125, .25, .5, .75, 1), (0, 1, 2, 3), "Bits", xname="Probability"),
        "entropy": chart(binary_entropy, (0, .25, .5, .75, 1), unit, "Bits", xname="Chance of heads", pins=(.5,)),
        "relu": chart(relu, rectifier_x, rectifier_y, "ReLU(s)", pins=(-1, 1)),
        "sigmoid": chart(sigmoid, bounded_x, unit, "σ(s)", pins=(-1, 1)),
        "tanh": chart(tanh, bounded_x, (-1, 0, 1), "tanh(s)", pins=(-1, 1)),
        "silu": chart(lambda x:x*sigmoid(x), rectifier_x, rectifier_y, "SiLU(s)", pins=(-1, 1)),
        "gelu": chart(lambda x:x*(1+erf(x/sqrt(2)))/2, rectifier_x, rectifier_y, "GELU(s)", pins=(-1, 1)),
        "dilation": chart(tanh, pm, (-1, 0, 1), "tanh(s)", lambda x:tanh(2*x), "tanh(2s)"),
        "logwave": chart(lambda x:cos(2*pi*log2(x)), (1, 2, 4, 8), (-1, 0, 1), "cos(2π log₂ s)", pins=(1, 2, 4, 8)),
        "bias": chart(relu, (-1, 0, 1, 2, 3), (0, 1, 2, 3), "ReLU(s)", lambda s:relu(s-1), "ReLU(s − 1)"),
        "bend": chart(lambda x:x*x, (-1, 0, 1), unit, "x²", lambda _:1, "Chord", pins=(-1, 0, 1), xname="x"),
        "tent": chart(lambda a:max(1-abs(a), 0), pm, unit, "Second difference", pins=(-1, 0, 1), xname="Hinge position"),
        "decay": chart(lambda t:exp(-t), (0, 1, 2, 3, 4, 5), unit, "λ = 1", lambda t:exp(-.1*t), "λ = 0.1", xname="Time"),
        "growth": chart(lambda t:growth(t,1), (0, 3, 6, 9, 12), (0, .2, .5, 1), "α = 1",
                        lambda t:growth(t,.2), "α = 0.2", xname="Time"),
        "softmax": chart(sigmoid, (-6, -3, 0, 3, 6), unit, "First probability", pins=(0,), xname="First score − second score"),
        "ridge": chart(lambda v:(6+2*v)/(1+v), (0, 1, 3, 5, 7), (2, 3, 4, 5, 6), "Fitted value",
                       lambda v:2, "Prior", pins=(1, 3), xname="Penalty λ"),
        "needles": chart(lambda s:1/(1+3*exp(-s)), (0, 2, 4, 6), (0,.25,.5,.75,1), "Selected probability",
                         pins=(0, log(9)), xname="Lead over three other scores"),
    }


def pair_rows(top, bottom, labels, operators=None):
    """Two routes through the same three stages."""
    s = "".join(label(x, 22, name, SLATE, 15) for x, name in zip((44, 144, 244), labels, strict=True))
    for y, row, color in ((63, top, GREEN), (133, bottom, VIOLET)):
        for x, val in zip((44, 144, 244), row, strict=True):
            s += bar(x-39, y-23, 78, 46, MIST if y==63 else TINT)
            s += label(x, y+6, val, color, 17)
            if x < 200:
                if operators:
                    s += label(x+50, y+6, operators[int(x > 100)], SLATE, 18)
                else:
                    s += arrow(x+41, y, x+57, y)
    return s


def columns(values, labels, *, caption="", other=None, names=None, split=1):
    """Column heights are proportional, always with a zero baseline."""
    s = label(144, 18, caption, SLATE) if caption else ""
    step = 268/len(values)
    gain = 96/max(max(values), max(other) if other else 0)
    if other:
        for x, color, name in zip((72,216), (GREEN,VIOLET), names, strict=True):
            s += label(x, 17, name, color)
    for i, name in enumerate(labels):
        x = 10+(i+.5)*step
        for j, vals in enumerate((values, other) if other else (values,)):
            w = step*(.31 if other else .58)
            mid = x+((j-.5)*(w+2) if other else 0)
            h = vals[i]*gain
            color = (GREEN, VIOLET)[j if other else int(i>=split)]
            s += bar(mid-w/2, 145-h, w, h, color)
            s += label(mid, 137-h, vals[i], color, 15)
        s += label(x, 170, name, size=15)
    return s + line(8, 145, 280, 145, SLATE, 1)


def tiles(x, y, rows, step=46):
    s = ""
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            color = VIOLET if "−" in str(val) else GREEN
            s += bar(x+step*j, y+step*i, step-2, step-2, color if val else MIST)
            s += label(x+step*(j+.5)-1, y+step*(i+.5)+5, val, PAPER if val else SLATE, 18)
    return s


def spread(a, b):
    s = ""
    for x, dims, color in ((69, a, GREEN), (219, b, VIOLET)):
        rx, ry = dims
        s += line(x-66, 85, x+66, 85, SLATE, 1) + line(x, 19, x, 151, SLATE, 1)
        s += f'<ellipse cx="{x}" cy="85" rx="{rx}" ry="{ry}" stroke="{color}" stroke-width="2.7" fill="none"/>'
        s += dot(x+rx, 85, color, 3) + dot(x, 85-ry, color, 3)
    return s + arrow(123, 14, 165, 14)


def solution(show_prior=False):
    s = line(30, 154, 218, 154) + line(30, 154, 30, 7)
    s += line(30, 22, 162, 154, GREEN, 2.6) + label(205, 74, "x + y = 6", GREEN)
    s += dot(96, 88) + label(134, 83, "(3, 3)") + label(30, 174, "0")
    s += label(224, 159, "x", SLATE, 16, "start") + label(14, 17, "y")
    if show_prior:
        return s + dot(52, 44, VIOLET) + label(92, 38, "(1, 5)", VIOLET)
    return (s + line(30, 154, 96, 88, VIOLET, 2.8) +
            path("M89 95l7 7 7 -7", SLATE, 1.3))


def illustrations():
    d = curves()
    d["totals"] = (label(66, 20, "Purchases", SLATE) + label(224, 20, "Total", SLATE)
        + label(66, 63, "2 + 8", GREEN, 22) + label(66, 145, "5 + 5", VIOLET, 22)
        + arrow(103, 56, 188, 90, GREEN) + arrow(103, 137, 188, 103, VIOLET)
        + bar(196, 72, 56, 48, MIST) + label(224, 104, 10, INK, 23))
    d["buckets"] = ''.join(bar(18, 9+i*43, 252, 39, MIST if i%2==0 else TINT)
        + label(33, 34+i*43, f"{i} "+("one" if i==1 else "ones"), INK, 16, "start")
        + label(183, 34+i*43, "   ".join(f"{n:03b}" for n in range(8) if n.bit_count()==i), GREEN)
        for i in range(4))
    d["margins"] = (label(52,81,"Soup", SLATE, 15, "end") + label(52,129,"Salad", SLATE, 15, "end"))
    for x, n in ((60, 2), (180, 0)):
        d["margins"] += (tiles(x,52,[[n,2-n],[2-n,n]],48) + label(x+23, 39, "Cash", size=15)
                         + label(x+71, 39, "Card", size=15) + label(x+47, 170, f"Soup in cash · {n}", size=15))
    d["cycle"] = (tiles(96,44,[["+1","−1"],["−1","+1"]],48)
        + label(144, 26, "Cell changes") + label(144, 165, "Both columns sum to 0")
        + label(232, 74, "→ 0") + label(232, 122, "→ 0"))
    d["reverse"] = chart(lambda t:3*t-1,(1,2,3),(2,5,8),"Forward",lambda t:11-3*t,"Reverse",pins=(1,2,3),xname="Position")
    d["weights"] = pair_rows(("2 × 1", "5 × 2", "12"), ("5 × 1", "2 × 2", "9"), ("First", "Second", "Sum"), ("+", "="))
    d["private"] = (label(68, 24, "Last bit 0") + label(219, 24, "Last bit 1")
        + bar(6, 49, 125, 72, MIST) + bar(157, 49, 125, 72, TINT)
        + label(43, 93, "00", GREEN, 23) + label(94, 93, "10", GREEN, 23)
        + label(219, 93, "01", VIOLET, 23)
        + label(68, 153, "1 bit left") + label(219, 153, "0 bits left"))
    d["hamming"] = label(144, 28, "One bit per step")
    for i, word in enumerate(("000","010","110","111")):
        x = 39 + i*70
        d["hamming"] += bar(x-24, 66, 48, 41, TINT if i==1 else MIST) + label(x, 93, word, INK, 19)
        d["hamming"] += label(x, 135, i, GREEN)
        if i<3:
            d["hamming"] += arrow(x+25, 86, x+44, 86)
    d["hamming"] += label(144, 163, "Distance from 000", SLATE)
    d["checks"] = (label(104, 24, "First check fails", VIOLET) + path("M65 60V39H144V60", VIOLET)
        + path("M144 122V143H223V122", GREEN) + label(182, 168, "Second check fails", GREEN)
        + ''.join(bar(42+79*i, 68, 46, 46, TINT if val else MIST)+label(65+i*79, 98, val, INK, 21)
                  for i, val in enumerate((0,1,0))))
    d["ellipse"] = spread((31,31),(62,6.2)) + label(69, 173, "Unit circle") + label(219, 173, "Semiaxes 2, 0.2")
    d["shortest"] = solution()
    d["ray"] = (label(145, 28, "Signed weight", SLATE) + arrow(23, 98, 275, 98)
        + dot(23, 98, SLATE) + label(23, 128, 0) + label(145, 163, "Position", SLATE))
    for i, val in enumerate((1,-2,1), 1):
        x = 23+i*70
        color = GREEN if val > 0 else VIOLET
        d["ray"] += dot(x, 98, color, 6) + label(x, 73, f"{val:+}", color, 20) + label(x, 128, i)
    d["ring"] = (f'<circle cx="144" cy="76" r="66" fill="none" stroke="{SLATE}" stroke-width="1.2"/>'
        + f'<circle cx="144" cy="76" r="33" fill="none" stroke="{SLATE}" stroke-width="1.2"/>'
        + line(45,76,243,76,SLATE,1) + label(144, 171, "Radius 1 inside radius 2", SLATE))
    for i, val in enumerate((1,-2,2,-2,1), -2):
        x = 144+i*33
        d["ring"] += dot(x, 76, GREEN if val > 0 else VIOLET, 14) + label(x,81,f"{val:+}",PAPER,15)
    d["antipodes"] = ""
    for x, a, b in ((71, 1, 3), (217, 3, 1)):
        d["antipodes"] += (f'<circle cx="{x}" cy="69" r="49" stroke="{SLATE}" stroke-width="1.5" fill="none"/>'
            + line(x-49, 69, x+49, 69, SLATE) + dot(x,69,INK,3)
            + dot(x-49,69,VIOLET,15) + dot(x+49,69,GREEN,15)
            + label(x-49,75,a,PAPER) + label(x+49,75,b,PAPER)
            + label(x,143, f"Sum  {a+b}") + label(x,168, f"Right − left  {b-a}", GREEN))
    d["ridges"] = (path("M42 15V158H240",SLATE,1.4) + label(27, 24, "y") + label(256, 164, "x")
        + line(42,118,82,158,RULE) + line(42,78,122,158,RULE) + line(42,38,162,158,GREEN,3)
        + dot(82,78,VIOLET,5) + dot(122,118,VIOLET,5)
        + label(102, 70, "(1, 2)", VIOLET, 15, "start") + label(142, 110, "(2, 1)", VIOLET, 15, "start")
        + label(202, 33, "x + y = 3", GREEN))
    d["lift"] = (path("M44 15V142H268", SLATE, 1.4) + line(44,54,263,54,SLATE,1.3,True)
        + line(44,142,132,54,GREEN,2.5) + line(44,142,220,54,VIOLET,2.5)
        + label(24,59,1) + label(44,165,0))
    for x,i,c in ((132,1,GREEN),(220,2,VIOLET)):
        d["lift"] += (line(x,54,x,142,SLATE,1,True) + dot(x,54,c,5) + dot(x,142,SLATE)
            + label(x,34,f"({i}, 1)", c) + label(x,165,i))
    d["angles"] = (arrow(56,134,56,31,VIOLET) + arrow(56,145,244,145,INK)
        + arrow(56,134,191,134,GREEN) + dot(56,134,INK)
        + label(71, 30, "Perpendicular · 0", VIOLET, 16, "start")
        + label(134,116,"Parallel · 1",GREEN) + label(219,167,"Target"))
    d["outliers"] = ""
    for y, frac, caption in ((49,.01,"1% of observations"),(128,100/100.99,"99.02% of second moment")):
        d["outliers"] += (bar(14,y,260,26,MIST)+bar(14,y,260*frac,26,VIOLET)
                          +label(14,y-12,caption,VIOLET,16,"start"))
    d["fidelity"] = columns([100,80,64,51.2,40.96], ["Start",1,2,3,4],caption="Alignment retained (%)")
    d["overwrite"] = pair_rows(("7","Keep","7"),("7","Write 3","3"),("Start","Step","End"))
    d["whiten"] = spread((60,20),(35,35)) + label(69,173,"Before · 3 to 1") + label(219,173,"After · 1 to 1")
    d["cube"] = (line(24,81,266,81,SLATE,1) + line(144,19,144,143,SLATE,1)
        + label(144,172,"Horizontal position is x³", SLATE,15))
    for x in (-2,-1,1,2):
        xx,yy = 144+x**3*14,81-x*29
        shift = {-2: 25, -1: -35, 1: 33, 2: -26}[x]
        d["cube"] += dot(xx,yy, GREEN, 5) + label(xx+shift, yy+(-12 if x<0 else 22), f"({x**3}, {x})", GREEN, 15)
    d["gauge"] = pair_rows((3,12,3),(3,3,3),("Input","Hidden","Output"))
    d["grams"] = (label(71, 31, "Perpendicular") + label(217, 31, "Identical")
        + tiles(25, 47, [[1, 0], [0, 1]]) + tiles(171, 47, [[1, 1], [1, 1]])
        + label(71, 164, "Dot product 0", SLATE) + label(217, 164, "Dot product 1", SLATE))
    d["unfold"] = label(82,21,"Row index",SLATE) + label(195,21,"Third axis",SLATE)
    for i, ij in enumerate(("00","01","10","11")):
        d["unfold"] += label(82, 49+36*i, ij) + arrow(102,43+36*i,128,43+36*i)
        d["unfold"] += tiles(142, 27+36*i, [[1+i*3,2+i*3,3+i*3]], 35)
    d["write"] = pair_rows(("10","00",0),("01","01",1),("Bits","Slot 1 ← 0","Count"))
    d["width"] = columns([16,7,5], ["Degree 1","Degree 2","Degree 4"], caption="Stored coordinates")
    d["routing"] = ""
    for a,b,u,v in ((36,146,72,86),(108,146,72,86),(180,146,216,86),(252,146,216,86),
                    (72,86,144,26),(216,86,144,26)):
        d["routing"] += line(a,b,u,v,SLATE)
    for x,y,val in ((36,146,-1),(108,146,1),(180,146,1),(252,146,-1),
                    (72,86,-1),(216,86,-1),(144,26,1)):
        d["routing"] += dot(x,y,GREEN if val>0 else VIOLET,19) + label(x,y+6,f"{val:+}",PAPER,18)
    d["stair"] = (line(21,92,267,92,SLATE,1) + line(144,13,144,164,SLATE,1)
        + path("M21 148H103M103 92H185M185 36H267",GREEN,3)
        + label(12,153,"−2",SLATE,14) + label(12,97,0,SLATE,14) + label(12,41,2,SLATE,14)
        + label(103,177,"−1") + label(185,177,1))
    for x,y in ((103,148),(185,92)):
        d["stair"] += (line(x, y-54, x, 160,SLATE,1,True) + dot(x,y,GREEN,5) + dot(x,y,PAPER,3) + dot(x,y-56,GREEN,5))
    d["contours"] = (line(13,88,274,88,SLATE,1)+line(144,8,144,167,SLATE,1)
        + label(277,79,"x") + label(132,18,"y") + label(144,178,"x² + 4y²"))
    for r in (36,72,108):
        d["contours"] += f'<ellipse cx="144" cy="88" rx="{r}" ry="{r/2}" fill="none" stroke="{GREEN}" stroke-width="2"/>'
    d["contours"] += arrow(144,88,144,34,VIOLET) + arrow(144,88,252,88,VIOLET)
    d["sink"] = (bar(14,55,234,48,GREEN)+label(126,85,"One position · 90%",PAPER)
        + path("M248 107v16H222",SLATE,1.5)+label(208,146,"Ten share 10%",VIOLET))
    for i in range(10):
        d["sink"] += bar(248+i*2.6,55,2.15,48,VIOLET)
    d["margin"] = (label(144,19,"Probability",SLATE) + line(42,94,246,94,SLATE,1,True)
        + line(66,42,220,146,GREEN,3) + line(66,146,220,42,VIOLET,3,True)
        + label(33,47,"0.51",GREEN) + label(33,151,"0.49",VIOLET)
        + label(252,47,"0.51",VIOLET) + label(252,151,"0.49",GREEN)
        + dot(143,94,INK,5)+label(143,66,"Tie") + label(144,176,"Transfer to the second option",SLATE,15))
    d["errors"] = columns([1,4,9,16],["1 step",2,3,4],other=[1,2,3,4], names=("Aligned","Independent"))
    d["swap"] = pair_rows(("a, b","b, a","a, b"), ("a","b","a"), ("First", "Second","Third"), (" ", " "))
    d["mix"] = (line(32,91,256,91,SLATE,2)+dot(32,91,GREEN,19)+dot(256,91,VIOLET,11)
        +label(32,54,"75%",GREEN)+label(256,54,"25%",VIOLET)
        +label(32,133,2)+label(256,133,10)+ arrow(88,40,88,85)
        + label(88,24,"Mean") + dot(88,91,INK,5) + label(88,133,4))
    d["nullfit"] = solution(True)
    d["cover"] = (line(24,98,264,98,SLATE,2)+label(144,26,"Radius 0.25"))
    for x, c, bg in ((24,GREEN,MIST),(144,VIOLET,TINT)):
        d["cover"] += (bar(x,66,120,30,bg)+path(f"M{x} 95V65h120v30",c)+dot(x+60,98,c,6))
    for i,t in enumerate((0,.25,.5,.75,1)):
        d["cover"] += label(24+60*i,128,t)
    d["tail"] = columns([4,2,1],["Kept","Omitted","Omitted"],caption="Singular values")
    return d


PLOTS = illustrations()


def drawing(key: str, description: str, standalone=False):
    """Embed with the live book palette or supply fallback colors for Markdown."""
    body = PLOTS[key]
    if standalone:
        body = bar(0, 0, 288, 184, PAPER) + body
        for var, color in PALETTE.items():
            body = body.replace(var, color)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 288 184" role="img" '
            f'aria-label="{escape(description, quote=True)}" font-family="Georgia,serif">{body}</svg>')
