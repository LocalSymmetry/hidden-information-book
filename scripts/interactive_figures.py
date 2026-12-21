"""Reading order, titles and the print/no-script editions of the interactive figures."""

from typing import NamedTuple


class Figure(NamedTuple):
    number: str
    question: str
    example: str

    @property
    def chapter(self) -> int:
        return int(self.number.split(".")[0])


FIGURES = {
    "cycles": Figure(
        "2.1", "Which query survives the rollup?",
        "Start with a 2 × 2 table with 10 in each off-diagonal cell and 0 elsewhere. The weights on each axis are 100 and 1. "
        "Move one count from each off-diagonal cell to the "
        "diagonal cell in its row. Every row and column still sums to 10. The additive "
        "query stays at 2,020, while the product rises from 2,000 to 11,801. Repeat the "
        "move nine more times and the product reaches 100,010.",
    ),
    "noise": Figure(
        "6.1", "Which way should you push the two readings?",
        "Give the noise vector length 0.01. At a sensor gap of 0.001, equal errors cancel "
        "in the estimate of x₂. Opposite errors of size 0.01/√2 change it by 14.14. "
        "The sum x₁ + x₂ is the first reading and its error never exceeds 0.01. At zero "
        "gap, averaging the duplicate readings tightens that bound to 0.01/√2, while "
        "the worst possible error on x₂ becomes infinite.",
    ),
    "cancellation": Figure(
        "7.2", "Does a zero at one weight imply zero at every weight?",
        "The ring carries masses +1, −2, +2, −2, +1 at −2, −1, 0, 1, 2 on a diameter. "
        "The ray carries +1, −2, +1 at 1, 2, 3. "
        "At w = 0 all three probes read zero. At w = 1, tanh cancels within each pair. "
        "ReLU cancels across radii, giving −2 + 2. The two SiLU subtotals give "
        "−0.924234 + 1.523188 ≈ 0.598954. On the ray, ReLU gives 1 − 4 + 3 = 0. "
        "A nonzero reading proves visibility. A sweep of zeros still needs a cancellation argument.",
    ),
    "readers": Figure(
        "14.1", "Where did the old answer go?",
        "Follow the two gradient flows to g = ab = 0. Both predict log-odds 1.2u. "
        "The slower encoder still sends ±√3/2, while the faster encoder sends zero for "
        "either sign. Even before the limit, a disturbance of size 0.1 can hide the sign "
        "in the second run once its encoder amplitude falls to 0.1.",
    ),
    "sink": Figure(
        "17.2", "When does the quantizer change its mind?",
        "In the 2,501-token lab, give the first coordinate a fraction ω of the trace. "
        "The codeword that flips the sink costs 4ω and the one that preserves it costs "
        "0.01(1 − ω). At ω = 1/401 the costs tie. Just below the tie the last token "
        "gives the first token 0.0004 of its attention. Just above it the share is 0.9885.",
    ),
    "needles": Figure(
        "21.1", "What does a smaller value bank rule out?",
        "With 32 orthogonal keys and orthonormal values, eight shared value rows leave "
        "24 singular values in the tail. At s = 10 the lower bound on RMS error per query "
        "is about 0.8648. As s decreases toward zero, the tail shrinks continuously, although "
        "the response still has rank 32 at every positive s. At zero all queries agree.",
    ),
}

# One entry per part on the existing six-part roadmap.
PART_FIGURES = FIGURES.copy()
FIGURES.update({
    "drawers": Figure(
        "14.3", "Which part of the answer changed?",
        "At −2.5, the first tokens for drawers 1 and 2 were ␠K and ␠H. At +2.5, they were K and H. "
        "The chance of a bare capital rose from 15.4% to 86.3% for drawer 1 and from 42.1% to 98.2% "
        "for drawer 2. Given a bare capital, the right letter had over 99% probability at all four settings.",
    ),
    "signs": Figure(
        "18.2", "What changes when we borrow the values?",
        "Start with 125 + 421 = 546 and keep the final operand 189. Borrow from 484 + 229 = 713. "
        "Without an edit, the minus and plus answers were 357 and 735. Borrowing keys alone or both "
        "keys and values gave the same answers. Borrowing only values changed the answers to 524 and 902.",
    ),
})
