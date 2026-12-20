# HIDDEN INFORMATION
## What Data, Neural Networks, and Transformers Can See — and What They Cannot

### A Practitioner's Mathematical Guide — From Data Pipelines and Activation Geometry to Quantization, Looped Computation, and KV-Cache Compression

*LocalSymmetry · Gnomon Research Series · Second Edition (Public Release, December 2026)*

---

## Preface: Why This Book Exists

Each chapter closes with sources and an account of what we contribute. The [chapter guide](https://localsymmetry.github.io/hidden-information-book/sources.html) separates established results, our examples and experiments, and mathematical questions of priority. Appendix E names the formal steps.

If you work as a data scientist, machine learning engineer, or applied statistician, you already know enough mathematics to understand the deepest mechanisms of modern AI. You know how to multiply matrices, check rank, and read a singular value decomposition. You know derivatives, Taylor approximations, and gradient descent. You know expectations, variance, covariance, ridge regression, and hypothesis testing.

Yet when a real system fails on Tuesday afternoon — a SQL dashboard hides a fraud ring, a design matrix blows up under measurement noise, ReLU stalls while Sigmoid flies, a 2-bit quantizer cuts calibration loss in half while wrecking perplexity, a looped Transformer peaks at depth 2, or a KV cache runs out of GPU memory — the literature fragments into six mutually incomprehensible dialects. Database theorists talk about functional dependencies and joins. Coding theorists talk about Hamming balls and proximity gaps. Deep-learning theorists talk about Hermite polynomials and neural tangent kernels. Systems engineers talk about Hadamard rotations, GPTQ, attention sinks, and FlashAttention.

**This book rests on one thesis: all of these failures are instances of the same underlying problem, and four undergraduate tools — linear algebra, calculus, probability, and statistics — are enough to master every single one of them.**

> **The Unifying Question:** *Which distinctions in the world survive a representation, under which measurements, at what precision, in the presence of which errors, and at what storage or computational cost?*

Every chapter returns to **five recurring diagnostic questions**:
1. **What information is present** in the underlying state?
2. **What distinctions can the representation see** (and what falls into its invisible fibers)?
3. **How stable are those distinctions** under noise, corruption, or rounding?
4. **What does the actual computation use** (vs. what merely sits in the representation unused)?
5. **What is the minimum memory or structure that must be retained** to preserve the answer?

---

## Four Reading Tracks (Start Where Your Problem Lives)

You do not need to read all 21 chapters sequentially on day one. Every chapter is self-contained enough to open cold during a real engineering problem, while linking cleanly into the full mathematical arc.

| Reading Track | Best For | Recommended Path |
|---|---|---|
| **Track 1: Data & Feature Pipelines** | Data scientists, analytics engineers, applied statisticians | Chapters **1 → 6**, then **13 → 14** |
| **Track 2: Neural Activations & Training** | ML engineers, deep learning practitioners | Chapters **1, 4, 6 → 14** |
| **Track 3: LLM Quantization & Loop Compute** | Inference engineers, model-compression researchers | Chapters **1, 6, 10, 14 → 18** |
| **Track 4: Complete Path to KV-Cache Compression** | Readers who want the full theory end to end | Chapters **1 → 21** + Appendix |

---

## How Every Chapter Works

To make this guide fast to navigate both as a textbook and as a desk reference, every chapter follows the same predictable rhythm:

1. **Evidence Badges** — telling you at a glance what is `[PROVED]`, `[FORMALIZED]`, `[NUMERICALLY CHECKED]`, `[PREREGISTERED]`, `[EMPIRICAL]`, `[COUNTEREXAMPLE]`, `[FAILED GATE]`, or `[OPEN]`.
2. **Diagnostic Summary Card (TL;DR)** — the real-world symptom, hidden cause, core mathematical law, and 5-minute check.
3. **Opening Failure & Plain-English Intuition** — why the problem hurts in practice, before any heavy symbols appear.
4. **Visual Diagram or Compact Comparison Table** — geometric intuition on one visual plane.
5. **Exact Mathematics Built From Basics** — short whiteboard proofs ($\le 6$ lines) right in the text; longer technical derivations tucked cleanly into optional proof drawers so practitioners never hit a wall while mathematicians can inspect every step.
6. **Worked Example & Executable Pure-Python/NumPy Lab** — tiny, deterministic, `< 1s` scripts with exact verified outputs so you can watch each theorem and counterexample happen live.
7. **When This Works — and Where It Breaks** — honest failure boundaries, negative results, and a concrete practitioner checklist.

### Mathematical Prerequisites & Notation Guard

The main text assumes strictly **linear algebra, calculus, probability theory, and statistics**. Whenever a specialized term appears (*quotient, dilation module, Hasse derivative, Hermite polynomial, Riccati equation, Schur complement, tropical limit, Krylov plateau*), we introduce it first through a $2 \times 2$ matrix, a 3-point table, or a 15-line Python script.

To prevent symbol collisions across six subfields, this book enforces a **Notation Guard** throughout:
- **$H_{\mathrm{Sh}}(X)$ or $H_{\mathrm{Sh}}(X \mid Y)$:** Shannon entropy / conditional entropy (never confused with a matrix).
- **$H_0, H_{\mathrm{sink}}, H_{\mathrm{reg}}$:** Activation covariance / curvature (Hessian) matrices.
- **$P_{\mathrm{check}}$:** Binary parity-check matrix of a fault-tolerant probe code.
- **$\mathcal{O}_\phi$ / $\mathcal{O}_T$:** Observation operators (activation probe vs. $T$-step recurrent observability stack).

### Evidence Discipline

We refuse to blur algebraic theorems, formal proof checks, toy simulations, and live language-model benchmarks into one generic claim of "proven." Throughout this book and its companion web reference hubs (`/theorems.html`, `/evidence.html`, `/negative-results.html`):
- A **formalized algebraic core** proves an exact mathematical statement under stated hypotheses; it does not prove that a specific neural network satisfies those hypotheses.
- An **empirical finding** reports exact preregistered budgets, byte counts, comparators, and statistical tests — and **failed gates appear right beside wins** as first-class scientific discoveries.

---

## Table of Contents

- **Part I — When Your Data Contains an Answer Your Model Cannot See**
  - **Chapter 1:** Where Information First Disappears *(Fibers, Quotients, Exact Recoverability, and the First-Loss Breakpoint)*
  - **Chapter 2:** When Tables Lie Without Containing a Single Wrong Number *(Join Fanout, Typed NULLs, Transportation Cycles, and Local vs. Joint Consistency)*
  - **Chapter 3:** Why Timing Is Information *(Temporal Binding, Post-Pooling Impossibility, and the Two-Fiber Shift Paradox)*
- **Part II — Enough Information Is Not the Same as Reliable Information**
  - **Chapter 4:** Bits, Surprise, and Invisible Interactions *(Hartley vs. Shannon Private Bits, XOR, and the Walsh Feature Table)*
  - **Chapter 5:** Can You Trust Your Measurements? *(Shadows, Fault-Tolerant Probe Banks, Joint Agreement, and Factorial-Free Derivatives)*
  - **Chapter 6:** Why Some Recoverable Answers Are Practically Unrecoverable *(Linear Minimax Recovery $\|BA^\dagger\|_2$, SVD Ellipses, Saturated-Core Stable Dilworth, and the $30 \to 35 \to 40$ Cliff)*
- **Part III — Why Neural Activations See Different Shapes**
  - **Chapter 7:** ReLU, Sigmoid, and the Shapes They Can Detect *(Parity Channels, Unoriented Lines, and Antipodal Pairs)*
  - **Chapter 8:** A General Theory of What an Activation Can See *(The Activation Structure Theorem, Four Radial Regimes, One-Sided Smooth Rigidity, and Log-Periodic Counterexamples)*
  - **Chapter 9:** What Biases and Gates Change *(Affine Lifting, Gating Pullback, SwiGLU Parity Flip, and the Deep ReLU Ray Wall)*
  - **Chapter 10:** Why a Tiny Direction Can Dominate a Network *(Normalized Probe Gain, $199\times$ Outlier Dominance, Small-Bias Collapse, and RMSNorm Angular Sensitivity)*
  - **Chapter 11:** Curvature, Frequencies, and Hidden Interactions *(Radon Curvature Transfer, Hermite Spectra, and Walsh Finite Differences)*
- **Part IV — How Neural Networks Learn Hidden Information**
  - **Chapter 12:** What Neural Networks Learn First *(Spectral Learning Speed, SwiGLU Binding Leap, and Fidelity Debt)*
  - **Chapter 13:** When Learning One Pattern Prevents Learning Another *(Riccati Dynamics and Unequal Learning Times, Coverage vs. Weight Decay, Environment Agreement, and the `ShiftDepth` Shortcut Catch)*
  - **Chapter 14:** How to Know Whether a Hidden Signal Is Real *(Empirical Whitening, Dense-Signal Floors, the Four-Certificate Gate, Denominator Traps, and BF16 Precision Audits)*
- **Part V — How to Change a Neural Network Without Losing What Matters**
  - **Chapter 15:** Different Parameters, the Same Computation *(Operator-Quotient Gauges, $\mathrm{GL}_d$ Hankel Balancing, and Exact Latent Truncation)*
  - **Chapter 16:** Quantization Is a Discrete Decision Problem *(Schur Complements, 2D Kronecker-GPTQ, Compensation-Shadow Inversion, and Why Equivalent Models Quantize Differently)*
  - **Chapter 17:** The Token That Was Almost Invisible *(The $0.0004\%$ Attention-Sink Collapse, Stratified Trace-Normalized Curvature, Matched-Byte Wins, MILP Regret, and KL vs. Decision Margins)*
  - **Chapter 18:** When a Transformer Thinks Twice *(Looped Spherical Geometry, Coherent Perturbation Resonance, Equal-Storage Paired Codebooks, Finite Optimal Depth, and Channel vs. Reasoning)*
- **Part VI — Why Transformer KV Caches Can Be Much Smaller**
  - **Chapter 19:** Attention Is a Reverse Measurement System *(Exponential-Ratio Equality, Smooth Moment Collapse, Tropical Needles, and the Shift-Invariant Span $R_g$)*
  - **Chapter 20:** What a Transformer Actually Needs to Remember *(Prior-Anchored Dual-Ridge, GQA Empirical Bayes, Deletion + Value-Freeze, `V–O` Rank, and Hybrid $3:1$ Recurrent Causal Cuts)*
  - **Chapter 21:** The Limit: What No Compression Method Can Remove *(Four-Axis Error Certificates, Exact Packed Memory Accounting, Orthogonal-Needle Rank Floors, and the Natural-Context Hypothesis)*
- **Appendix:** Mathematical Toolkit, Graduate-Term Bridge Table, Notation Guard, Lab Index, Evidence Standards, and Theorem / Formalization Registry
