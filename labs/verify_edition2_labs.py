#!/usr/bin/env python3
"""verify_edition2_labs.py — Standalone FP64/exact verification of the four Edition-2 labs + Q.KL-FLIP."""
from __future__ import annotations

import math
import numpy as np


def main() -> None:
    # Lab 1 (Ch. 17): 0.0004% Attention-Sink Disaster & Trace-Normalized Rescue
    X = np.tile([0.0, 1.0], (2501, 1))
    X[0] = [0.1, 0.0]
    w = np.array([1.0, -1.0])
    C = np.array([[-1.0, -1.0], [1.0, -1.1]])

    def H_cov(z: np.ndarray) -> np.ndarray:
        return z.T @ z / len(z)

    B, S, E = map(H_cov, (X[4:], X[:1], X[1:4]))
    M = 0.65 * B + 0.25 * S / np.trace(S) + 0.10 * E / np.trace(E)
    M = 0.8 * M + 0.2 * np.diag(np.diag(M))

    def pick(G: np.ndarray) -> np.ndarray:
        d = C - w
        return C[np.argmin(((d @ G) * d).sum(axis=1))]

    def read_attn(v: np.ndarray) -> np.ndarray:
        k, s = X @ v, X.sum(axis=1)
        a = np.exp(6.0 * np.sqrt(2.0) * k / np.hypot(k, s))
        return a[0] / np.cumsum(a)

    y, b_out, r_out = map(read_attn, (w, pick(H_cov(X)), pick(M)))
    f_pct = 100.0 * (X[0] @ X[0]) / np.sum(X**2)
    assert b_out[-1] < 0.001 and abs(r_out[-1] - y[-1]) < 0.005
    print(f"[PASS] Lab 1 (Ch.17 Sink): trace={f_pct:.4f}% | ref={y[-1]:.4f} | unw={b_out[-1]:.4f} | rescued={r_out[-1]:.4f}")

    # Lab 2 (Ch. 18): 17 Weights, 16 Indices & Coherent Cancellation (U.L3)
    w17 = np.arange(17, dtype=float)
    q17 = np.r_[0, np.arange(16)]
    bits = ((q17[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    blob = np.packbits(bits.ravel())
    idx = np.unpackbits(blob, count=68).reshape(-1, 4) @ (1 << np.arange(4))
    assert np.array_equal(idx, q17)
    c16, d16 = np.r_[0.5, w17[2:]], np.r_[-1.0, np.zeros(15)]
    a17 = np.r_[0.75, 0.25, np.full(15, 0.5)]

    def score_pq(t: float) -> tuple[float, float]:
        x = a17 * ((c16 + t * d16)[idx] - w17) / 2.0
        y_ = (1.0 - a17) * ((c16 - t * d16)[idx] - w17) / 2.0
        V = np.stack([x, y_, x, y_])
        L = float(np.sum(V.sum(axis=0) ** 2))
        return L, float(L / np.sum(V**2))

    T_loss, R_tied = score_pq(0.0)
    P_loss, R_paired = score_pq(1.0)
    assert T_loss == 0.5 and P_loss == 0.0 and abs(R_tied - 3.2) < 1e-12 and R_paired == 0.0
    print(f"[PASS] Lab 2 (Ch.18 PQ4):  Tied L={T_loss:.1f} R4={R_tied:.1f} | Paired L={P_loss:.1f} R4={R_paired:.1f} | bytes={len(blob)}")

    # Lab 3 (Ch. 5): Fault-Tolerant Binary Probe Banks ([18,13,3]_2 & [36,13,6]_2)
    P_check = (np.arange(1, 19)[:, None] >> np.arange(5)) & 1
    I18 = np.eye(18, dtype=int)
    P_check2 = np.block([[P_check, I18], [0 * P_check, I18]])
    counts = []
    for A_mat, t_err in [(P_check, 1), (P_check2, 2)]:
        n_c = len(A_mat)
        E_mat = np.eye(n_c + 1, n_c, dtype=int)
        if t_err == 2:
            ii, jj = np.triu_indices(n_c, 1)
            E_mat = np.vstack([E_mat, E_mat[ii] ^ E_mat[jj]])
        table = {s.tobytes(): e for s, e in zip(E_mat @ A_mat % 2, E_mat)}
        assert len(table) == len(E_mat)
        word = np.tile([1, 1, 1] + 15 * [0], n_c // 18)
        corrupted = word ^ E_mat
        fixed = corrupted ^ np.stack([table[s.tobytes()] for s in corrupted @ A_mat % 2])
        assert np.all(fixed == word)
        counts.append((n_c, t_err, len(E_mat)))
    print(f"[PASS] Lab 3 (Ch.5 Codes): verified {counts}")

    # Lab 4 (Ch. 18): Finite Optimal Loop Horizon T*(sigma) (U.L4-B)
    rho = 1.5
    T_grid = np.arange(1, 21)
    S_grid = (rho ** (2 * T_grid) - 1.0) / (rho**2 - 1.0)
    sv = np.array([
        np.linalg.svd(np.vstack([np.diag([rho**s, 1.0]) for s in range(int(t))]), compute_uv=False)
        for t in T_grid
    ])
    np.testing.assert_allclose(sv**2, np.column_stack([S_grid, T_grid]))
    assert np.all(np.diff(sv[:, 1]) > 0)
    sigma_grid = np.array([0.0, 0.001, 0.01, 0.1])
    risk = 1.0 / T_grid + 1.0 / S_grid + (sigma_grid[:, None] ** 2) * S_grid
    best = T_grid[np.argmin(risk, axis=1)]
    assert np.array_equal(best, [20, 12, 7, 4])
    print(f"[PASS] Lab 4 (Ch.18 T*):   best_T={dict(zip(sigma_grid.tolist(), best.tolist()))}")

    # Theorem Check (Ch. 17 Q.KL-FLIP)
    p = np.array([0.52, 0.45, 0.03])
    kl_flip = p[0] * math.log(2 * p[0] / (p[0] + p[1])) + p[1] * math.log(2 * p[1] / (p[0] + p[1]))
    q_star = np.array([(p[0] + p[1]) / 2.0, (p[0] + p[1]) / 2.0, p[2]])
    kl_direct = float(np.sum(p * np.log(p / q_star)))
    assert abs(kl_flip - kl_direct) < 1e-15
    print(f"[PASS] Q.KL-FLIP check:    min KL to flip [0.52,0.45,0.03] = {kl_flip:.6f} nats (err=0.0)")


if __name__ == "__main__":
    main()
