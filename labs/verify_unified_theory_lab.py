#!/usr/bin/env python3
"""verify_unified_theory_lab.py · Deterministic FP64 verification and audit suite for
Gnomon's Unified Theory of Hidden Information, Activation Structure Theorems (ACT.1-ACT.4),
and KV Cache Reduction & Irreducibility Theorems (KV.U1-KV.U2).
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from numpy.linalg import norm, svd
from scipy.integrate import quad
from scipy.special import expit, logsumexp, ndtr, softmax

OUT_JSON = Path(__file__).resolve().parent / "verification_lab_results.json"

rng = np.random.default_rng(631)
relu = lambda x: np.maximum(x, 0.0)
silu = lambda x: x * expit(x)
gelu = lambda x: x * ndtr(x)
elu = lambda x: np.where(x >= 0.0, x, np.exp(x) - 1.0)
softplus = lambda x: np.logaddexp(0.0, x)
hard_sigmoid = lambda x: np.clip(0.5 + x / 6.0, 0.0, 1.0)
hard_swish = lambda x: x * hard_sigmoid(x)


def centered(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean()


def rho2(x, y):
    x, y = centered(x), centered(y)
    den = (x @ x) * (y @ y)
    if den == 0:
        return float("nan")
    return float((x @ y) ** 2 / den)


def numerical_rank(A):
    s = svd(A, compute_uv=False)
    tol = max(A.shape) * np.finfo(float).eps * s[0]
    return int(np.sum(s > tol)), s


def experiment_1():
    """Tests ACT.1, Euler-Cauchy finite modules, ACT.1g/ACT.1g+ one-sided smooth rigidity,
    ordinary periodicity, compact support, and discrete-scale & 2-factor counterexamples."""
    r = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    s = np.geomspace(0.01, 8.0, 1200)
    Z = s[:, None] * r[None, :]

    def logperiodic(z, p=1.3, base=2.0):
        out = np.zeros_like(z)
        mask = z != 0
        a = np.abs(z[mask])
        out[mask] = (a**p) * np.exp(np.cos(2.0 * np.pi * np.log(a) / np.log(base)))
        return out

    def bump(z):
        out = np.zeros_like(z)
        mask = np.abs(z) < 1.0
        out[mask] = np.exp(-1.0 / (1.0 - z[mask] ** 2))
        return out

    # ACT.1e: two-factor obstruction (D_2 - 2^p)(D_3 - 3^q) f = 0 with no pairwise scale symmetry
    p_e, q_e = 1.3, 2.1
    f23 = logperiodic(Z, p=p_e, base=2.0) + logperiodic(Z, p=q_e, base=3.0)

    profiles = {
        "abs": np.abs(Z),
        "two_powers": Z**1.3 + Z**2.7,
        "log_power_s2_logs": (Z**2) * np.log(Z),  # Euler-Cauchy dim 2: {s^2 log s, s^2}
        "sin": np.sin(Z),
        "cos_centered": np.cos(Z) - 1.0,
        "SiLU_even": silu(Z) - Z / 2.0,
        "ELU_even": 0.5 * (elu(Z) + elu(-Z)),
        "ELU_odd": 0.5 * (elu(Z) - elu(-Z)),
        "HardSwish_even": 0.5 * (hard_swish(Z) + hard_swish(-Z)),
        "compact_bump_centered": bump(Z) - bump(np.zeros_like(Z)),
        "C_inf_flat": np.exp(-1.0 / (Z**2)),
        "logperiodic_base2": logperiodic(Z, p=1.3, base=2.0),
        "two_factor_f23": f23,
    }

    ranks = {}
    for name, A in profiles.items():
        rk, sv = numerical_rank(A)
        ranks[name] = {"rank": rk, "smin_over_smax": float(sv[-1] / sv[0])}

    assert ranks["abs"]["rank"] == 1
    assert ranks["two_powers"]["rank"] == 2
    assert ranks["log_power_s2_logs"]["rank"] == 2
    for dip_name in [
        "sin",
        "cos_centered",
        "SiLU_even",
        "ELU_even",
        "ELU_odd",
        "HardSwish_even",
        "compact_bump_centered",
        "C_inf_flat",
    ]:
        assert ranks[dip_name]["rank"] == len(r), f"Failed DIP check on {dip_name}: {ranks[dip_name]}"

    # Exact two-radius collision on logperiodic_base2: r=[1,2,3,4,6] => col(2) = 2^1.3 col(1), col(4) = 2^1.3 col(2), col(6) = 2^1.3 col(3)
    f = profiles["logperiodic_base2"]
    err_12 = float(norm(f[:, 1] - (2.0**1.3) * f[:, 0]) / norm(f[:, 1]))
    err_36 = float(norm(f[:, 4] - (2.0**1.3) * f[:, 2]) / norm(f[:, 4]))
    assert err_12 < 5e-13 and err_36 < 5e-13
    assert ranks["logperiodic_base2"]["rank"] <= 2  # {1,2,4} collapse to 1, {3,6} collapse to 1!

    # Exact four-radius relation on ACT.1e: f(6s) - 3^q f(2s) - 2^p f(3s) + 2^p 3^q f(s) = 0
    # indices for r=[1,2,3,4,6] are 0,1,2,3,4
    rel_f23 = f23[:, 4] - (3.0**q_e) * f23[:, 1] - (2.0**p_e) * f23[:, 2] + (2.0**p_e) * (3.0**q_e) * f23[:, 0]
    err_f23 = float(norm(rel_f23) / norm(f23[:, 4]))
    assert err_f23 < 5e-13
    # Verify NO pairwise scale relation holds between col 0 (r=1) and col 1 (r=2) or col 2 (r=3)
    pair_12 = float(norm(f23[:, 1] - ((f23[:, 1] @ f23[:, 0]) / (f23[:, 0] @ f23[:, 0])) * f23[:, 0]) / norm(f23[:, 1]))
    pair_13 = float(norm(f23[:, 2] - ((f23[:, 2] @ f23[:, 0]) / (f23[:, 0] @ f23[:, 0])) * f23[:, 0]) / norm(f23[:, 2]))
    assert pair_12 > 0.05 and pair_13 > 0.05

    return {
        "ranks": ranks,
        "logperiodic_err_12": err_12,
        "logperiodic_err_36": err_36,
        "two_factor_err": err_f23,
        "two_factor_pairwise_defects": {"r1_r2": pair_12, "r1_r3": pair_13},
        "status": "PASS",
    }


def experiment_2():
    """Tests ACT.1j, ACT.2a-g: parity, origin, fixed-offset sine counterexample,
    multiplicative pullback, one-generic-multiplier complement, depth-2 SiLU, deep ReLU obstruction,
    and bias-to-zero conditioning sweep."""
    x = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    w = np.linspace(-5.0, 5.0, 501)
    Z = w[:, None] * x[None, :]

    families = {
        "ReLU": relu(Z),
        "ReLU_sq": relu(Z) ** 2,
        "tanh": np.tanh(Z),
        "sigmoid": expit(Z),
        "SiLU": silu(Z),
        "GELU": gelu(Z),
        "Softplus": softplus(Z),
        "ELU": elu(Z),
        "exp": np.exp(0.3 * Z),
        "SwiGLU": x[None, :] * silu(Z),
        "SiLU_plus_mult": np.vstack([silu(Z), x[None, :] * silu(Z)]),
        "biased_ReLU_pos": relu(Z + 0.73),
        "biased_ReLU_neg": relu(Z - 0.73),
        "biased_sin_good": np.sin(Z + 0.73),
        "biased_sin_pi_over_2": np.sin(Z + np.pi / 2.0),  # cos(Z) => even only! Fails separation!
        "biased_sin_pi": np.sin(Z + np.pi),  # -sin(Z) => odd only! Fails separation!
    }

    ranks = {name: numerical_rank(A)[0] for name, A in families.items()}
    assert ranks["ReLU"] == 2  # R_L + M_1
    assert ranks["ReLU_sq"] == 2  # even M_2 + odd signed R_L^(2)
    assert ranks["tanh"] == 3  # 3 antipodal differences
    assert ranks["sigmoid"] == 4  # 3 antipodal diffs + M_0
    assert ranks["SiLU"] == 4  # 3 antipodal sums + M_1 (origin invisible!)
    assert ranks["GELU"] == 4
    assert ranks["Softplus"] == 5  # 3 antipodal sums + M_1 + t_0!
    assert ranks["ELU"] == 6  # all 6 nonzero points (origin invisible!)
    assert ranks["exp"] == 7  # all 7 points including origin
    assert ranks["SwiGLU"] == 4  # 3 antipodal diffs + M_2
    assert ranks["SiLU_plus_mult"] == 6  # all 6 nonzero points
    assert ranks["biased_ReLU_pos"] == 7  # all 7 points
    assert ranks["biased_ReLU_neg"] == 6  # origin invisible for b < 0!
    assert ranks["biased_sin_good"] == 7  # sin(b)!=0 and cos(b)!=0 => full separation!
    assert ranks["biased_sin_pi_over_2"] == 4  # fails ACT.2b (cos b = 0 -> odd channel vanishes!)
    assert ranks["biased_sin_pi"] == 3  # fails ACT.2b (sin b = 0 -> even channel vanishes!)

    # Depth-2 bias-free SiLU separates all 6 nonzero points (origin stays invisible)
    W1 = rng.normal(size=(32, 1))
    H1 = silu(W1 @ x[None, :])
    W2 = rng.normal(size=(80, 32)) / np.sqrt(32)
    H2 = silu(W2 @ H1)
    rank_depth2_silu = numerical_rank(H2)[0]
    assert rank_depth2_silu == 6
    assert np.all(H2[:, 3] == 0.0)

    # Deep bias-free ReLU oriented-ray obstruction (5 layers, 2D)
    X_ray = np.array([[1.0, 2.0, -1.0, -2.0], [0.5, 1.0, -0.5, -1.0]])
    H = X_ray.copy()
    deep_defects = []
    for width in [17, 19, 23, 13, 11]:
        W = rng.normal(size=(width, H.shape[0])) / np.sqrt(H.shape[0])
        H = relu(W @ H)
        d_pos = float(norm(H[:, 1] - 2.0 * H[:, 0]))
        d_neg = float(norm(H[:, 3] - 2.0 * H[:, 2]))
        deep_defects.append((d_pos, d_neg))
        assert d_pos < 1e-12 and d_neg < 1e-12

    # The continuum of weights resolves all seven inputs for any b > 0.
    # On the sampled grid, no nonzero weight lies inside (−b, b) at b ≤ .02.
    # Two reported singular values are then numerical roundoff (Chapter 10).
    bias_sweep = []
    for b in [1.0, 0.3, 0.1, 0.03, 0.02, 0.01, 0.003]:
        rank, sv = numerical_rank(relu(Z + b))
        assert rank == (5 if b <= .02 else 7), (b, rank)
        # Sample inside the shrinking interval as well as outside it.
        adaptive = np.arange(-6, 7) * b/4
        dense_rank, _ = numerical_rank(relu(adaptive[:, None] * x[None, :] + b))
        assert dense_rank == 7
        bias_sweep.append({"b": b, "rank": rank, "adaptive_rank": dense_rank,
                           "s_min": float(sv[-1]), "cond": float(sv[0] / sv[-1]) if rank == 7 else None})

    return {
        "ranks": ranks,
        "rank_depth2_silu": rank_depth2_silu,
        "deep_relu_ray_defects": deep_defects,
        "bias_to_zero_sweep": bias_sweep,
        "status": "PASS",
    }


def experiment_3():
    """Tests ACT.3-ACT.4: 3-point dominance, Hermite ReLU spectrum, curvature transfer ACT.3d,
    heavy radial outlier tanh/ReLU 199x dominance, and Walsh cubic vs quadratic SwiGLU binding."""
    x = np.array([-1.0, 0.0, 1.0])
    targets = {"odd": x, "even": x**2, "right": (x == 1.0).astype(float)}
    features = {
        "ReLU": relu(x),
        "tanh": np.tanh(x),
        "sigmoid": expit(x),
        "SiLU": silu(x),
        "GELU": gelu(x),
        "SwiGLU": x * silu(x),
        "square": x**2,
    }
    three_point = {}
    for name, h in features.items():
        sc = {k: rho2(h, y) for k, y in targets.items()}
        A = (h[2] - h[0]) / 2.0
        B = (h[2] + h[0]) / 2.0 - h[1]
        den = 3.0 * A**2 + B**2
        assert abs(sc["odd"] - 3.0 * A**2 / den) < 1e-13
        assert abs(sc["even"] - B**2 / den) < 1e-13
        assert abs(sc["right"] - (3.0 * A + B) ** 2 / (4.0 * den)) < 1e-13
        three_point[name] = sc

    # Verify ACT.3d Curvature Transfer on a zero-M0, zero-M1 signed measure
    pts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    masses = np.array([1.0, -4.0, 6.0, -4.0, 1.0])  # M0=0, M1=0, M2=0, M3=0, M4=24!
    assert abs(np.sum(masses)) < 1e-14 and abs(np.sum(masses * pts)) < 1e-14
    grid = np.linspace(-2.5, 2.5, 40001)
    Hw = np.sum(masses[:, None] * relu(pts[:, None] - grid[None, :]), axis=0)
    # GELU''(z) = (2 - z^2) * phi(z)
    gelu_d2 = (2.0 - grid**2) * np.exp(-0.5 * grid**2) / np.sqrt(2.0 * np.pi)
    lhs_gelu = float(np.sum(masses * gelu(pts)))
    rhs_gelu = float(np.trapezoid(Hw * gelu_d2, grid))
    assert abs(lhs_gelu - rhs_gelu) < 1e-8

    # Verify ACT.3e exact ReLU Hermite coefficients c_0..c_8 via split-at-kink quadrature on (0, inf)
    relu_hermite = {}
    for k in range(9):
        def integrand(z, kk=k):
            He_k = np.polynomial.hermite_e.hermeval(z, [0] * kk + [1]) / math.sqrt(math.factorial(kk))
            return z * He_k * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        c_num, _ = quad(integrand, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
        if k == 0:
            c_th = 1.0 / math.sqrt(2.0 * math.pi)
        elif k == 1:
            c_th = 0.5
        elif k % 2 == 1:
            c_th = 0.0
        else:
            m = k // 2
            dbl_fact = 1.0
            for j in range(1, 2 * m - 2, 2):
                dbl_fact *= j
            c_th = ((-1.0) ** (m - 1)) * dbl_fact / math.sqrt(2.0 * math.pi * math.factorial(k))
        assert abs(c_num - c_th) < 1e-12, f"k={k}: num={c_num}, th={c_th}"
        relu_hermite[f"c_{k}"] = {"numerical": c_num, "theory": c_th, "abs_err": abs(c_num - c_th)}

    # Heavy radial outlier theorem (ACT.4 Ex III)
    eta = 0.01
    R = 1e8
    m1 = 1.0 - eta + eta * R
    m2 = 1.0 - eta + eta * R**2
    relu_gain = m1**2 / (2.0 * m2 - m1**2)
    limit = eta / (2.0 - eta)
    assert abs(relu_gain - limit) < 2e-8
    tanh_over_relu = 1.0 / limit  # = 199.0

    # Walsh cubic binding (ACT.4 Ex IV)
    X3 = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    g3 = X3.prod(axis=1)
    S3 = X3.sum(axis=1)
    a_grid = np.geomspace(0.003, 0.04, 20)
    tanh_corr = np.array([np.mean(g3 * np.tanh(t * S3)) for t in a_grid])
    gate_corr = np.array([np.mean(g3 * X3[:, 0] * silu(t * (X3[:, 1] + X3[:, 2]))) for t in a_grid])
    assert np.max(np.abs([np.mean(g3 * relu(t * S3)) for t in a_grid])) < 1e-14
    assert np.max(np.abs([np.mean(g3 * silu(t * S3)) for t in a_grid])) < 1e-14
    assert np.allclose(gate_corr, 0.5 * a_grid * np.tanh(a_grid), rtol=1e-10, atol=1e-15)
    slope_tanh = float(np.polyfit(np.log(a_grid), np.log(np.abs(tanh_corr)), 1)[0])
    slope_gate = float(np.polyfit(np.log(a_grid), np.log(np.abs(gate_corr)), 1)[0])
    assert abs(slope_tanh - 3.0) < 0.02 and abs(slope_gate - 2.0) < 0.02

    return {
        "three_point_rho2": three_point,
        "curvature_transfer_gelu": {"lhs": lhs_gelu, "rhs": rhs_gelu, "abs_err": abs(lhs_gelu - rhs_gelu)},
        "relu_hermite": relu_hermite,
        "outlier_tanh_over_relu_ratio": tanh_over_relu,
        "walsh_slopes": {"tanh_cubic": slope_tanh, "swiglu_quadratic": slope_gate},
        "status": "PASS",
    }


def experiment_4():
    """Tests KV.U1a-f: smooth virtual-slot simplex matching, gauge sweep negative control,
    joint K/V perturbation certificate, PA-AM nullspace anchoring, weighted channel truncation,
    and sharp third-central-moment check."""
    n, dk, dv = 120, 3, 4
    K = rng.normal(size=(n, dk))
    V = rng.normal(size=(n, dv))
    q0 = rng.normal(size=dk) * 0.25
    p0 = softmax(K @ q0)
    mk, mv = p0 @ K, p0 @ V
    Kc, Vc = K - mk, V - mv
    C = (Vc.T * p0) @ Kc
    U, s, VT = svd(C, full_matrices=False)
    r = int(np.sum(s > s[0] * 1e-12))
    A = U[:, :r] * np.sqrt(s[:r])
    B = VT[:r, :].T * np.sqrt(s[:r])

    b = r + 1
    J = np.eye(b) - np.ones((b, b)) / b
    eig, Q = np.linalg.eigh(J)
    S = np.sqrt(b) * Q[:, eig > 0.5]

    Kh = mk + S @ B.T
    Vh = mv + S @ A.T
    logZ0 = float(logsumexp(K @ q0))
    loga = logZ0 - np.log(b) - Kh @ q0
    ph0 = softmax(Kh @ q0 + loga)
    Ch = ((Vh - ph0 @ Vh).T * ph0) @ (Kh - ph0 @ Kh)

    assert norm(ph0 @ Kh - mk) < 1e-12
    assert norm(ph0 @ Vh - mv) < 1e-12
    assert norm(Ch - C) < 1e-12

    def diameter(M):
        return float(np.max(norm(M[:, None, :] - M[None, :, :], axis=2)))

    D, Dh = diameter(V), diameter(Vh)
    direction = rng.normal(size=dk)
    direction /= norm(direction)

    scales = np.geomspace(1e-3, 0.1, 15)
    errors = []
    for a in scales:
        delta = a * direction
        q = q0 + delta
        y = softmax(K @ q) @ V
        yh = softmax(Kh @ q + loga) @ Vh
        err = float(norm(y - yh))
        R = float(np.ptp(K @ delta))
        Rh = float(np.ptp(Kh @ delta))
        bound = (D * R**2 + Dh * Rh**2) / 8.0
        assert err <= bound + 1e-12
        errors.append(err)
    local_slope = float(np.polyfit(np.log(scales), np.log(errors), 1)[0])
    assert abs(local_slope - 2.0) < 0.15

    # Gauge sweep negative control: A -> alpha*A, B -> B/alpha preserves C identically, yet blows up nonlinear error!
    gauge_sweep = []
    delta_test = 0.5 * direction
    q_test = q0 + delta_test
    y_true = softmax(K @ q_test) @ V
    logZ_true = float(logsumexp(K @ q_test))
    for alpha in [0.05, 0.25, 1.0, 4.0, 20.0]:
        Kh_g = mk + S @ (B / alpha).T
        Vh_g = mv + S @ (A * alpha).T
        loga_g = logZ0 - np.log(b) - Kh_g @ q0
        ph_g = softmax(Kh_g @ q0 + loga_g)
        Ch_g = ((Vh_g - ph_g @ Vh_g).T * ph_g) @ (Kh_g - ph_g @ Kh_g)
        assert norm(Ch_g - C) < 1e-11
        y_g = softmax(Kh_g @ q_test + loga_g) @ Vh_g
        logZ_g = float(logsumexp(Kh_g @ q_test + loga_g))
        gauge_sweep.append(
            {
                "alpha": alpha,
                "out_err": float(norm(y_true - y_g)),
                "logZ_err": abs(logZ_true - logZ_g),
            }
        )

    # Joint K/V perturbation control
    q = q0 + 0.2 * direction
    dK = 0.01 * rng.normal(size=Kh.shape)
    dV = 0.01 * rng.normal(size=Vh.shape)
    p = softmax(Kh @ q + loga)
    pq = softmax((Kh + dK) @ q + loga)
    joint_err = float(norm(p @ Vh - pq @ (Vh + dV)))
    joint_bound = float(Dh * np.tanh(np.ptp(dK @ q) / 4.0) + pq @ norm(dV, axis=1))
    assert joint_err <= joint_bound + 1e-12

    # Prior-anchored nullspace preservation (KV.U1e / MMA.10b)
    X = np.column_stack([rng.normal(size=(40, 3)), np.zeros((40, 2))])
    Y = rng.normal(size=(40, 2))
    prior = rng.normal(size=(5, 2))
    lam = 0.1
    anchored = prior + X.T @ np.linalg.solve(X @ X.T + lam * np.eye(len(X)), Y - X @ prior)
    zero_centered = np.linalg.lstsq(X, Y, rcond=None)[0]
    assert norm(anchored[3:] - prior[3:]) < 1e-12
    assert norm(zero_centered[3:]) < 1e-12

    # Weighted channel truncation identity (KV.U1f / Q.3b)
    O = rng.normal(size=(5, dv))
    H = rng.normal(size=(80, dv))
    Sigma = H.T @ H / len(H)
    eig_s, Q_s = np.linalg.eigh(Sigma)
    root = (Q_s * np.sqrt(np.maximum(eig_s, 0.0))) @ Q_s.T
    Uo, so, VTo = svd(O @ root, full_matrices=False)
    rv = 2
    Wr = (Uo[:, :rv] * so[:rv]) @ VTo[:rv]
    Or = Wr @ np.linalg.pinv(root)
    empirical_mse = float(np.mean(norm(H @ (O - Or).T, axis=1) ** 2))
    tail_mse = float(np.sum(so[rv:] ** 2))
    assert np.isclose(empirical_mse, tail_mse, rtol=1e-11)

    # Audit sharp third central moment max over arbitrary distributions on [0, 1]
    # Test 50,000 random Dirichlet distributions on 10-point grid [0, 1]
    grid_pts = np.linspace(0.0, 1.0, 10)
    W_rand = rng.exponential(size=(50000, 10))
    W_rand /= W_rand.sum(axis=1, keepdims=True)
    means = W_rand @ grid_pts
    m3 = np.sum(W_rand * (grid_pts[None, :] - means[:, None]) ** 3, axis=1)
    max_m3_emp = float(np.max(np.abs(m3)))
    sharp_m3 = 1.0 / (6.0 * math.sqrt(3.0))  # 0.09622504486...
    assert max_m3_emp <= sharp_m3 + 1e-12

    return {
        "orig_slots": n,
        "virtual_slots": b,
        "local_error_slope": local_slope,
        "gauge_sweep": gauge_sweep,
        "joint_perturbation": {"err": joint_err, "bound": joint_bound},
        "channel_truncation": {"empirical": empirical_mse, "tail": tail_mse},
        "third_central_moment_audit": {"empirical_max": max_m3_emp, "exact_2pt_max": sharp_m3, "loose_R3_over_4": 0.25},
        "status": "PASS",
    }


def experiment_5():
    """Tests KV.U1g (including sharper TV bound eta/(1+sqrt(1-eta^2))), KV.U2b-c
    irreducible orthogonal needles, exact deletion attainment, and smooth-to-tropical transition."""
    K = 32
    needle_table = []
    for s in [0.1, 2.0, 5.0, 10.0, 20.0]:
        P = softmax(s * np.eye(K), axis=1)
        singular = svd(P, compute_uv=False)
        lam = float((np.exp(s) - 1.0) / (np.exp(s) + K - 1.0))
        assert abs(singular[0] - 1.0) < 1e-12
        assert np.allclose(singular[1:], lam, rtol=1e-11, atol=1e-13)
        for b in [1, 4, 8, 16, 31]:
            U, S, VT = svd(P, full_matrices=False)
            Pb = (U[:, :b] * S[:b]) @ VT[:b]
            rms = float(norm(P - Pb, "fro") / np.sqrt(K))
            floor = lam * math.sqrt((K - b) / K)
            assert abs(rms - floor) < 1e-12
        needle_table.append({"span_s": s, "lambda": lam, "rms_floor_8slots": lam * math.sqrt((K - 8) / K)})

    # Exact deletion bound attained by endpoint values
    z = rng.normal(size=100)
    p = softmax(z)
    retained, deleted = np.arange(15), np.arange(15, 100)
    v = np.zeros(100)
    v[deleted] = 1.0
    F = float(p @ v)
    FS = float(softmax(z[retained]) @ v[retained])
    tau = float(p[deleted].sum())
    assert abs(abs(F - FS) - tau) < 1e-13

    # Bounded-logit recurrent polynomial approximation (KV.U1g) + sharper TV bound check
    n = 1000
    keys = rng.uniform(-1.0, 1.0, size=n)
    values = rng.uniform(-1.0, 1.0, size=n)
    queries = np.linspace(-0.7, 0.7, 51)
    m = 6
    B = 0.7
    moments = np.array([np.sum(keys**j) for j in range(m + 1)])
    value_moments = np.array([np.sum(values * keys**j) for j in range(m + 1)])
    eta = math.exp(2.0 * B) * (B ** (m + 1)) / math.factorial(m + 1)
    bound_loose = float(np.ptp(values) * eta / (1.0 - eta))
    bound_sharp = float(np.ptp(values) * eta / (1.0 + math.sqrt(1.0 - eta**2)))
    max_err = 0.0
    for q in queries:
        exact = float(softmax(q * keys) @ values)
        coeff = np.array([q**j / math.factorial(j) for j in range(m + 1)])
        approx = float((coeff @ value_moments) / (coeff @ moments))
        max_err = max(max_err, abs(exact - approx))
    assert max_err <= bound_sharp + 1e-12
    assert bound_sharp < bound_loose

    return {
        "needle_table": needle_table,
        "deletion_attainment_err": abs(abs(F - FS) - tau),
        "recurrent_poly": {
            "n_tokens": n,
            "state_scalars": 2 * (m + 1),
            "max_err": max_err,
            "bound_sharp": bound_sharp,
            "bound_loose": bound_loose,
        },
        "status": "PASS",
    }


def main():
    t0 = time.time()
    results = {
        "experiment_1": experiment_1(),
        "experiment_2": experiment_2(),
        "experiment_3": experiment_3(),
        "experiment_4": experiment_4(),
        "experiment_5": experiment_5(),
    }
    results["elapsed_seconds"] = round(time.time() - t0, 4)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
