"""
Layer 3 pytest test suite (with adversarial negative controls) for:
Complete Sharp Dimension-Free Resolution and Phase Diagram for Maximal
Gaussian Hyperplane Sections of the Cube (Zvavitch 2008 / AIM Problem 1.34 /
Konig-Koldobsky 2013 Supercritical Regime).
"""

import ast
from pathlib import Path

import mpmath as mp
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_ZF = REPO_ROOT / "verify" / "verify_zero_float.py"

mp.mp.dps = 20


def Z_b(b):
    b = mp.mpf(b)
    if b == 0:
        return mp.mpf(2)
    return mp.sqrt(mp.pi / b) * mp.erf(mp.sqrt(b))


def eps_b(b):
    b = mp.mpf(b)
    if b == 0:
        return mp.mpf(1)
    return 2 * mp.exp(-b) / Z_b(b)


def m2_b(b):
    b = mp.mpf(b)
    if b == 0:
        return mp.mpf(1) / 3
    return (1 - eps_b(b)) / (2 * b)


def M2_b(b):
    b = mp.mpf(b)
    if b == 0:
        return 1 / mp.sqrt(2)
    return mp.sqrt(b / mp.pi) * mp.erf(mp.sqrt(2 * b)) / (mp.erf(mp.sqrt(b)) ** 2)


def L_b(b):
    b = mp.mpf(b)
    if b == 0:
        return mp.sqrt(3 / (2 * mp.pi))
    return mp.sqrt(b / mp.pi) / mp.sqrt(1 - eps_b(b))


def phi_b(b, t):
    b = mp.mpf(b)
    t = mp.mpf(t)
    if t == 0:
        return mp.mpf(1)
    if b == 0:
        return mp.sin(t) / t
    ratio = float(t * t / (4 * b))
    if ratio <= 35.0:
        extra = int(ratio / 2.302585) + 10
        with mp.workdps(mp.mp.dps + extra):
            sb = mp.sqrt(b)
            z = mp.mpc(sb, t / (2 * sb))
            return mp.exp(-t * t / (4 * b)) * mp.re(mp.erf(z)) / mp.erf(sb)
    return (2 / Z_b(b)) * mp.quad(lambda s: mp.cos(t * s) * mp.exp(-b * s * s), [0, 1], method="gauss-legendre")


def A_u_fourier(u, b):
    u = [mp.mpf(x) for x in u]
    norm = mp.sqrt(sum(x * x for x in u))
    u = [x / norm for x in u]
    nz = [x for x in u if x != 0]
    if len(nz) == 1:
        # Exact real-space value A(e_1, gamma_n[b]) = g_b(0) = 1 / Z_b (since phi_b(t) is only conditionally L^1)
        return 1 / Z_b(b)

    def integrand(t):
        prod = mp.mpf(1)
        for uj in nz:
            prod *= phi_b(b, uj * t)
        return prod

    return (1 / mp.pi) * mp.quad(integrand, [0, 3, 7, 13, 22], method="gauss-legendre")


def test_zero_float_ast_audit():
    """Verify verify/verify_zero_float.py contains ZERO float literals, float/complex calls, or float math imports."""
    src = VERIFY_ZF.read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
            float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden:
                bad_imports += 1
    assert (float_lits, float_calls, bad_imports) == (0, 0, 0)


def test_threshold_crossing_positive_and_negative_control():
    """Positive & adversarial negative control around lambda_0 = 0.196262745577..."""
    # Negative control: below lambda_0, M_2(b) > L(b) (subcritical Ball / Konig-Koldobsky regime)
    for b_sub in ["0.0", "0.05", "0.15", "0.196262"]:
        assert M2_b(b_sub) > L_b(b_sub), f"Subcritical regime failed at b={b_sub}"
    # Positive control: above lambda_0, M_2(b) < L(b) (supercritical regime)
    for b_sup in ["0.196263", "0.25", "0.5", "1.0", "2.0", "5.0", "10.0"]:
        assert M2_b(b_sup) < L_b(b_sup), f"Supercritical regime failed at b={b_sup}"


def test_universal_platykurticity():
    """Verify exact platykurticity kappa_4(X^(b)) < 0 across all regimes."""
    for b in ["0.01", "0.1", "0.196263", "0.5", "1.5", "2.0", "5.0"]:
        b_m = mp.mpf(b)
        e = eps_b(b_m)
        k4 = e * (3 - 2 * b_m - 3 * e) / (4 * b_m * b_m)
        assert k4 < 0


def test_standard_cube_r1_crossover_and_negative_control():
    """
    Zvavitch r=1 (b=1/2) sharp dimension threshold:
    - Negative control (n=3, 4, 5): A(u_n, 1/2) < M_2(1/2)
    - Positive control (n=6, 7, 8): M_2(1/2) < A(u_n, 1/2) < L(1/2)
    """
    b = mp.mpf("0.5")
    M2_h = M2_b(b)
    L_h = L_b(b)
    for n in [3, 4, 5]:
        u = [1] * n
        An = A_u_fourier(u, b)
        assert An < M2_h, f"Expected A(u_{n}) < M_2 at b=1/2"
    for n in [6, 7, 8]:
        u = [1] * n
        An = A_u_fourier(u, b)
        assert M2_h < An < L_h, f"Expected M_2 < A(u_{n}) < L at b=1/2"


def test_universal_e1_minimality_and_global_upper_bound():
    """
    Verify Theorem 1 (upper bound max(M_2, L)) and Theorem 3 (lower bound 1/Z_b, equality iff e_1)
    across adversarial directions in dimensions n=3, 4, 5 for both subcritical and supercritical b.
    """
    directions = [
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [10, 1, 1],
        [0.71, 0.70, 0.08],  # near tiny-corner boundary s ~ 0.503
        [0.708, 0.5, 0.4, 0.3],
        [1, 1, 1, 1],
        [3, 2, 1, 1, 1],
    ]
    for b_str in ["0.1", "0.20", "0.5", "1.5"]:
        b = mp.mpf(b_str)
        lo = 1 / Z_b(b)
        hi = max(M2_b(b), L_b(b))
        for u in directions:
            val = A_u_fourier(u, b)
            # Coordinate hyperplane achieves exact lower bound
            if sum(1 for x in u if x != 0) == 1:
                assert abs(val - lo) < mp.mpf("1e-12")
            else:
                assert val > lo, f"Strict minimality of e_1 failed for b={b_str}, u={u}"
            assert val <= hi + mp.mpf("1e-12"), f"Global upper bound failed for b={b_str}, u={u}"


def test_bgmn_strict_improvement_r1():
    """Verify sharp bound strictly beats BGMN (2005) / Zvavitch (2008) for all n >= 3 at r=1."""
    b = mp.mpf("0.5")
    e_half = mp.erf(mp.sqrt(b))
    sharp_c = mp.sqrt(2 * mp.pi) * L_b(b)
    bgmn_c = (1 / e_half) * mp.exp(mp.exp(-b) / (mp.sqrt(2 * mp.pi) * e_half))
    assert sharp_c < bgmn_c
    # Negative control: at n=2, BGMN bound is erf(1) while gamma_1([-1,1]^2 cap u^\perp) <= erf(1) is attained at u_2
    assert (e_half ** 2) * mp.sqrt(2 * mp.pi) * M2_b(b) == pytest.approx(float(mp.erf(1)), rel=1e-12)
    for n in range(3, 15):
        assert (e_half ** n) * sharp_c < mp.erf(mp.sqrt(mp.mpf(n) / (2 * (n - 1)))) ** (n - 1)


def test_cusp_local_maximality_u2_negative_control():
    """
    Verify u_2 is a strict cusp local maximizer EVEN in the supercritical regime b > lambda_0
    where u_n eventually overtakes u_2 (proving first-order phase transition!).
    """
    for b_str in ["0.2", "0.5", "1.5"]:
        b = mp.mpf(b_str)
        M2_v = M2_b(b)
        # Perturb slightly along v = (0, 0, 1) and v = (1, -1, 0)/sqrt(2)
        for u_pert in [[1, 1, 0.02], [1.02, 0.98, 0], [1.01, 0.99, 0.01]]:
            val = A_u_fourier(u_pert, b)
            assert val < M2_v, f"Cusp local maximality failed at b={b_str}, u={u_pert}"
