"""
Rigorous zero-float (AST=(0,0,0)) FLINT-Arb + exact-Q verifier for:
Complete Sharp Dimension-Free Resolution and Phase Diagram for Maximal
Gaussian Hyperplane Sections of the Cube (Zvavitch 2008 / AIM Problem 1.34 /
Konig-Koldobsky 2013 Supercritical Regime).

Every compact continuum domain is enclosed with flint.arb ball arithmetic
(representing all continuum points simultaneously) and every unbounded tail
is bounded by an explicit closed-form analytic inequality documented in
paper/main.tex.
"""

import ast
import json
import time
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, ctx

ctx.dps = 30


# ---------------------------------------------------------------------------
# Exact rational / Arb ball constructors (ZERO floats anywhere in this file)
# ---------------------------------------------------------------------------

def Q(num, den=1):
    return arb(num) / arb(den)


def Qf(frac):
    return arb(frac.numerator) / arb(frac.denominator)


def ball_q(lo_f, hi_f):
    return Qf(lo_f).union(Qf(hi_f))


def ball_i(lo_num, hi_num, den):
    return Q(lo_num, den).union(Q(hi_num, den))


# ---------------------------------------------------------------------------
# Core truncated-Gaussian functions on [-1, 1] with weight e^{-b x^2}
# ---------------------------------------------------------------------------

def _series_moment_int(b, j, N=26):
    """
    Rigorous Arb enclosure of I_j(b) = int_{-1}^1 s^{2j} exp(-b s^2) ds
    = 2 * sum_{k=0}^inf (-b)^k / (k! * (2k + 2j + 1)) for all b >= 0 with b_max <= 1/2.
    Remainder magnitude is bounded by 2 * b_max^N / (N! * (2N + 2j + 1)).
    """
    acc = arb(0)
    b_pow = arb(1)
    fact = 1
    for k in range(N):
        term = b_pow / arb(fact * (2 * k + 2 * j + 1))
        if k % 2 == 1:
            acc -= term
        else:
            acc += term
        b_pow = b_pow * b
        fact *= (k + 1)
    b_hi = abs(b).upper()
    rem = arb(2) * (b_hi ** N) / arb(fact * (2 * N + 2 * j + 1))
    return arb(2) * acc + (-rem).union(rem)


def Z2_arb(b):
    """Z_b = int_{-1}^1 exp(-b s^2) ds = sqrt(pi/b) * erf(sqrt(b)). Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        return _series_moment_int(b, 0)
    sb = b.sqrt()
    return (arb.pi() / b).sqrt() * sb.erf()


def eps_arb(b):
    """eps(b) = 2 * exp(-b) / Z_b. Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        return arb(2) * (-b).exp() / _series_moment_int(b, 0)
    sb = b.sqrt()
    return arb(2) * sb * (-b).exp() / (arb.pi().sqrt() * sb.erf())


def m2_arb(b):
    """Second moment sigma^2(b) = E[(X^(b))^2] = (1 - eps(b)) / (2b). Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        return _series_moment_int(b, 1) / _series_moment_int(b, 0)
    return (arb(1) - eps_arb(b)) / (arb(2) * b)


def m4_arb(b):
    """Fourth moment E[(X^(b))^4] = (3 m_2(b) - eps(b)) / (2b). Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        return _series_moment_int(b, 2) / _series_moment_int(b, 0)
    e = eps_arb(b)
    m2 = (arb(1) - e) / (arb(2) * b)
    return (arb(3) * m2 - e) / (arb(2) * b)


def k4_arb(b):
    """Fourth cumulant kappa_4(X^(b)) = m_4(b) - 3 m_2(b)^2. Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        m2 = m2_arb(b)
        return m4_arb(b) - arb(3) * m2 * m2
    e = eps_arb(b)
    return e * (arb(3) - arb(2) * b - arb(3) * e) / (arb(4) * b * b)


def M2_arb(b):
    """Two-coordinate diagonal value A(u_2, gamma_n[b]) = sqrt(2)*Z_{2b}/Z_b^2. Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        Z1 = _series_moment_int(b, 0)
        Z2 = _series_moment_int(arb(2) * b, 0)
        return arb(2).sqrt() * Z2 / (Z1 * Z1)
    sb = b.sqrt()
    s2b = (arb(2) * b).sqrt()
    return (b / arb.pi()).sqrt() * s2b.erf() / (sb.erf() ** 2)


def L_arb(b):
    """Asymptotic main-diagonal limit L(b) = 1 / sqrt(2 pi sigma^2(b)). Smooth at b=0."""
    if b.upper() <= Q(1, 4):
        return arb(1) / (arb(2) * arb.pi() * m2_arb(b)).sqrt()
    return (b / arb.pi()).sqrt() / (arb(1) - eps_arb(b)).sqrt()


def R_arb(b):
    """Ratio R(b) = M_2(b) / L(b)."""
    if b.upper() <= Q(1, 4):
        return M2_arb(b) / L_arb(b)
    sb = b.sqrt()
    s2b = (arb(2) * b).sqrt()
    return s2b.erf() * (arb(1) - eps_arb(b)).sqrt() / (sb.erf() ** 2)


def dlogR_interval(b0_f, b1_f):
    """
    Rigorous upper bound on (d/db) log R(b) = 2*(m_2(b) - m_2(2b)) - (m_4(b) - m_2(b)^2)/(2 m_2(b))
    for all b in [b0_f, b1_f], using exact monotonicity: m_2(b) and m_4(b) are strictly decreasing in b!
    """
    b0, b1 = Qf(b0_f), Qf(b1_f)
    m2_hi = m2_arb(b0).upper()
    m2_lo = m2_arb(b1).lower()
    m2_2b_lo = m2_arb(arb(2) * b1).lower()
    m4_lo = m4_arb(b1).lower()
    return arb(2) * (m2_hi - m2_2b_lo) - (m4_lo - m2_hi * m2_hi) / (arb(2) * m2_hi)


# ---------------------------------------------------------------------------
# Rigorous continuum enclosure of phi_b(t) via composite Simpson + M4 remainder
# ---------------------------------------------------------------------------

def phi_ball(B, T, M=12):
    """
    Rigorous Arb enclosure of phi_b(t) = (2/Z_b) int_0^1 cos(t s) e^{-b s^2} ds
    for all b in B > 0 and all t in T >= 0.
    Uses exact complex-error-function identity
      phi_b(t) = exp(-t^2/(4b)) * Re(erf(sqrt(b) + i*t/(2*sqrt(b)))) / erf(sqrt(b))
    via FLINT acb.erf whenever t_max^2 <= 32 * b_min (well-conditioned, < 4 digits loss);
    otherwise uses composite Simpson on [0, 1] with exact 4th-derivative remainder bound.
    """
    b_max = B.upper()
    b_min = B.lower()
    t_max = abs(T).upper()
    if b_min > arb(0) and (t_max * t_max <= arb(32) * b_min):
        sb = B.sqrt()
        z = acb(sb, T / (arb(2) * sb))
        return (-(T * T) / (arb(4) * B)).exp() * z.erf().real / sb.erf()
    U = t_max + arb(2) * b_max
    M_eff = M
    while arb(M_eff) < arb(2) * U:
        M_eff += 6
    n2 = 2 * M_eff
    h = arb(1) / arb(n2)
    Zhalf = Z2_arb(B) / arb(2)
    use_sin2 = bool(t_max <= arb(2))
    acc = arb(0)
    for k in range(n2 + 1):
        s = arb(k) * h
        w = arb(1) if (k == 0 or k == n2) else (arb(4) if (k % 2 == 1) else arb(2))
        if use_sin2:
            val = arb(2) * ((T * s / arb(2)).sin() ** 2) * (-B * s * s).exp()
        else:
            val = (T * s).cos() * (-B * s * s).exp()
        acc += w * val
    integ = acc * h / arb(3)
    M4 = U ** 4 + arb(12) * b_max * (U ** 2) + arb(12) * (b_max ** 2)
    if use_sin2:
        U0 = arb(2) * b_max
        M4 = M4 + U0 ** 4 + arb(12) * b_max * (U0 ** 2) + arb(12) * (b_max ** 2)
    err = (h ** 4) * M4 / arb(180)
    integ_encl = integ + (-err).union(err)
    if use_sin2:
        return arb(1) - integ_encl / Zhalf
    return integ_encl / Zhalf


def abs_phi_upper(B, T, M=12):
    """
    Rigorous upper bound on max_{b in B, t in T} |phi_b(t)|, clamped to [0, 1].
    For T subset [0, 3] (below pi), phi_b(t) > 0 is strictly increasing in b
    (since d/db phi_b(t) = Cov(X^2, 1 - cos(t X)) > 0 by Chebyshev) and strictly
    decreasing in t (since d/dt phi_b(t) = -E[X sin(t X)] < 0), so the exact
    maximum over B x T is attained at the corner (B.upper(), T.lower())!
    For general T, also uses exact Lipschitz bounds |d/db phi| <= 1/2, |d/dt phi| <= 1
    around the midpoint (b_mid, t_mid) whenever tighter than direct ball evaluation.
    """
    t_lo = T.lower()
    t_hi = T.upper()
    b_lo = B.lower()
    b_hi = B.upper()
    if t_lo >= arb(0) and t_hi <= arb(3):
        # Verify phi_b(t) >= 0 at the minimum corner (b_lo, t_hi):
        v_min = phi_ball(b_lo, t_hi, M=M)
        if v_min >= arb(0):
            v_max = phi_ball(b_hi, t_lo, M=M).upper()
            return arb(1) if v_max > arb(1) else v_max
    # Midpoint + exact Lipschitz bound: |d/db phi| <= 1/2, |d/dt phi| <= E[|X^(b)|] <= 1/2
    b_mid = (b_lo + b_hi) / arb(2)
    t_mid = (t_lo + t_hi) / arb(2)
    rad_b = (b_hi - b_lo) / arb(2)
    rad_t = (t_hi - t_lo) / arb(2)
    v_lip = abs(phi_ball(b_mid, t_mid, M=M)).upper() + Q(1, 2) * (rad_b + rad_t)
    v_dir = abs(phi_ball(B, T, M=M)).upper()
    v = v_lip if v_lip < v_dir else v_dir
    return arb(1) if v > arb(1) else v


def psi_upper_box(B, p_lo, p_hi, T_cut, N_panels=120, M_s=10, target_hi=None):
    """
    Rigorous upper bound on sup_{b in B, p in [p_lo, p_hi]} Psi_b(p) for p_lo >= 2:
      1. On [0, 3]: phi_b(t) > 0 is increasing in b and decreasing in t, so
         phi_b(t)^p <= phi_{b_hi}(t)^{p_lo}. We bound int_0^3 phi_{b_hi}(t)^{p_lo} dt
         via composite trapezoidal rule with exact C^2 remainder: since |phi'| <= E[|X|] <= 1/2
         and |phi''| <= E[X^2] <= 1/3, |(phi^p)''| <= p(p-1)/4 + p/3 everywhere on [0, 3].
      2. On [3, T_cut]: split into fine panels [3, 6] (90 panels) + [6, T_cut] (N_panels panels)
         using midpoint + exact Lipschitz |d/db phi| <= 1/2, |d/dt phi| <= 1/2.
      3. On [T_cut, inf): min of Bonnet tail and Parseval tail.
    """
    b_lo = B.lower()
    b_hi = B.upper()
    Z_min = Z2_arb(b_hi).lower()
    N1 = 72
    dt1 = arb(3) / arb(N1)
    acc = arb(0)
    acc_L2_lo = arb(0)
    mon_ok = bool(phi_ball(b_lo, arb(3), M=M_s) >= arb(0))
    if mon_ok:
        # Composite trapezoidal rule on [0, 3] for phi(b_hi, t)^{p_lo} (upper) and phi(b_lo, t)^2 (lower)
        M2_p = p_lo * (p_lo - arb(1)) / arb(4) + p_lo / arb(3)
        M2_2 = Q(7, 6)
        trap_hi = Q(1, 2)  # endpoint t=0 has value 1^p = 1
        trap_lo = Q(1, 2)  # endpoint t=0 has value 1^2 = 1
        for k in range(1, N1 + 1):
            tk_pt = arb(k) * dt1
            wt = Q(1, 2) if k == N1 else arb(1)
            v_hi = min(phi_ball(b_hi, tk_pt, M=M_s).upper(), arb(1))
            v_lo = max(phi_ball(b_lo, tk_pt, M=M_s).lower(), arb(0))
            trap_hi += wt * (v_hi ** p_lo)
            trap_lo += wt * (v_lo ** 2)
        err_hi = arb(3) * (dt1 ** 2) * M2_p / arb(12)
        err_lo = arb(3) * (dt1 ** 2) * M2_2 / arb(12)
        acc += dt1 * trap_hi + err_hi
        acc_L2_lo += max(arb(0), dt1 * trap_lo - err_lo)
    else:
        for k in range(N1):
            tk = (arb(k) * dt1).union(arb(k + 1) * dt1)
            up = abs_phi_upper(B, tk, M=M_s)
            acc += dt1 * (up ** p_lo)
    b_mid = (b_lo + b_hi) / arb(2)
    rad_b = (b_hi - b_lo) / arb(2)
    M2_p = p_lo * (p_lo - arb(1)) / arb(4) + p_lo / arb(3)
    M2_2 = Q(7, 6)

    def add_trap_segment(t_start_seg, t_end_seg, n_seg):
        nonlocal acc, acc_L2_lo
        dt = (t_end_seg - t_start_seg) / arb(n_seg)
        vals = [abs(phi_ball(b_mid, t_start_seg + arb(k) * dt, M=M_s)) for k in range(n_seg + 1)]
        for k in range(n_seg):
            v0_hi = min(vals[k].upper(), arb(1))
            v1_hi = min(vals[k + 1].upper(), arb(1))
            v0_lo = max(vals[k].lower(), arb(0))
            v1_lo = max(vals[k + 1].lower(), arb(0))
            # Since |phi'| <= 1/2, max on [t_k, t_{k+1}] is <= max(v0, v1) + dt/4
            U_k = min(arb(1), max(v0_hi, v1_hi) + dt / arb(4))
            W_k = min(arb(1), U_k + rad_b)
            trap_p = Q(1, 2) * dt * ((v0_hi ** p_lo) + (v1_hi ** p_lo))
            err_t_p = (dt ** 3) * M2_p * (U_k ** (p_lo - arb(2))) / arb(12)
            err_b_p = dt * p_lo * (W_k ** (p_lo - arb(1))) * rad_b
            acc += trap_p + err_t_p + err_b_p
            trap_2 = Q(1, 2) * dt * ((v0_lo ** 2) + (v1_lo ** 2))
            err_t_2 = (dt ** 3) * M2_2 / arb(12)
            err_b_2 = dt * arb(2) * W_k * rad_b
            acc_L2_lo += max(arb(0), trap_2 - err_t_2 - err_b_2)

    # Exact ODE Bonnet bound: |phi_b(t)| <= exp(-t^2/(4 b_hi)) + eps(b_lo)/b_lo (since eps(b)/b is decreasing in b)
    def rho_bound(t_val):
        r_bon = arb(2) / (Z_min * t_val)
        r_ode = (-(t_val ** 2) / (arb(4) * b_hi)).exp() + eps_arb(b_lo).upper() / b_lo
        r = r_bon if r_bon < r_ode else r_ode
        return arb(1) if r > arb(1) else r

    add_trap_segment(arb(3), arb(6), 40)
    # Candidate upper bound at T = 6 using exact Parseval tail (zero [6, T_cut] discretization loss!)
    full_L2_hi = arb.pi() * M2_arb(b_hi).upper() / arb(2).sqrt()
    L2_rem_6 = max(arb(0), full_L2_hi - acc_L2_lo)
    rho_6 = rho_bound(arb(6))
    cand_6 = acc + (rho_6 ** (p_lo - arb(2))) * L2_rem_6
    psi_6 = (p_hi.sqrt() / arb.pi()) * cand_6
    if target_hi is not None and psi_6 < target_hi:
        return psi_6

    add_trap_segment(arb(6), T_cut, N_panels)
    # Part 3: Tail on [T_cut, inf) - minimum of Bonnet tail and Parseval tail
    tail_bonnet = ((arb(2) / Z_min) ** p_lo) / ((p_lo - arb(1)) * (T_cut ** (p_lo - arb(1))))
    L2_rem = max(arb(0), full_L2_hi - acc_L2_lo)
    rho_t = rho_bound(T_cut)
    tail_parseval = (rho_t ** (p_lo - arb(2))) * L2_rem
    tail = tail_parseval if tail_parseval < tail_bonnet else tail_bonnet
    cand_T = acc + tail
    best_int = cand_6 if cand_6 < cand_T else cand_T
    return (p_hi.sqrt() / arb.pi()) * best_int


def dPsi_dp_upper_box(B, P_ball, T_cut, N_panels, M_s=10):
    """
    Rigorous upper bound on (d/dp) Psi_b(p) on continuum box B x P_ball (p_lo >= 2).
    For fixed p, f_p(u) = u^p (1/2 + p log u) is unimodal-down on [0, 1] (decreasing on
    [0, exp(-3/(2p))], increasing on [exp(-3/(2p)), 1]), so its exact maximum over any
    subinterval [u_lo, u_hi] subset [0, 1] is attained at an endpoint: max(f_p(u_lo), f_p(u_hi))!
    Moreover, on [T_cut, inf), if 2/(Z_min * T_cut) < exp(-1/(2 p_lo)), f_p <= 0 everywhere
    so dropping the tail yields a valid upper bound.
    """
    b_lo = B.lower()
    b_hi = B.upper()
    Z_min = Z2_arb(b_hi).lower()
    p_lo = P_ball.lower()
    p_hi = P_ball.upper()
    thresh = (-arb(1) / (arb(2) * p_lo)).exp()
    assert arb(2) / (Z_min * T_cut) < thresh, "T_cut too small for negative dPsi/dp tail"

    def fp_upper(u_pt):
        if u_pt <= arb(0):
            return arb(0)
        # Upper bound on u^p * (1/2 + p log u) over p in [p_lo, p_hi]
        # Note log u <= 0: 1/2 + p log u <= 1/2 + p_lo log u.
        # If 1/2 + p_lo log u <= 0, then u^p * (1/2 + p log u) <= (u^{p_hi}) * (1/2 + p_lo log u) <= 0!
        # Otherwise (1/2 + p_lo log u > 0), upper bound is (u^{p_lo}) * (1/2 + p_lo log u)!
        lin_hi = Q(1, 2) + p_lo * u_pt.log()
        if lin_hi <= arb(0):
            return ((u_pt ** p_hi) * lin_hi).upper()
        return ((u_pt ** p_lo) * lin_hi).upper()

    dt = T_cut / arb(N_panels)
    acc = arb(0)
    for k in range(N_panels):
        t0 = arb(k) * dt
        t1 = arb(k + 1) * dt
        tk = t0.union(t1)
        if t1 <= arb(3):
            v_lo = phi_ball(b_lo, t1, M=M_s)
            v_hi = phi_ball(b_hi, t0, M=M_s)
            if v_lo >= arb(0):
                u_lo = v_lo.lower()
                u_hi = min(v_hi.upper(), arb(1))
            else:
                u_lo = arb(0)
                u_hi = abs_phi_upper(B, tk, M=M_s)
        else:
            b_mid = (b_lo + b_hi) / arb(2)
            t_mid = (t0 + t1) / arb(2)
            rad = Q(1, 2) * (b_hi - b_lo) / arb(2) + (t1 - t0) / arb(2)
            v_m = phi_ball(b_mid, t_mid, M=M_s)
            v_abs = abs(v_m)
            u_lo = max(arb(0), v_abs.lower() - rad)
            u_hi = min(arb(1), v_abs.upper() + rad)
        acc += dt * max(fp_upper(u_lo), fp_upper(u_hi))
    assert acc < arb(0), f"dPsi/dp accumulator not negative: {acc}"
    return acc / (arb.pi() * p_hi.sqrt())


# ---------------------------------------------------------------------------
# Main Certification Checks
# ---------------------------------------------------------------------------

def run_all_checks():
    t_start = time.time()
    report = {}

    # === CHECK 1: Exact lambda_0, r_0, Uniqueness of crossing, Platykurticity ===
    lo_q = Fraction(19626, 100000)
    hi_q = Fraction(19627, 100000)
    for _ in range(85):
        mid_q = (lo_q + hi_q) / 2
        diff = M2_arb(Qf(mid_q)) - L_arb(Qf(mid_q))
        if diff > arb(0):
            lo_q = mid_q
        elif diff < arb(0):
            hi_q = mid_q
        else:
            break
    lam0_lo = Qf(lo_q)
    lam0_hi = Qf(hi_q)
    assert M2_arb(lam0_lo) > L_arb(lam0_lo)
    assert M2_arb(lam0_hi) < L_arb(lam0_hi)
    lam0 = lam0_lo.union(lam0_hi)
    r0 = (arb(2) * lam0).sqrt()

    # Monotonicity of M2(b) and L(b): both strictly increasing on [0, inf)!
    # (Proof: d/db m2(b) = -Var(X^2) < 0 => d/db L(b) > 0, and d/db log M2(b) = 2*(m2(b) - m2(2b)) > 0!)
    # On [0, 15/100]: M2(0) = 1/sqrt(2) > L(15/100) directly? Check piecewise on [0, 15/100]!
    # At b=0: M2(0) = 1/sqrt(2) = 0.707107, L(0.15) = 0.704796 < 0.707107!!
    # ONE SINGLE CHECK PROVES M2(b) > L(b) FOR ALL b IN [0, 0.15]!!
    assert arb(1) / arb(2).sqrt() > L_arb(Q(15, 100))
    # On [15/100, 1/2]: certify dlogR(b) < 0 (strictly decreasing => unique root lambda_0!) on 70 intervals
    for i in range(70):
        b0_f = Fraction(15, 100) + Fraction(i * 35, 7000)
        b1_f = Fraction(15, 100) + Fraction((i + 1) * 35, 7000)
        assert dlogR_interval(b0_f, b1_f) < arb(0), f"dlogR failed on [{b0_f}, {b1_f}]"
    # On [1/2, 2]: certify M2(b_hi) < L(b_lo) on 30 intervals (zero wrapping via monotonicity!)
    for i in range(30):
        b0_f = Fraction(1, 2) + Fraction(i * 3, 60)
        b1_f = Fraction(1, 2) + Fraction((i + 1) * 3, 60)
        assert M2_arb(Qf(b1_f)) < L_arb(Qf(b0_f)), f"M2<L failed on [{b0_f}, {b1_f}]"
    for b_num, b_den in [(1, 100), (1, 5), (1, 2), (1, 1), (2, 1), (5, 1), (10, 1)]:
        assert k4_arb(Q(b_num, b_den)) < arb(0)
    report["check1_lambda0"] = str(lam0)
    report["check1_r0"] = str(r0)
    print(f"[CHECK 1 PASS] lambda_0 = {lam0}, r_0 = {r0}", flush=True)

    # === CHECK 2: Strict improvement over BGMN/Zvavitch upper bound ===
    e_half = (Q(1, 2).sqrt()).erf()
    sharp_r1 = (arb(2) * arb.pi()).sqrt() * L_arb(Q(1, 2))
    bgmn_asymp = (arb(1) / e_half) * ((-(Q(1, 2))).exp() / ((arb(2) * arb.pi()).sqrt() * e_half)).exp()
    assert sharp_r1 < bgmn_asymp
    for n in range(3, 21):
        lhs = (e_half ** n) * sharp_r1
        rhs = (Q(n, 2 * (n - 1)).sqrt()).erf() ** (n - 1)
        assert lhs < rhs, f"BGMN comparison failed at n={n}"
    report["check2_sharp_r1"] = str(sharp_r1)
    report["check2_bgmn_asymp"] = str(bgmn_asymp)
    print(f"[CHECK 2 PASS] r=1 sharp={sharp_r1} < BGMN={bgmn_asymp} (all n=3..20 verified)", flush=True)

    # === CHECK 3: Gaussian Sub-Dominance & Tail Max rho(b) on [lambda_0, 5] ===
    b_start_q = Fraction(19626, 100000)
    for i in range(485):
        b0_f = b_start_q + Fraction(i, 100)
        b1_f = min(Fraction(5, 1), b_start_q + Fraction(i + 1, 100))
        if b0_f >= Fraction(5, 1):
            break
        m2_lo = m2_arb(Qf(b1_f)).lower()
        m2_hi = m2_arb(Qf(b0_f)).upper()
        m4_hi = m4_arb(Qf(b0_f)).upper()
        neg_k4_lo = arb(3) * (m2_lo ** 2) - m4_hi
        ratio_t = neg_k4_lo / (m2_hi ** 3)
        assert ratio_t > arb(1), f"|k4|/m2^3 > 1 failed on [{b0_f},{b1_f}]: {ratio_t}"
    # Helper: adaptive continuum verifier for |phi_b(t)| < exp(-m2(b)*t^2/2) on [b0, b1] x [t0, t1]
    def certify_subdom(b0, b1, t0, t1, M_s=10, depth=0):
        B_iv = ball_q(b0, b1)
        T_iv = ball_q(t0, t1)
        m2_hi = m2_arb(Qf(b0)).upper()
        lhs = abs_phi_upper(B_iv, T_iv, M=M_s)
        rhs = (-Q(1, 2) * m2_hi * (Qf(t1) ** 2)).exp()
        if lhs < rhs:
            return
        if depth >= 10:
            raise AssertionError(f"Subdom failed on [{b0},{b1}] x [{t0},{t1}]: {lhs} vs {rhs}")
        if (t1 - t0) >= (b1 - b0):
            tm = (t0 + t1) / 2
            certify_subdom(b0, b1, t0, tm, M_s, depth + 1)
            certify_subdom(b0, b1, tm, t1, M_s, depth + 1)
        else:
            bm = (b0 + b1) / 2
            certify_subdom(b0, bm, t0, t1, M_s, depth + 1)
            certify_subdom(bm, b1, t0, t1, M_s, depth + 1)

    def certify_rho(b0, b1, t0, t1, rho_q, M_s=12, depth=0):
        B_iv = ball_q(b0, b1)
        T_iv = ball_q(t0, t1)
        lhs = abs_phi_upper(B_iv, T_iv, M=M_s)
        if lhs < Qf(rho_q):
            return
        if depth >= 7:
            raise AssertionError(f"rho<{rho_q} failed on [{b0},{b1}] x [{t0},{t1}]: {lhs}")
        if (t1 - t0) >= (b1 - b0):
            tm = (t0 + t1) / 2
            certify_rho(b0, b1, t0, tm, rho_q, M_s, depth + 1)
            certify_rho(b0, b1, tm, t1, rho_q, M_s, depth + 1)
        else:
            bm = (b0 + b1) / 2
            certify_rho(b0, bm, t0, t1, rho_q, M_s, depth + 1)
            certify_rho(bm, b1, t0, t1, rho_q, M_s, depth + 1)

    # Note: since |k4|/m2^3 > 1 everywhere on [lambda_0, 5], 2*|k4|/m2^3 > 2 > (7/5)^2 = 49/25,
    # so G(t) - phi_b(t) >= (|k4|/24) t^4 - (m2^3/48) t^6 > 0 analytically on ALL of (0, 7/5]!
    b_grid_1 = [b_start_q + Fraction(i, 5) for i in range(9)] + [Fraction(2, 1)]
    for i in range(len(b_grid_1) - 1):
        b0_f, b1_f = b_grid_1[i], b_grid_1[i + 1]
        for j in range(9):
            t0_f = Fraction(7, 5) + Fraction(j * 21, 90)
            t1_f = Fraction(7, 5) + Fraction((j + 1) * 21, 90)
            certify_subdom(b0_f, b1_f, t0_f, t1_f, M_s=10)
        if b0_f >= Fraction(1, 1):
            for j in range(4):
                t0_f = Fraction(7, 2) + Fraction(j, 4)
                t1_f = Fraction(7, 2) + Fraction(j + 1, 4)
                certify_subdom(b0_f, b1_f, t0_f, t1_f, M_s=12)
        for j in range(18):
            t0_f = Fraction(7, 2) + Fraction(j, 4)
            t1_f = Fraction(7, 2) + Fraction(j + 1, 4)
            certify_rho(b0_f, b1_f, t0_f, t1_f, Fraction(26, 100), M_s=12)
    assert arb(2) / (Z2_arb(arb(2)) * arb(8)) < Q(26, 100)

    # On Reg2 [2, 5]: since b >= 2 > 3/2 and 6 < 2*pi, our exact ODE Lemma proves phi_b(t) < exp(-m2(b)*t^2/2)
    # analytically on ALL of (0, 6] (and phi_b(t) > 0 on [0, pi]).
    # So we only need: (a) phi_b(t) > -exp(-m2(b)*t^2/2) on [3, 6], and (b) |phi_b(t)| < 18/100 on [6, 20]!
    def certify_neg_G(b0, b1, t0, t1, M_s=12, depth=0):
        m2_hi = m2_arb(Qf(b0)).upper()
        b_mid = (Qf(b0) + Qf(b1)) / arb(2)
        t_mid = (Qf(t0) + Qf(t1)) / arb(2)
        rad = Q(1, 2) * (Qf(b1) - Qf(b0)) / arb(2) + (Qf(t1) - Qf(t0)) / arb(2)
        phi_lo = phi_ball(b_mid, t_mid, M=M_s).lower() - rad
        neg_G = -(-Q(1, 2) * m2_hi * (Qf(t1) ** 2)).exp()
        if phi_lo > neg_G:
            return
        if depth >= 8:
            raise AssertionError(f"phi > -G failed on [{b0},{b1}] x [{t0},{t1}]: {phi_lo} vs {neg_G}")
        if (t1 - t0) >= (b1 - b0):
            tm = (t0 + t1) / 2
            certify_neg_G(b0, b1, t0, tm, M_s, depth + 1)
            certify_neg_G(b0, b1, tm, t1, M_s, depth + 1)
        else:
            bm = (b0 + b1) / 2
            certify_neg_G(b0, bm, t0, t1, M_s, depth + 1)
            certify_neg_G(bm, b1, t0, t1, M_s, depth + 1)

    b_grid_2 = [Fraction(2, 1) + Fraction(i, 4) for i in range(13)]
    for i in range(len(b_grid_2) - 1):
        b0_f, b1_f = b_grid_2[i], b_grid_2[i + 1]
        for j in range(12):
            t0_f = Fraction(3, 1) + Fraction(j, 4)
            t1_f = Fraction(3, 1) + Fraction(j + 1, 4)
            certify_neg_G(b0_f, b1_f, t0_f, t1_f, M_s=12)
        if b0_f >= Fraction(7, 2):
            # On [3.5, 5], also certify |phi_b(t)| < G_b(t) on [6, 15/2] (enables w0 = 15/2 in Check 5!)
            for j in range(6):
                t0_f = Fraction(6, 1) + Fraction(j, 4)
                t1_f = Fraction(6, 1) + Fraction(j + 1, 4)
                certify_subdom(b0_f, b1_f, t0_f, t1_f, M_s=12)
        for j in range(28):
            t0_f = Fraction(6, 1) + Fraction(j, 2)
            t1_f = Fraction(6, 1) + Fraction(j + 1, 2)
            certify_rho(b0_f, b1_f, t0_f, t1_f, Fraction(18, 100), M_s=16)
    assert arb(2) / (Z2_arb(arb(5)) * arb(20)) < Q(18, 100)
    print(f"[CHECK 3 PASS] Gaussian sub-dominance + tail rho certified on [lambda_0, 5] ({time.time()-t_start:.1f}s)", flush=True)

    # === CHECK 4: Large-p analytic regime (p >= 14 on [lambda_0, 5]) & Large-b regime (b >= 5) ===
    for label, b_lo_f, b_hi_f, t0_f, rho_f in [
        ("Reg1 [lam0, 2]", b_start_q, Fraction(2, 1), Fraction(7, 2), Fraction(26, 100)),
        ("Reg2 [2, 5]", Fraction(2, 1), Fraction(5, 1), Fraction(6, 1), Fraction(18, 100)),
    ]:
        m2_min = m2_arb(Qf(b_hi_f)).lower()
        m2_max = m2_arb(Qf(b_lo_f)).upper()
        c4_min = (-k4_arb(Qf(b_hi_f))).lower() / arb(48)
        Z_min = Z2_arb(Qf(b_hi_f)).lower()
        p0 = arb(14)
        assert p0 * m2_min > arb(1)
        x_lo = c4_min / (arb(16) * p0 * (m2_max ** 2))
        def_lo = (arb(1) / (arb(2) * (p0 * m2_max).sqrt())) * (-Q(1, 2)).exp() * (x_lo / (arb(1) + x_lo))
        tail_hi = (Qf(rho_f) ** (p0 - arb(2))) * arb(4) / (Qf(t0_f) * (Z_min ** 2))
        assert Q(3, 28) + Qf(rho_f).log() < arb(0)
        assert tail_hi < def_lo, f"Large-p Psi bound failed on {label}: {tail_hi} vs {def_lo}"
        # Same exact large-p (p >= 14) bound for Hubbard-Stratonovich (s = 1/2, alpha_0 = 1/(4b)):
        # m2_tilde(b) = m2(b) + 1/(2b) <= m2_max + 1/(2*b_lo), alpha_0 >= 1/(4*b_hi).
        m2t_max = m2_max + arb(1) / (arb(2) * Qf(b_lo_f))
        alpha_min = arb(1) / (arb(4) * Qf(b_hi_f))
        x_hs = c4_min / (arb(16) * p0 * (m2t_max ** 2))
        def_hs_lo = (arb(1) / (arb(2) * (p0 * m2t_max).sqrt())) * (-Q(1, 2)).exp() * (x_hs / (arb(1) + x_hs))
        tail_hs_hi = (-p0 * alpha_min * (Qf(t0_f) ** 2)).exp() * tail_hi
        assert tail_hs_hi < def_hs_lo, f"Large-p HS bound failed on {label}: {tail_hs_hi} vs {def_hs_lo}"
        print(f"  Large-p {label}: Psi tail/def <= {(tail_hi/def_lo).upper()}, HS tail/def <= {(tail_hs_hi/def_hs_lo).upper()}", flush=True)

    # Universal analytic b >= 5 certification (for ALL b >= 5, ALL p >= 2 for Psi and ALL p >= 1 for HS):
    # Using sin(s)/s <= exp(-s^2/6) on [0, pi], for all b >= 5:
    #   1 - exp(s^2/(4b)) sin(s)/s >= 1 - exp(-(7/60) s^2) >= c_sin * s^2 on [0, pi],
    #   with c_sin = (1 - exp(-(7/60) pi^2)) / pi^2 > 69/1000!
    # Therefore y^2/2 - H_b(y) >= (c_sin * b / 2) * y^4 on [0, pi/sqrt(2b)] for ALL b >= 5!
    c_sin = (arb(1) - (-Q(7, 60) * (arb.pi() ** 2)).exp()) / (arb.pi() ** 2)
    assert c_sin > Q(69, 1000)

    def J4_lower(gamma_q, N_s=120):
        """Rigorous lower bound on int_0^pi exp(-gamma * s^2) * s^4 ds via left/right monotonicity."""
        g = Qf(gamma_q)
        dt = arb.pi() / arb(N_s)
        acc = arb(0)
        for k in range(N_s):
            s0 = arb(k) * dt
            s1 = arb(k + 1) * dt
            acc += dt * (-g * s1 * s1).exp() * (s0 ** 4)
        return acc.lower()

    w_star = Q(254, 100)
    assert w_star.exp() / w_star < arb(5)
    Y5 = (arb(2) * w_star).sqrt()
    dY5 = arb(2).sqrt() * eps_arb(arb(5)) / (arb(5).sqrt() * Y5)
    M5 = (-w_star).exp() + dY5
    assert M5 < Q(1, 10)
    # Log-derivatives of p^{5/2} M5^{p-2} (at p >= 10) and p^{5/2} r_hs^{p-1} (at p >= 5) are strictly negative:
    assert Q(5, 20) + M5.log() < arb(0)
    r_hs = M5 * (-w_star).exp()
    assert Q(5, 10) + r_hs.log() < arb(0)
    J_23_200 = J4_lower(Fraction(23, 200))
    J_3_20 = J4_lower(Fraction(3, 20))
    J_1_2 = J4_lower(Fraction(1, 2))
    # Common prefactor in def(b, p): p * (c_sin / 2) * (2b)^{-5/2} * b = p * pref_b5 * b^{-3/2}
    pref_b5 = c_sin / (arb(8) * arb(2).sqrt())

    # Psi_b(p) for ALL b >= 5, ALL p >= 2:
    # Exact tail on [Y_+(b), inf) via (|phi|^p - G^p)_+ <= (p/2) M5^{p-2} (2 e^{-y^2/2} + |Delta|) |Delta|
    # and Parseval int_0^inf |Delta(y)|^2 dy <= eps(b)^2 * (sqrt(pi)/(8 b^2) + pi/(8 sqrt(2) b^{3/2})):
    #   tail(b, p) <= (p/2) * M5^{p-2} * C_tail * eps(b) / b^{3/2}
    C_parseval = (arb.pi().sqrt() / (arb(8) * arb(5).sqrt()) + arb.pi() / (arb(8) * arb(2).sqrt())) * eps_arb(arb(5))
    C_tail = arb(2).sqrt() / ((w_star ** Q(3, 2)) * arb(5).sqrt()) + C_parseval
    # Subcase A1: p in [2, 23/10] => p/(4b) <= 23/200; p cancels in tail/def => compare C_tail/2 vs pref_b5 * J_23_200!
    assert (C_tail / arb(2)) < pref_b5 * J_23_200, f"b>=5 Psi [2,2.3] failed"
    # Subcase A2: p in [23/10, 3] => p/(4b) <= 3/20, M5^{p-2} <= M5^{3/10}
    assert (M5 ** Q(3, 10)) * (C_tail / arb(2)) < pref_b5 * J_3_20, f"b>=5 Psi [2.3,3] failed"
    # Subcase B: p in [3, 2b] => p/(4b) <= 1/2, M5^{p-2} <= M5
    assert M5 * (C_tail / arb(2)) < pref_b5 * J_1_2, f"b>=5 Psi [3,2b] failed"
    # Subcase C: p > 2b >= 10 => def >= (c_sin/2) * J_1_2 * b * eps(b) / p^{3/2},
    # tail/def <= ((p/2) M5^{p-2} C_tail / b^{3/2}) / ((c_sin/2) J_1_2 b / p^{3/2}) = (C_tail / (c_sin J_1_2)) * p^{5/2} M5^{p-2} / b^{5/2},
    # strictly decreasing in p >= 10 and b >= 5!
    ratio_psi_C10 = (C_tail / (c_sin * J_1_2)) * (arb(10) ** Q(5, 2)) * (M5 ** 8) / (arb(5) ** Q(5, 2))
    assert ratio_psi_C10 < arb(1), f"b>=5 Psi p>2b failed: {ratio_psi_C10}"

    # Hubbard-Stratonovich Phi_{b,1/2}(p) for ALL b >= 5, ALL p >= 1:
    # Using a^p - c^p <= p a^{p-1} (a - c) and |phi| - G <= |Delta| <= eps(b)/b:
    #   tail_hs(b, p) <= p * r_hs^{p-1} * C_tail_hs * eps(b) / b^{3/2}, C_tail_hs = 1 / (sqrt(2) * w_star^{3/2} * sqrt(5))
    C_tail_hs = arb(1) / (arb(2).sqrt() * (w_star ** Q(3, 2)) * arb(5).sqrt())
    # Subcase A: p in [1, 3/2] => p/(2b) <= 3/20; p cancels!
    assert C_tail_hs < pref_b5 * J_3_20, f"b>=5 HS [1,1.5] failed"
    # Subcase B: p in [3/2, b] => p/(2b) <= 1/2, r_hs^{p-1} <= r_hs^{1/2}; p cancels!
    assert (r_hs ** Q(1, 2)) * C_tail_hs < pref_b5 * J_1_2, f"b>=5 HS [1.5,b] failed"
    # Subcase C: p > b >= 5 => def_hs >= pref_b5 * J_1_2 * b * eps(b) / p^{3/2},
    # tail_hs/def_hs <= (C_tail_hs / (pref_b5 * J_1_2)) * p^{5/2} r_hs^{p-1} / b^{5/2}, decreasing in p >= 5 and b >= 5!
    ratio_hs_C5 = (C_tail_hs / (pref_b5 * J_1_2)) * (arb(5) ** Q(5, 2)) * (r_hs ** 4) / (arb(5) ** Q(5, 2))
    assert ratio_hs_C5 < arb(1), f"b>=5 HS p>b failed: {ratio_hs_C5}"
    print(f"[CHECK 4 PASS] Large-p (p>=14) & universal b>=5 (Psi: {((C_tail/arb(2))/(pref_b5*J_23_200)).upper()}, HS: {(C_tail_hs/(pref_b5*J_3_20)).upper()}) certified!", flush=True)

    # === CHECK 5: Continuum 2D Compact Box [lambda_0, 5] x [2, 14] for Psi_b(p) <= L(b) ===
    # 5a. Certify dPsi_b/dp < 0 on [lambda_0, 3/10] x [2, 23/10], which simultaneously proves:
    #     (i)  Psi_b(p) < Psi_b(2) = M_2(b) <= L(b) on [lambda_0, 3/10] x (2, 23/10], and
    #     (ii) Quantitative MVT drop Psi_b(p) <= L(b) - c_dp * (p - 2) on [lambda_0, 11/50] x [2, 23/10] (used in Check 7b!).
    corner_max_dp = arb(-100)
    tiny_max_dp = arb(-100)
    box_count_dp = 0

    def certify_dpsi_neg(b0, b1, p0, p1, is_tiny=False, depth=0):
        nonlocal corner_max_dp, tiny_max_dp, box_count_dp
        B_iv = ball_q(b0, b1)
        P_iv = ball_q(p0, p1)
        try:
            dp_hi = dPsi_dp_upper_box(B_iv, P_iv, arb(10), 400, M_s=10)
        except AssertionError:
            dp_hi = arb(1)
        if dp_hi < arb(0):
            box_count_dp += 1
            if dp_hi > corner_max_dp:
                corner_max_dp = dp_hi
            if is_tiny and dp_hi > tiny_max_dp:
                tiny_max_dp = dp_hi
            return
        if depth >= 5:
            raise AssertionError(f"dPsi/dp < 0 failed on [{b0},{b1}] x [{p0},{p1}]")
        if (b1 - b0) >= (p1 - p0) / 3:
            bm = (b0 + b1) / 2
            certify_dpsi_neg(b0, bm, p0, p1, is_tiny, depth + 1)
            certify_dpsi_neg(bm, b1, p0, p1, is_tiny, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_dpsi_neg(b0, b1, p0, pm, is_tiny, depth + 1)
            certify_dpsi_neg(b0, b1, pm, p1, is_tiny, depth + 1)

    certify_dpsi_neg(b_start_q, Fraction(22, 100), Fraction(2, 1), Fraction(23, 10), is_tiny=True)
    certify_dpsi_neg(Fraction(22, 100), Fraction(30, 100), Fraction(2, 1), Fraction(215, 100), is_tiny=False)
    c_dp_tiny = (-tiny_max_dp).lower()
    print(f"  Check 5a (dPsi/dp < 0 in {box_count_dp} boxes): max <= {corner_max_dp.upper()}, tiny slope >= {c_dp_tiny}", flush=True)

    box_count_psi = 0
    min_margin_psi = arb(100)

    def certify_psi_rect(b0, b1, p0, p1, depth=0):
        nonlocal box_count_psi, min_margin_psi
        L_lo = L_arb(Qf(b0)).lower()  # L(b) is strictly increasing in b!
        # Zero-cost exact Parseval shortcut: since |phi_b(t)| <= 1, Psi_b(p) <= sqrt(p/2) * M_2(b)!
        parseval_hi = (Qf(p1) / arb(2)).sqrt() * M2_arb(Qf(b1)).upper()
        if parseval_hi < L_lo:
            box_count_psi += 1
            m = L_lo - parseval_hi
            if m < min_margin_psi:
                min_margin_psi = m
            return
        B_iv = ball_q(b0, b1)
        if p0 < Fraction(5, 2):
            T_cut = arb(18)
            N_pan = 160
        elif b1 <= Fraction(2, 1):
            T_cut = arb(14)
            N_pan = 120
        else:
            T_cut = arb(18)
            N_pan = 180
        psi_hi = psi_upper_box(B_iv, Qf(p0), Qf(p1), T_cut, N_pan, M_s=10, target_hi=L_lo)
        if psi_hi < L_lo:
            box_count_psi += 1
            m = L_lo - psi_hi
            if m < min_margin_psi:
                min_margin_psi = m
            return
        if depth >= 10:
            raise AssertionError(f"Failed to certify Psi < L on [{b0},{b1}] x [{p0},{p1}]: {psi_hi} vs {L_lo}")
        if (b1 - b0) / max(b0, Fraction(1, 10)) >= (p1 - p0) / p0:
            bm = (b0 + b1) / 2
            certify_psi_rect(b0, bm, p0, p1, depth + 1)
            certify_psi_rect(bm, b1, p0, p1, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_psi_rect(b0, b1, p0, pm, depth + 1)
            certify_psi_rect(b0, b1, pm, p1, depth + 1)

    def certify_deficit_rect(b0, b1, p0, p1, w0_q, extra_margin_fn=None, depth=0):
        """
        Certify int_0^{w0} (G_b(t)^p - |phi_b(t)|^p) dt > int_{w0}^inf |phi_b(t)|^p dt + extra_margin(b, p)
        on continuum box [b0, b1] x [p0, p1]. Completely cancels the leading L(b) term and sqrt(p),
        and uses the exact monotone bound G^p - |phi|^p >= G^{p_hi} * (1 - (|phi|/G)^{p_lo}) whenever |phi| < G!
        """
        nonlocal box_count_psi, min_margin_psi
        if extra_margin_fn is None:
            L_lo = L_arb(Qf(b0)).lower()
            parseval_hi = (Qf(p1) / arb(2)).sqrt() * M2_arb(Qf(b1)).upper()
            if parseval_hi < L_lo:
                box_count_psi += 1
                m = L_lo - parseval_hi
                if m < min_margin_psi:
                    min_margin_psi = m
                return
        B_iv = ball_q(b0, b1)
        b_lo, b_hi = Qf(b0), Qf(b1)
        p_lo, p_hi = Qf(p0), Qf(p1)
        m2_hi = m2_arb(b_lo).upper()  # m2 is strictly decreasing in b
        # Lower bound on int_0^{w0} (G(t)^p - |phi(t)|^p) dt
        N_lhs = 60
        dt = arb(3) / arb(N_lhs)
        lhs_lo = arb(0)
        # For b0 >= 2, also precompute wrapping-free ODE bound on [0, 6]:
        #   On [0, pi]: G(t) - phi(t) >= eps(b_hi) * exp(-t^2/(4 b_lo)) * (1/(2 b_hi)) * int_0^t s*(1 - exp(-(1/6 - 1/(4 b_lo)) s^2)) ds
        #   On [pi, 6] (where phi_lo >= 0): G(t) - phi(t) >= eps(b_hi) * exp(-t^2/(4 b_lo)) * (t^2/(4 b_hi) - I_pi(b_lo)/(2 b_lo))_+
        ode_active = bool(b0 >= Fraction(2, 1))
        if ode_active:
            eps_lo_b = eps_arb(b_hi).lower()
            c_ode = Q(1, 6) - arb(1) / (arb(4) * b_lo)
            # Upper bound on I_pi(b_lo) = int_0^pi exp(s^2/(4 b_lo)) sin(s) ds via 60-panel Riemann upper bound
            N_ip = 60
            ds_ip = arb.pi() / arb(N_ip)
            I_pi_hi = arb(0)
            for m in range(N_ip):
                s0 = arb(m) * ds_ip
                s1 = arb(m + 1) * ds_ip
                # exp(s^2/(4b)) is increasing, sin(s) on [s0, s1] <= sin(s0.union(s1)).upper()
                I_pi_hi += ds_ip * ((s1 * s1) / (arb(4) * b_lo)).exp() * (s0.union(s1)).sin().upper()
        for k in range(N_lhs):
            t0 = arb(k) * dt
            t1 = arb(k + 1) * dt
            phi_hi = min(phi_ball(b_hi, t0, M=10).upper(), arb(1))
            G_lo = (-Q(1, 2) * m2_hi * (t1 ** 2)).exp()
            panel = arb(0)
            if G_lo > phi_hi and phi_hi >= arb(0):
                ratio = phi_hi / G_lo
                panel = dt * (G_lo ** p_hi) * (arb(1) - (ratio ** p_lo))
            if ode_active and t0 > arb(0):
                # Since 1 - exp(-c s^2) >= (1 - exp(-c t0^2)) / t0^2 * s^2 on [0, t0]:
                c_eff_t = (arb(1) - (-c_ode * t0 * t0).exp()) / (t0 * t0)
                diff_ode = eps_lo_b * (-(t1 * t1) / (arb(4) * b_lo)).exp() * (c_eff_t * (t0 ** 4)) / (arb(8) * b_hi)
                # G^p - phi^p >= p * phi^{p-1} * (G - phi) >= p * exp(-(p_hi-1)*t1^2/(4 b_lo)) * diff_ode
                panel_ode = dt * p_lo * (-(p_hi - arb(1)) * (t1 * t1) / (arb(4) * b_lo)).exp() * diff_ode
                if panel_ode > panel:
                    panel = panel_ode
            lhs_lo += panel
        if w0_q >= Fraction(7, 2):
            w_end = Qf(w0_q)
            N_lhs2 = 60 if w0_q >= Fraction(6, 1) else 12
            dt2 = (w_end - arb(3)) / arb(N_lhs2)
            for k in range(N_lhs2):
                t0 = arb(3) + arb(k) * dt2
                t1 = arb(3) + arb(k + 1) * dt2
                tk = t0.union(t1)
                abs_hi = abs_phi_upper(B_iv, tk, M=10)
                G_lo = (-Q(1, 2) * m2_hi * (t1 ** 2)).exp()
                panel = arb(0)
                if G_lo > abs_hi:
                    ratio = abs_hi / G_lo
                    panel = dt2 * (G_lo ** p_hi) * (arb(1) - (ratio ** p_lo))
                if ode_active and t0 >= arb.pi() and t1 <= arb(6):
                    vm = phi_ball(B_iv, tk, M=10)
                    if vm.lower() >= arb(0):
                        gap_h = (t0 * t0) / (arb(4) * b_hi) - I_pi_hi / (arb(2) * b_lo)
                        if gap_h > arb(0):
                            diff_ode = eps_lo_b * (-(t1 * t1) / (arb(4) * b_lo)).exp() * gap_h
                            # Since 0 <= phi < G and p >= 2: G^p - phi^p >= (G^{p-1} + phi^{p-1}) * (G - phi)
                            # (exact identity: (1 - r^p) - (1 - r)(1 + r^{p-1}) = r (1 - r^{p-2}) >= 0!)
                            panel_ode = dt2 * ((G_lo ** (p_hi - arb(1))) + (vm.lower() ** (p_hi - arb(1)))) * diff_ode
                            if panel_ode > panel:
                                panel = panel_ode
                lhs_lo += panel
        # Upper bound on int_{w0}^inf |phi(t)|^p dt
        w0 = Qf(w0_q)
        T_far = arb(12) if b1 <= Fraction(2, 1) else arb(28)
        N_rhs = 40 if b1 <= Fraction(2, 1) else 220
        dt_r = (T_far - w0) / arb(N_rhs)
        rhs_hi = arb(0)
        for k in range(N_rhs):
            tk = (w0 + arb(k) * dt_r).union(w0 + arb(k + 1) * dt_r)
            up = abs_phi_upper(B_iv, tk, M=12)
            rhs_hi += dt_r * (up ** p_lo)
        Z_min = Z2_arb(b_hi).lower()
        # Tail on [T_far, inf): min of Bonnet, ODE-Bonnet, and exact 2nd-IBP bound (for b >= 1/2):
        #   |phi_b(t)| <= A/t + B/t^2 with A = eps(b_lo), B = 4*sqrt(2*b_hi/e) / Z(b_hi).
        tail_bon = ((arb(2) / Z_min) ** p_lo) / ((p_lo - arb(1)) * (T_far ** (p_lo - arb(1))))
        rho_ode = arb(1) if b0 == Fraction(0, 1) else min(arb(1), (-(T_far ** 2) / (arb(4) * b_hi)).exp() + eps_arb(b_lo).upper() / b_lo)
        tail_best = tail_bon
        if b0 >= Fraction(1, 2):
            A_ibp = eps_arb(b_lo).upper()
            B_ibp = arb(4) * (arb(2) * b_hi / arb(1).exp()).sqrt() / Z_min
            rho_ibp = min(arb(1), A_ibp / T_far + B_ibp / (T_far ** 2))
            rho_use = rho_ode if rho_ode < rho_ibp else rho_ibp
            L2_ibp = (A_ibp ** 2) / T_far + (A_ibp * B_ibp) / (T_far ** 2) + (B_ibp ** 2) / (arb(3) * (T_far ** 3))
            tail_ibp = (rho_use ** (p_lo - arb(2))) * L2_ibp
            if tail_ibp < tail_best:
                tail_best = tail_ibp
        else:
            tail_ode = (rho_ode ** (p_lo - arb(2))) * arb(4) / ((Z_min ** 2) * T_far)
            if tail_ode < tail_best:
                tail_best = tail_ode
        rhs_hi += tail_best
        extra = arb(0) if extra_margin_fn is None else extra_margin_fn(b0, b1, p0, p1)
        if lhs_lo > rhs_hi + extra:
            box_count_psi += 1
            m = (p_lo.sqrt() / arb.pi()) * (lhs_lo - rhs_hi - extra)
            if m < min_margin_psi:
                min_margin_psi = m
            return
        if depth >= 8:
            raise AssertionError(f"Deficit check failed on [{b0},{b1}] x [{p0},{p1}]: lhs={lhs_lo} vs rhs+ext={rhs_hi + extra}")
        if (b1 - b0) / max(b0, Fraction(1, 10)) >= (p1 - p0) / p0:
            bm = (b0 + b1) / 2
            certify_deficit_rect(b0, bm, p0, p1, w0_q, extra_margin_fn, depth + 1)
            certify_deficit_rect(bm, b1, p0, p1, w0_q, extra_margin_fn, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_deficit_rect(b0, b1, p0, pm, w0_q, extra_margin_fn, depth + 1)
            certify_deficit_rect(b0, b1, pm, p1, w0_q, extra_margin_fn, depth + 1)

    # Direct quadrature on [lam0, 1] x [..4], cancellation-free deficit-vs-tail on [lam0, 1] x [4, 14] and ALL of [1, 5] x [2, 14]!
    for p0_f, p1_f in [(Fraction(23, 10), Fraction(27, 10)), (Fraction(27, 10), Fraction(4, 1))]:
        certify_psi_rect(b_start_q, Fraction(22, 100), p0_f, p1_f)
    for p0_f, p1_f in [(Fraction(215, 100), Fraction(25, 10)), (Fraction(25, 10), Fraction(4, 1))]:
        certify_psi_rect(Fraction(22, 100), Fraction(30, 100), p0_f, p1_f)
    print(f"  Check 5b-A ([lam0, 0.30] x [..4]): {box_count_psi} boxes ({time.time()-t_start:.1f}s)", flush=True)

    b_seeds_B = [Fraction(30, 100), Fraction(50, 100), Fraction(1, 1), Fraction(2, 1)]
    for i in range(len(b_seeds_B) - 1):
        for p0_f, p1_f in [
            (Fraction(2, 1), Fraction(9, 4)),
            (Fraction(9, 4), Fraction(3, 1)),
            (Fraction(3, 1), Fraction(4, 1)),
        ]:
            certify_psi_rect(b_seeds_B[i], b_seeds_B[i + 1], p0_f, p1_f)
        print(f"  Check 5b-B [{b_seeds_B[i]}, {b_seeds_B[i+1]}] x [2, 4]: {box_count_psi} boxes ({time.time()-t_start:.1f}s)", flush=True)

    b_def_1 = [b_start_q, Fraction(5, 10), Fraction(1, 1), Fraction(2, 1)]
    p_def_1 = [Fraction(4, 1), Fraction(6, 1), Fraction(10, 1), Fraction(14, 1)]
    for i in range(len(b_def_1) - 1):
        for j in range(len(p_def_1) - 1):
            certify_deficit_rect(b_def_1[i], b_def_1[i + 1], p_def_1[j], p_def_1[j + 1], Fraction(7, 2))
    print(f"  Check 5b-C ([lam0, 2] x [4, 14] deficit): {box_count_psi} boxes ({time.time()-t_start:.1f}s)", flush=True)

    b_def_2a = [Fraction(2, 1), Fraction(3, 1), Fraction(7, 2)]
    p_def_2 = [Fraction(2, 1), Fraction(3, 1), Fraction(5, 1), Fraction(9, 1), Fraction(14, 1)]
    for i in range(len(b_def_2a) - 1):
        for j in range(len(p_def_2) - 1):
            certify_deficit_rect(b_def_2a[i], b_def_2a[i + 1], p_def_2[j], p_def_2[j + 1], Fraction(6, 1))
    b_def_2b = [Fraction(7, 2), Fraction(4, 1), Fraction(5, 1)]
    for i in range(len(b_def_2b) - 1):
        for j in range(len(p_def_2) - 1):
            certify_deficit_rect(b_def_2b[i], b_def_2b[i + 1], p_def_2[j], p_def_2[j + 1], Fraction(15, 2))
    print(f"  Check 5b-D ([2, 5] x [2, 14] deficit): {box_count_psi} boxes ({time.time()-t_start:.1f}s)", flush=True)

    report["check5_psi_boxes"] = box_count_psi
    report["check5_min_margin"] = str(min_margin_psi.lower())
    print(f"[CHECK 5 PASS] Psi_b(p) <= L(b) certified in {box_count_psi} continuum Arb boxes, min margin >= {min_margin_psi.lower()} ({time.time()-t_start:.1f}s)", flush=True)

    # === CHECK 6: Hubbard-Stratonovich Weighted Holder Contraction (s >= 1/2) ===
    # Phi_{b, s}(inf) = 1 / (Z_b * sqrt(s + 2 b m_2(b) (1 - s))) = 1 / (Z_b * sqrt(1 - (1 - s) eps(b))).
    # Notice: Z_b is decreasing in b, eps(b) is decreasing in b, L(b) is increasing in b!
    # So on [b0, b1]: Phi_{b,s}(inf) <= 1 / (Z_b(b1) * sqrt(1 - (1 - s) eps(b0))), while L(b) >= L(b0)!
    def certify_hs_inf(b0_f, b1_f, s_q, depth=0):
        b0, b1 = Qf(b0_f), Qf(b1_f)
        phi_inf_hi = (arb(1) / (Z2_arb(b1) * (arb(1) - (arb(1) - Qf(s_q)) * eps_arb(b0)).sqrt())).upper()
        if phi_inf_hi < L_arb(b0).lower():
            return 1
        assert depth < 20, f"Phi_inf < L failed on [{b0_f},{b1_f}] s={s_q}"
        bm = (b0_f + b1_f) / 2
        return certify_hs_inf(b0_f, bm, s_q, depth + 1) + certify_hs_inf(bm, b1_f, s_q, depth + 1)

    certify_hs_inf(Fraction(11, 50), Fraction(2, 1), Fraction(1, 2))
    certify_hs_inf(b_start_q, Fraction(11, 50), Fraction(503, 1000))

    box_count_hs = 0

    def certify_hs_signchange(b0, b1, p0, p1, w0_q, depth=0):
        nonlocal box_count_hs
        B_iv = ball_q(b0, b1)
        p_lo, p_hi = Qf(p0), Qf(p1)
        b_lo, b_hi = Qf(b0), Qf(b1)
        alpha_hi = arb(1) / (arb(4) * b_lo)
        alpha_lo = arb(1) / (arb(4) * b_hi)
        m2_hi = m2_arb(b_lo).upper()
        lhs_lo = arb(0)
        N_lhs = 45
        dt = arb(3) / arb(N_lhs)
        ode_hs = bool(b0 >= Fraction(2, 1))
        if ode_hs:
            eps_lo_b = eps_arb(b_hi).lower()
            c_ode = Q(1, 6) - arb(1) / (arb(4) * b_lo)
            N_ip = 60
            ds_ip = arb.pi() / arb(N_ip)
            I_pi_hi = arb(0)
            for m in range(N_ip):
                s0 = arb(m) * ds_ip
                s1 = arb(m + 1) * ds_ip
                I_pi_hi += ds_ip * ((s1 * s1) / (arb(4) * b_lo)).exp() * (s0.union(s1)).sin().upper()
        for k in range(N_lhs):
            t0 = arb(k) * dt
            t1 = arb(k + 1) * dt
            phi_hi = min(phi_ball(b_hi, t0, M=10).upper(), arb(1))
            G_l = (-Q(1, 2) * m2_hi * (t1 ** 2)).exp()
            wt = (-p_hi * alpha_hi * (t1 ** 2)).exp()
            panel = arb(0)
            if phi_hi >= arb(0) and G_l > phi_hi:
                panel = dt * wt * (G_l ** p_hi) * (arb(1) - ((phi_hi / G_l) ** p_lo))
            if ode_hs and t0 > arb(0):
                c_eff_t = (arb(1) - (-c_ode * t0 * t0).exp()) / (t0 * t0)
                diff_ode = eps_lo_b * (-(t1 * t1) / (arb(4) * b_lo)).exp() * (c_eff_t * (t0 ** 4)) / (arb(8) * b_hi)
                panel_ode = dt * wt * p_lo * (-(p_hi - arb(1)) * (t1 * t1) / (arb(4) * b_lo)).exp() * diff_ode
                if panel_ode > panel:
                    panel = panel_ode
            lhs_lo += panel
        # Also integrate [3, w0]
        w_end = Qf(w0_q)
        N_lhs2 = 45 if w0_q >= Fraction(6, 1) else 15
        dt2 = (w_end - arb(3)) / arb(N_lhs2)
        for k in range(N_lhs2):
            t0 = arb(3) + arb(k) * dt2
            t1 = arb(3) + arb(k + 1) * dt2
            tk = t0.union(t1)
            abs_hi = abs_phi_upper(B_iv, tk, M=10)
            G_l = (-Q(1, 2) * m2_hi * (t1 ** 2)).exp()
            wt = (-p_hi * alpha_hi * (t1 ** 2)).exp()
            panel = arb(0)
            if G_l > abs_hi:
                panel = dt2 * wt * (G_l ** p_hi) * (arb(1) - ((abs_hi / G_l) ** p_lo))
            if ode_hs and t0 >= arb.pi() and t1 <= arb(6):
                vm = phi_ball(B_iv, tk, M=10)
                if vm.lower() >= arb(0):
                    gap_h = (t0 * t0) / (arb(4) * b_hi) - I_pi_hi / (arb(2) * b_lo)
                    if gap_h > arb(0):
                        diff_ode = eps_lo_b * (-(t1 * t1) / (arb(4) * b_lo)).exp() * gap_h
                        panel_ode = dt2 * wt * (G_l ** (p_hi - arb(1))) * diff_ode
                        if panel_ode > panel:
                            panel = panel_ode
            lhs_lo += panel
        w0 = Qf(w0_q)
        T_far = arb(12) if b1 <= Fraction(2, 1) else arb(16)
        N_rhs = 40
        dt_r = (T_far - w0) / arb(N_rhs)
        rhs_hi = arb(0)
        for k in range(N_rhs):
            tk = (w0 + arb(k) * dt_r).union(w0 + arb(k + 1) * dt_r)
            up = abs_phi_upper(B_iv, tk, M=12)
            wt = (-p_lo * alpha_lo * (tk.lower() ** 2)).exp()
            rhs_hi += dt_r * wt * (up ** p_lo)
        Z_min = Z2_arb(b_hi).lower()
        rhs_tail = ((arb(2) / (Z_min * T_far)) ** p_lo) * (-p_lo * alpha_lo * (T_far ** 2)).exp() / (arb(2) * p_lo * alpha_lo * T_far)
        rhs_hi += rhs_tail
        if lhs_lo > rhs_hi:
            box_count_hs += 1
            return
        if depth >= 8:
            raise AssertionError(f"HS sign-change failed on [{b0},{b1}] x [{p0},{p1}]: lhs={lhs_lo} vs rhs={rhs_hi}")
        if (b1 - b0) / max(b0, Fraction(1, 10)) >= (p1 - p0) / p0:
            bm = (b0 + b1) / 2
            certify_hs_signchange(b0, bm, p0, p1, w0_q, depth + 1)
            certify_hs_signchange(bm, b1, p0, p1, w0_q, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_hs_signchange(b0, b1, p0, pm, w0_q, depth + 1)
            certify_hs_signchange(b0, b1, pm, p1, w0_q, depth + 1)

    p_hs = [Fraction(1, 1), Fraction(2, 1), Fraction(4, 1), Fraction(8, 1), Fraction(14, 1)]
    for b0_f, b1_f, w_use in [
        (b_start_q, Fraction(5, 10), Fraction(7, 2)),
        (Fraction(5, 10), Fraction(1, 1), Fraction(7, 2)),
        (Fraction(1, 1), Fraction(2, 1), Fraction(9, 2)),
        (Fraction(2, 1), Fraction(7, 2), Fraction(6, 1)),
        (Fraction(7, 2), Fraction(5, 1), Fraction(15, 2)),
    ]:
        for j in range(len(p_hs) - 1):
            certify_hs_signchange(b0_f, b1_f, p_hs[j], p_hs[j + 1], w_use)
    report["check6_hs_boxes"] = box_count_hs
    print(f"[CHECK 6 PASS] Hubbard-Stratonovich s>=1/2 certified in {box_count_hs} continuum Arb boxes ({time.time()-t_start:.1f}s)", flush=True)

    # === CHECK 7: Tiny Corner Closure (b in [lam0, 11/50], s in [1/2, 503/1000]) ===
    B_tiny = ball_q(b_start_q, Fraction(11, 50))
    S_tiny = ball_i(500, 503, 1000)
    L_tiny_lo = L_arb(Qf(b_start_q)).lower()
    L_tiny_hi = L_arb(Q(11, 50)).upper()
    M2_tiny_hi = M2_arb(Q(11, 50)).upper()
    m2_lo = m2_arb(Q(11, 50)).lower()
    m2_hi = m2_arb(Qf(b_start_q)).upper()
    m2_tiny = m2_lo.union(m2_hi)
    Z_tiny_lo = Z2_arb(Q(11, 50)).lower()
    Z_tiny_hi = Z2_arb(Qf(b_start_q)).upper()
    Z_tiny = Z_tiny_lo.union(Z_tiny_hi)

    # 7a. Case A (v_max^2 <= 1/20)
    # Note: h(y) = 1/(sqrt(s)*Z_b) * exp(-b y^2 / R^2) * 1_{|y|<=R} has Fourier transform
    #   h_hat(t) = (R/sqrt(s)) * phi_b(R t) = (1/sqrt(1-s)) * phi_b(R t).
    # Split B_tiny into 4 subintervals to eliminate ball overestimation in E[h(G)].
    inv_sqrt_1ms_hi = (arb(1) / (arb(1) - Q(503, 1000)).sqrt()).upper()
    EhG_hi = arb(0)
    for k_a in range(4):
        b0_a = b_start_q + Fraction(k_a, 4) * (Fraction(11, 50) - b_start_q)
        b1_a = b_start_q + Fraction(k_a + 1, 4) * (Fraction(11, 50) - b_start_q)
        B_a = ball_q(b0_a, b1_a)
        m2_a = m2_arb(Qf(b1_a)).lower().union(m2_arb(Qf(b0_a)).upper())
        Z_a = Z2_arb(Qf(b1_a)).lower().union(Z2_arb(Qf(b0_a)).upper())
        R_tiny = (S_tiny / (arb(1) - S_tiny)).sqrt()
        c_eff = B_a * (arb(1) - S_tiny) / S_tiny + arb(1) / (arb(2) * m2_a)
        val_a = (arb(1) / (S_tiny.sqrt() * Z_a * (arb(2) * m2_a * c_eff).sqrt()) * (R_tiny * c_eff.sqrt()).erf()).upper()
        if val_a > EhG_hi:
            EhG_hi = val_a
    # Exact upper bound on |k4| on [b_start_q, 11/50]: 3*m2_hi^2 - m4_lo
    neg_k4_hi = arb(3) * (m2_hi ** 2) - m4_arb(Q(11, 50)).lower()
    C4_tiny = neg_k4_hi / arb(24) + Q(1, 720)
    assert C4_tiny < Q(8, 1000)
    for i in range(6):
        b0_s = b_start_q + Fraction(i, 6) * (Fraction(11, 50) - b_start_q)
        b1_s = b_start_q + Fraction(i + 1, 6) * (Fraction(11, 50) - b_start_q)
        m2_s_lo = m2_arb(Qf(b1_s)).lower()
        # On [1, 3], phi_b(t) > 0 is increasing in b and decreasing in t => min is at (b0_s, t1_s)
        for j in range(200):
            t0_s = Fraction(1, 1) + Fraction(j, 100)
            t1_s = Fraction(1, 1) + Fraction(j + 1, 100)
            G_u = (-Q(1, 2) * m2_s_lo * (Qf(t0_s) ** 2)).exp()
            phi_l = phi_ball(Qf(b0_s), Qf(t1_s), M=10).lower()
            assert (G_u - phi_l) < Q(8, 1000) * (Qf(t0_s) ** 4), f"C4 bound failed at {t0_s}"
        b_mid_s = (Qf(b0_s) + Qf(b1_s)) / arb(2)
        rad_b_s = (Qf(b1_s) - Qf(b0_s)) / arb(2)
        for j in range(20):
            t0_s = Fraction(3, 1) + Fraction(j, 40)
            t1_s = Fraction(3, 1) + Fraction(j + 1, 40)
            t_mid_s = (Qf(t0_s) + Qf(t1_s)) / arb(2)
            G_u = (-Q(1, 2) * m2_s_lo * (Qf(t0_s) ** 2)).exp()
            phi_l = phi_ball(b_mid_s, t_mid_s, M=10).lower() - Q(1, 2) * (rad_b_s + Q(1, 80))
            assert (G_u - phi_l) < Q(8, 1000) * (Qf(t0_s) ** 4), f"C4 bound failed at {t0_s}"
    # int_0^inf t^4 exp(-(19/40)*m2*t^2) dt = 3*sqrt(pi/2) * (19/20 * m2)^{-5/2}
    # multiplied by (1/pi) * (1/sqrt(1-s)) * C4 * v_max^2:
    err_in_hi = (inv_sqrt_1ms_hi * Q(8, 1000) * Q(1, 20) / arb.pi()) * arb(3) * (arb.pi() / arb(2)).sqrt() / ((m2_lo * Q(19, 20)) ** Q(5, 2))
    t_cut_A = arb(7) * arb(5).sqrt()
    sup_tail_A = max((-m2_lo * (t_cut_A ** 2) / arb(4)).exp(), Q(26, 100) ** 10)
    err_tail_A = inv_sqrt_1ms_hi * (
        sup_tail_A.sqrt() * (M2_tiny_hi * L_tiny_hi / (arb(2).sqrt() * R_tiny.lower())).sqrt()
        + (-m2_lo * (t_cut_A ** 2) / arb(2)).exp()
    )
    assert EhG_hi + err_in_hi + err_tail_A < L_tiny_lo, f"Case A failed: {EhG_hi + err_in_hi + err_tail_A} vs {L_tiny_lo}"
    print(f"  Check 7a (Case A v_max^2<=0.05): bound <= {(EhG_hi + err_in_hi + err_tail_A).upper()} < L_lo = {L_tiny_lo}", flush=True)

    # 7b. Case B (v_max^2 in [1/20, 39/40] => p_2 = 2/v_2^2 in [80/39, 40])
    s_hi_tiny = Q(503, 1000)
    fac_s = arb(4) * s_hi_tiny * (arb(1) - s_hi_tiny)
    # On p in [80/39, 23/10], Check 5a already proved dPsi/dp <= -c_dp_tiny on [lam0, 11/50] x [2, 23/10],
    # so by MVT: Psi_b(p) <= M_2(b) - c_dp_tiny * (p - 2) <= L(b) - c_dp_tiny * (2/39) < L(b) * fac_s^{23/40}!
    assert c_dp_tiny * Q(2, 39) > L_tiny_hi * (arb(1) - (fac_s ** Q(23, 40)))

    def certify_caseB_psi(b0, b1, p0, p1, depth=0):
        B_sub = ball_q(b0, b1)
        L_sub_lo = L_arb(Qf(b0)).lower()
        rhs = L_sub_lo * (fac_s ** (Qf(p1) / arb(4)))
        T_c_B = arb(18) if p0 < Fraction(5, 2) else arb(14)
        N_p_B = 160 if p0 < Fraction(5, 2) else 120
        psi_hi = psi_upper_box(B_sub, Qf(p0), Qf(p1), T_c_B, N_p_B, M_s=10, target_hi=rhs)
        if psi_hi < rhs:
            return
        if depth >= 10:
            raise AssertionError(f"Case B failed on [{b0},{b1}] x [{p0},{p1}]: {psi_hi} vs {rhs}")
        if (b1 - b0) / max(b0, Fraction(1, 10)) >= (p1 - p0) / p0:
            bm = (b0 + b1) / 2
            certify_caseB_psi(b0, bm, p0, p1, depth + 1)
            certify_caseB_psi(bm, b1, p0, p1, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_caseB_psi(b0, b1, p0, pm, depth + 1)
            certify_caseB_psi(b0, b1, pm, p1, depth + 1)

    for p0_f, p1_f in [(Fraction(23, 10), Fraction(27, 10)), (Fraction(27, 10), Fraction(4, 1))]:
        certify_caseB_psi(b_start_q, Fraction(11, 50), p0_f, p1_f)
    # On p in [4, 40], certify via exact cancellation-free deficit > tail + (pi/sqrt(p))*L(b)*(1 - fac_s^{p/4})!
    def caseB_extra(b0_f, b1_f, p0_f, p1_f):
        return (arb.pi() / Qf(p0_f).sqrt()) * L_arb(Qf(b1_f)).upper() * (arb(1) - (fac_s ** (Qf(p1_f) / arb(4))))

    for p0_f, p1_f in [(Fraction(4, 1), Fraction(7, 1)), (Fraction(7, 1), Fraction(12, 1))]:
        certify_deficit_rect(b_start_q, Fraction(11, 50), p0_f, p1_f, Fraction(7, 2), extra_margin_fn=caseB_extra)
    # On p in [12, 40], exact analytic Taylor-deficit on [0, 1]:
    # G(t) - phi(t) >= (|k4|/24 - m2^3/48) t^4 => G^p - phi^p >= G^p * (p c4 t^4 / (1 + p c4 t^4))!
    neg_k4_tiny_lo = arb(3) * (m2_lo ** 2) - m4_arb(Qf(b_start_q)).upper()
    c4_tiny_lo = neg_k4_tiny_lo / arb(24) - (m2_hi ** 3) / arb(48)
    assert c4_tiny_lo > arb(0)
    for p0_f, p1_f in [
        (Fraction(12, 1), Fraction(18, 1)),
        (Fraction(18, 1), Fraction(28, 1)),
        (Fraction(28, 1), Fraction(40, 1)),
    ]:
        p_lo_t, p_hi_t = Qf(p0_f), Qf(p1_f)
        N_tay = 40
        dt_tay = arb(1) / arb(N_tay)
        lhs_tay = arb(0)
        for k in range(N_tay):
            t0_t, t1_t = arb(k) * dt_tay, arb(k + 1) * dt_tay
            G_lo_t = (-Q(1, 2) * m2_hi * (t1_t ** 2)).exp()
            x_t = p_lo_t * c4_tiny_lo * (t0_t ** 4)
            lhs_tay += dt_tay * (G_lo_t ** p_hi_t) * (x_t / (arb(1) + x_t))
        ext_t = caseB_extra(b_start_q, Fraction(11, 50), p0_f, p1_f)
        tail_t = (Q(26, 100) ** (p_lo_t - arb(2))) * arb(4) / (Q(7, 2) * (Z_tiny_lo ** 2))
        assert lhs_tay > tail_t + ext_t, f"Case B [12, 40] failed on [{p0_f},{p1_f}]"
    print("  Check 7b (Case B v_max^2 in [0.05, 0.975]): ALL continuum sub-boxes certified!", flush=True)

    # 7c. Case C (v_max^2 in [39/40, 1] => r^2 <= 1/80)
    # Exact Hardy-Littlewood rearrangement + M_2(b) - F_a(0) + F_a(0) - F_a(z) bound:
    # For a_1^2 in [1/2, 51/100], a_2^2 in [49/100, 1/2], let Delta = a_1 - a_2 >= 0:
    #   M_2(b) - F_a(0) >= (e^{-2b}/Z_b^2) * [2 a_2 (a_1 + a_2)/(sqrt(2) a_1 + 1)] * Delta / (a_1 a_2)
    #   F_a(0) - F_a(z) >= (e^{-2b}/Z_b^2) * (|z| - Delta)_+ / (a_1 a_2)  for all |z| <= a_2!
    # Adding gives M_2(b) - F_a(z) >= (e^{-2b}/Z_b^2) * c_geom * max(Delta, |z|) / (a_1 a_2) >= (e^{-2b}/Z_b^2) * 2 * c_geom * |z|!
    r_max_sq = Q(1, 80)
    r_max = r_max_sq.sqrt()
    a1_max = Q(51, 100).sqrt()
    a1_min = Q(1, 2).sqrt()
    a2_min = Q(49, 100).sqrt()
    c_geom = arb(2) * a2_min * (a1_min + a2_min) / (arb(2).sqrt() * a1_max + arb(1))
    assert c_geom > Q(19, 20)
    assert arb(4) * r_max / (arb(1) - r_max_sq).sqrt() < a2_min  # ensures |c W| <= a_2 on {|W| <= 4}
    c_cusp_lo = ((-arb(2) * Q(11, 50)).exp() / (Z_tiny_hi ** 2)) * arb(2) * c_geom
    EW_lo = m2_lo.sqrt() / arb(3).sqrt() - m2_hi / arb(8)
    cusp_drop_coeff = c_cusp_lo * EW_lo
    radial_coeff = M2_tiny_hi / (arb(2) * (arb(1) - r_max_sq))
    assert cusp_drop_coeff > radial_coeff * r_max, f"Case C failed: {cusp_drop_coeff} vs {radial_coeff * r_max}"
    print(f"[CHECK 7 PASS] Tiny corner Cases A, B, C certified! (Case C drop {cusp_drop_coeff.lower()} > {(radial_coeff * r_max).upper()})", flush=True)

    # === CHECK 8: Finite-dimension crossover curve b_c(n) (n=3..10) & Zvavitch r=1 threshold n=6 ===
    def A_un_ball(n, b_pt, T_cut=arb(24), N_pan=320, M_s=12):
        """
        Rigorous Arb enclosure of A(u_n, gamma_n[b]) = (sqrt(n)/pi) int_0^inf phi_b(t)^n dt
        via composite trapezoidal rule with local C^2 remainder |(phi^n)''| <= (n(n-1)/4 + n/3) * U_k^{n-2}
        plus exact Bonnet tail on [T_cut, inf).
        """
        dt = T_cut / arb(N_pan)
        M2_n = arb(n) * arb(n - 1) / arb(4) + arb(n) / arb(3)
        vals = [phi_ball(b_pt, arb(k) * dt, M=M_s) for k in range(N_pan + 1)]
        acc = arb(0)
        err_trap = arb(0)
        for k in range(N_pan):
            v0, v1 = vals[k], vals[k + 1]
            acc += Q(1, 2) * dt * ((v0 ** n) + (v1 ** n))
            U_k = min(arb(1), max(abs(v0).upper(), abs(v1).upper()) + dt / arb(4))
            err_trap += (dt ** 3) * M2_n * (U_k ** (n - 2)) / arb(12)
        Z_lo = Z2_arb(b_pt).lower()
        tail_mag = ((arb(2) / Z_lo) ** n) / (arb(n - 1) * (T_cut ** (n - 1)))
        tot_err = err_trap + tail_mag
        return (arb(n).sqrt() / arb.pi()) * (acc + (-tot_err).union(tot_err))

    b_half = Q(1, 2)
    M2_half = M2_arb(b_half)
    L_half = L_arb(b_half)
    r1_table = {}
    for n in range(3, 13):
        T_c = arb(24) if n <= 4 else arb(14)
        N_p = 600
        An = A_un_ball(n, b_half, T_cut=T_c, N_pan=N_p, M_s=12)
        if n <= 5:
            assert An < M2_half, f"Expected A(u_{n}) < M2 at b=1/2: {An} vs {M2_half}"
        else:
            assert An > M2_half, f"Expected A(u_{n}) > M2 at b=1/2: {An} vs {M2_half}"
        r1_table[n] = str(An)

    m2_h = m2_arb(b_half)
    c_lo_h = Q(56, 10000)
    # Analytic Taylor bound on [0, 3/4] (t^2 <= 9/16):
    assert (-k4_arb(b_half)) / arb(24) + Q(9, 16) * (Q(1, 720) + (m2_h ** 3) / arb(16)) < c_lo_h
    # Exact point-monotonicity verification on [3/4, 3/2] (450 panels, dt = 1/600):
    for j in range(450):
        t0 = Fraction(3, 4) + Fraction(j, 600)
        t1 = Fraction(3, 4) + Fraction(j + 1, 600)
        val_s = phi_ball(b_half, Qf(t1), M=12).log() + Q(1, 2) * m2_h * (Qf(t0) ** 2) + c_lo_h * (Qf(t0) ** 4)
        assert val_s > arb(0), f"Lower bound failed on [{t0},{t1}]: {val_s}"
    for j in range(30):
        t1 = Fraction(3, 2) + Fraction(j + 1, 20)
        assert phi_ball(b_half, Qf(t1), M=12) > arb(0), f"phi(1/2, s) not positive at {t1}"
    rho_h3 = max((-Q(1, 2) * m2_h * arb(9)).exp().upper(), Q(26, 100))
    assert rho_h3 < Q(28, 100)
    n13 = arb(13)
    A13_lo = (
        L_half * (arb(1) - arb(3) * c_lo_h / (n13 * (m2_h ** 2)))
        - (n13.sqrt() / arb.pi()) * (-n13 * m2_h * Q(9, 8)).exp() / (n13 * m2_h * Q(3, 2))
        - (n13.sqrt() / arb.pi()) * (Q(28, 100) ** (n13 - arb(2))) * arb(4) / (arb(3) * (Z2_arb(b_half) ** 2))
    )
    assert A13_lo > M2_half, f"All n>=13 bound failed: {A13_lo} vs {M2_half}"
    print(f"  Check 8a/8b (r=1, b=1/2): n=3..5 < M2, n=6..12 > M2, ALL n>=13 >= {A13_lo.lower()} > M2 = {M2_half}", flush=True)

    bc_brackets = {}
    approx_bc = {
        3: Fraction(9145, 10000),
        4: Fraction(6468, 10000),
        5: Fraction(5391, 10000),
        6: Fraction(4700, 10000),
        7: Fraction(4250, 10000),
        8: Fraction(3927, 10000),
        9: Fraction(3684, 10000),
        10: Fraction(3495, 10000),
    }
    for n, b0 in approx_bc.items():
        T_c = arb(40) if n == 3 else (arb(24) if n == 4 else arb(16))
        N_p = 1600 if n == 3 else 700
        lo_c = b0 - Fraction(1, 20)
        hi_c = b0 + Fraction(1, 20)
        assert A_un_ball(n, Qf(lo_c), T_cut=T_c, N_pan=N_p, M_s=12) < M2_arb(Qf(lo_c)), f"bc lo failed n={n}"
        assert A_un_ball(n, Qf(hi_c), T_cut=T_c, N_pan=N_p, M_s=12) > M2_arb(Qf(hi_c)), f"bc hi failed n={n}"
        # Tighten lo_c upward and hi_c downward toward b0 independently (never stalls when b0 hits the root!)
        for step_den in [50, 100, 200, 500, 1000]:
            cand_lo = b0 - Fraction(1, step_den)
            if cand_lo > lo_c and A_un_ball(n, Qf(cand_lo), T_cut=T_c, N_pan=N_p, M_s=12) < M2_arb(Qf(cand_lo)):
                lo_c = cand_lo
            cand_hi = b0 + Fraction(1, step_den)
            if cand_hi < hi_c and A_un_ball(n, Qf(cand_hi), T_cut=T_c, N_pan=N_p, M_s=12) > M2_arb(Qf(cand_hi)):
                hi_c = cand_hi
        bc_ball = ball_q(lo_c, hi_c)
        bc_brackets[n] = f"[{lo_c}, {hi_c}] ({bc_ball})"
    report["check8_r1_table"] = r1_table
    report["check8_bc_brackets"] = bc_brackets
    print(f"[CHECK 8 PASS] Crossover b_c(n) certified for n=3..10 & Zvavitch r=1 threshold n=6 proved for ALL n>=2! ({time.time()-t_start:.1f}s)", flush=True)

    # === CHECK 9: Exact Cusp Slope at u_2 ===
    for b_num, b_den in [(1, 10), (1, 5), (1, 2), (1, 1), (2, 1)]:
        b_pt = Q(b_num, b_den)
        slope_u3 = -arb(2) * (-arb(2) * b_pt).exp() * (arb(1) - (-b_pt).exp()) / (b_pt * (Z2_arb(b_pt) ** 3))
        assert slope_u3 < arb(0)
    print("[CHECK 9 PASS] Cusp slopes at u_2 strictly negative for all tested b > 0!", flush=True)

    # === CHECK 11: Self-Contained Subcritical Closure on [0, lambda_0] ===
    # Certifies A(u, gamma_n[b]) <= M_2(b) for ALL b in [0, lambda_0], ALL n >= 2, ALL u in S^{n-1}
    # (eliminating any external dependency for Theorem 1.1(ii)!).
    b_sub_hi = Fraction(19627, 100000)  # strictly > lambda_0 (overlap with Check 5-7)
    # 11a. Sub-dominance |phi_b(t)| < G_b(t) on (0, 7/2], |phi_b(t)| < 26/100 on [7/2, inf), |k4|/m2^3 > 1 on [0, b_sub_hi]
    for i in range(20):
        b0_s = Fraction(i, 20) * b_sub_hi
        b1_s = Fraction(i + 1, 20) * b_sub_hi
        B_s = ball_q(b0_s, b1_s)
        assert (-k4_arb(B_s)) / (m2_arb(B_s) ** 3) > arb(1), f"Subcritical k4/m2^3 failed on [{b0_s},{b1_s}]"
        m2_s_hi = m2_arb(Qf(b0_s)).upper()
        for j in range(64):
            t0_s = Fraction(7, 5) + Fraction(j, 40)
            t1_s = Fraction(7, 5) + Fraction(j + 1, 40)
            G_l = (-Q(1, 2) * m2_s_hi * (Qf(t1_s) ** 2)).exp()
            phi_u = phi_ball(Qf(b1_s), Qf(t0_s), M=10).upper()
            assert phi_u < G_l and phi_ball(Qf(b0_s), Qf(t1_s), M=10).lower() > arb(0), f"Subcritical subdom failed at [{b0_s},{b1_s}] x [{t0_s},{t1_s}]"
        for j in range(10):
            t0_s = Fraction(3, 1) + Fraction(j, 20)
            t1_s = Fraction(3, 1) + Fraction(j + 1, 20)
            G_l = (-Q(1, 2) * m2_s_hi * (Qf(t1_s) ** 2)).exp()
            assert abs_phi_upper(B_s, ball_q(t0_s, t1_s), M=12) < G_l, f"Subcritical [3,3.5] failed at [{b0_s},{b1_s}] x [{t0_s},{t1_s}]"
        for j in range(45):
            t0_s = Fraction(7, 2) + Fraction(j, 10)
            t1_s = Fraction(7, 2) + Fraction(j + 1, 10)
            assert abs_phi_upper(B_s, ball_q(t0_s, t1_s), M=12) < Q(26, 100)
        assert arb(2) / (Z2_arb(Qf(b1_s)).lower() * arb(8)) < Q(26, 100)

    # 11b. Subcritical Core (s <= 1/2):
    # - Large-p (p >= 14): Psi_b(p) < L(b) <= M_2(b) on [0, b_sub_hi]
    k4_sub_lo = (-k4_arb(Qf(b_sub_hi))).lower()
    m2_sub_hi = m2_arb(arb(0)).upper()
    m2_sub_lo = m2_arb(Qf(b_sub_hi)).lower()
    Z_sub_lo = Z2_arb(Qf(b_sub_hi)).lower()
    c4_sub = k4_sub_lo / arb(48)
    p14 = arb(14)
    assert p14 * m2_sub_lo > arb(1)
    x14_sub = c4_sub / (arb(16) * p14 * (m2_sub_hi ** 2))
    def14_sub = (-Q(1, 2)).exp() / (arb(2) * (p14 * m2_sub_hi).sqrt()) * (x14_sub / (arb(1) + x14_sub))
    tail14_sub = (Q(26, 100) ** arb(12)) * arb(4) / (Q(7, 2) * (Z_sub_lo ** 2))
    assert tail14_sub < def14_sub, f"Subcritical large-p failed: {tail14_sub} vs {def14_sub}"

    # - Corner derivative dPsi/dp < 0 on [0, b_sub_hi] x [2, 23/10] => Psi_b(p) <= Psi_b(2) = M_2(b)
    sub_dp_max = arb(-1000)
    def certify_sub_dpsi(b0, b1, p0, p1, depth=0):
        nonlocal sub_dp_max
        B_iv = ball_q(b0, b1)
        P_iv = ball_q(p0, p1)
        try:
            val = dPsi_dp_upper_box(B_iv, P_iv, arb(10), 400, M_s=10)
        except AssertionError:
            val = arb(1)
        if val < -Q(44, 100000):
            if val > sub_dp_max:
                sub_dp_max = val
            return
        if depth >= 6:
            raise AssertionError(f"Subcritical dPsi/dp failed on [{b0},{b1}] x [{p0},{p1}]: {val}")
        if (b1 - b0) >= (p1 - p0) / 3:
            bm = (b0 + b1) / 2
            certify_sub_dpsi(b0, bm, p0, p1, depth + 1)
            certify_sub_dpsi(bm, b1, p0, p1, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_sub_dpsi(b0, b1, p0, pm, depth + 1)
            certify_sub_dpsi(b0, b1, pm, p1, depth + 1)

    certify_sub_dpsi(Fraction(0, 1), b_sub_hi, Fraction(2, 1), Fraction(23, 10))
    # - Compact rectangle [0, b_sub_hi] x [23/10, 4]: certify Psi_b(p) < M_2(b) * eta_s^{p/4} < M_2(b)
    #   (covers BOTH Core s <= 1/2 AND Tiny-Corner Case B on [23/10, 4]!)
    def certify_sub_psi_M2(b0, b1, p0, p1, depth=0):
        p_hi = Qf(p1)
        rhs_lo = M2_arb(Qf(b0)).lower() * (fac_s ** (p_hi / arb(4)))
        B_iv = ball_q(b0, b1)
        T_c_s = arb(18) if p0 < Fraction(5, 2) else arb(14)
        N_p_s = 160 if p0 < Fraction(5, 2) else 120
        if psi_upper_box(B_iv, Qf(p0), p_hi, T_c_s, N_p_s, M_s=10, target_hi=rhs_lo) < rhs_lo:
            return
        if depth >= 10:
            raise AssertionError(f"Subcritical Psi < M2*eta failed on [{b0},{b1}] x [{p0},{p1}]")
        if (b1 - b0) / max(b0, Fraction(1, 10)) >= (p1 - p0) / p0:
            bm = (b0 + b1) / 2
            certify_sub_psi_M2(b0, bm, p0, p1, depth + 1)
            certify_sub_psi_M2(bm, b1, p0, p1, depth + 1)
        else:
            pm = (p0 + p1) / 2
            certify_sub_psi_M2(b0, b1, p0, pm, depth + 1)
            certify_sub_psi_M2(b0, b1, pm, p1, depth + 1)

    for p0_f, p1_f in [(Fraction(23, 10), Fraction(27, 10)), (Fraction(27, 10), Fraction(4, 1))]:
        certify_sub_psi_M2(Fraction(0, 1), b_sub_hi, p0_f, p1_f)
    certify_deficit_rect(Fraction(0, 1), b_sub_hi, Fraction(4, 1), Fraction(14, 1), Fraction(7, 2))

    # 11c. Subcritical Dominant-Coordinate HS on (0, b_sub_hi] x [503/1000, 1):
    # - Analytic (0, 1/20] for ALL p >= 1:
    #   On (0, 1/20], alpha_0 = 1/(4b), tilde_alpha = 1/(4b) + m_2/2 <= 1/(3b), p*tilde_alpha >= 5 > 1.
    #   Deficit on [1/(2*sqrt(p*tilde_alpha)), 1/sqrt(p*tilde_alpha)] >= exp(-1)/(2*sqrt(p*tilde_alpha)) * (p*c4/(16*(p*tilde_alpha)^2)) / (1 + c4/(16*p*tilde_alpha^2))
    #   >= (c4*exp(-1)/(32*(1/3)^(5/2)*(1 + c4))) * (b/p)^(3/2) * (1/p) ... wait, let u = p/b >= 20:
    #   ratio tail/def <= (2/(7*c_def)) * sqrt(p/b) * exp(-49*p/(16*b)), decreasing in u = p/b >= 20!
    c4_s20 = (-k4_arb(Q(1, 20))).lower() / arb(48)
    assert Q(1, 4) + m2_arb(arb(0)).upper() * Q(1, 40) < Q(1, 3)  # tilde_alpha <= 1/(3b) on (0, 1/20]
    # Exact deficit lower bound at u = p/b >= 20 (using p >= 1):
    # def_HS >= exp(-1)/(2*sqrt(u/3)) * (c4_s20 / (16*(u/3)^2 * (1 + c4_s20/20))) * (1/p)
    # tail_HS <= (2 / (7 * u)) * exp(-49*u/16) * (1/p) ... Wait: tail = (2b/(7p)) exp(-49p/(16b)) = (2/(7u)) exp(-49u/16)!
    # While def_HS has factor p*c4 / (p*tilde_alpha)^2 = c4 / (p * tilde_alpha^2) >= (9*c4 / (u^2)) * (1/b)?
    # Check cleanly: set lambda = p*tilde_alpha >= p/(4b) >= 5. Then:
    #   def_HS >= exp(-1)/(2*sqrt(lambda)) * (p*c4/(16*lambda^2)) / (1 + p*c4/(16*lambda^2))
    #          >= exp(-1)/(2*sqrt(lambda)) * (p*c4 / (16*lambda^2 * (1 + c4)))  [since p/lambda^2 <= 1/(25*p) <= 1]
    #          >= (exp(-1)*c4 / (32*(1+c4))) * (p / lambda^(5/2))
    #          >= (exp(-1)*c4 / (32*(1+c4))) * (3^(5/2) * b^(5/2) / p^(3/2))  [since lambda <= p/(3b)]
    #   tail_HS <= (2b / (7p)) * exp(-49*p/(16*b)).
    #   Ratio tail_HS / def_HS <= C_hs0 * (p^(1/2) / b^(3/2)) * exp(-49*p/(16*b))
    #                          <= C_hs0 * (p / b)^(3/2) * exp(-49*p/(16*b))  [since p >= 1 => p^(1/2) <= p^(3/2)]!
    #   Let u = p/b >= 20: d/du (3/2 log u - 49u/16) = 3/(2u) - 49/16 <= 3/40 - 49/16 < 0, strictly decreasing!
    C_hs0 = (arb(2) / arb(7)) / ((arb(-1).exp() * c4_s20 / (arb(32) * (arb(1) + c4_s20))) * (arb(3) ** Q(5, 2)))
    hs0_ratio = C_hs0 * (arb(20) ** Q(3, 2)) * (-Q(49, 16) * arb(20)).exp()
    assert hs0_ratio < Q(1, 1000000), f"Subcritical small-b HS failed: {hs0_ratio}"

    # - [1/20, b_sub_hi] x [1, 14] via certify_hs_signchange + large-p p >= 14:
    alpha0_sub_lo = arb(1) / (arb(4) * Qf(b_sub_hi))
    m2t_sub_hi = m2_arb(Q(1, 20)).upper() + arb(1) / (arb(2) * Q(1, 20))
    m2t_sub_lo = m2_arb(Qf(b_sub_hi)).lower() + arb(1) / (arb(2) * Qf(b_sub_hi))
    assert p14 * m2t_sub_lo > arb(1)
    x14_hs_sub = c4_sub / (arb(16) * p14 * (m2t_sub_hi ** 2))
    def14_hs_sub = (-Q(1, 2)).exp() / (arb(2) * (p14 * m2t_sub_hi).sqrt()) * (x14_hs_sub / (arb(1) + x14_hs_sub))
    tail14_hs_sub = (-p14 * alpha0_sub_lo * (Q(7, 2) ** 2)).exp() * tail14_sub
    assert tail14_hs_sub < def14_hs_sub
    for p0_f, p1_f in [(Fraction(1, 1), Fraction(2, 1)), (Fraction(2, 1), Fraction(4, 1)), (Fraction(4, 1), Fraction(8, 1)), (Fraction(8, 1), Fraction(14, 1))]:
        certify_hs_signchange(Fraction(1, 20), b_sub_hi, p0_f, p1_f, Fraction(7, 2))

    # - Phi_{b, 503/1000}(inf) < M_2(b) on [0, b_sub_hi]:
    #   Since Z_b and eps(b) are strictly decreasing and M_2(b) is strictly increasing:
    #   on [b0, b1], Phi(inf) <= 1 / (Z(b1) * sqrt(1 - (497/1000)*eps(b0))) < M_2(b0)!
    for i in range(200):
        b0_s = Fraction(i, 200) * b_sub_hi
        b1_s = Fraction(i + 1, 200) * b_sub_hi
        phi_inf_hi = arb(1) / (Z2_arb(Qf(b1_s)).lower() * (arb(1) - Q(497, 1000) * eps_arb(Qf(b0_s)).upper()).sqrt())
        assert phi_inf_hi < M2_arb(Qf(b0_s)).lower(), f"Subcritical Phi_inf < M2 failed on [{b0_s},{b1_s}]"

    # 11d. Subcritical Tiny Corner [0, b_sub_hi] x (1/2, 503/1000): Cases A, B, C (< M_2(b))
    M2_sub_lo = M2_arb(arb(0)).lower()
    M2_sub_hi = M2_arb(Qf(b_sub_hi)).upper()
    L_sub_hi = L_arb(Qf(b_sub_hi)).upper()
    # Case A (v_max^2 <= 1/20):
    EhG_sub_hi = arb(0)
    for k_a in range(20):
        b0_a = Fraction(k_a, 20) * b_sub_hi
        b1_a = Fraction(k_a + 1, 20) * b_sub_hi
        B_a = ball_q(b0_a, b1_a)
        m2_a = m2_arb(Qf(b1_a)).lower().union(m2_arb(Qf(b0_a)).upper())
        Z_a = Z2_arb(Qf(b1_a)).lower().union(Z2_arb(Qf(b0_a)).upper())
        R_t = (S_tiny / (arb(1) - S_tiny)).sqrt()
        c_e = B_a * (arb(1) - S_tiny) / S_tiny + arb(1) / (arb(2) * m2_a)
        val_a = (arb(1) / (S_tiny.sqrt() * Z_a * (arb(2) * m2_a * c_e).sqrt()) * (R_t * c_e.sqrt()).erf()).upper()
        if val_a > EhG_sub_hi:
            EhG_sub_hi = val_a
    # Certify G_b(t) - phi_b(t) < C4_sub * t^4 on [0, b_sub_hi] x [0, 7/2] with C4_sub = 9/1000:
    # Exact upper bound on |k4(b)| on [0, b_sub_hi]: split into 20 intervals for tight Arb enclosure
    neg_k4_sub_hi = arb(0)
    for i_k in range(20):
        B_k = ball_q(Fraction(i_k, 20) * b_sub_hi, Fraction(i_k + 1, 20) * b_sub_hi)
        v_k = (-k4_arb(B_k)).upper()
        if v_k > neg_k4_sub_hi:
            neg_k4_sub_hi = v_k
    assert neg_k4_sub_hi / arb(24) + Q(1, 720) < Q(9, 1000)
    for i in range(10):
        b0_s = Fraction(i, 10) * b_sub_hi
        b1_s = Fraction(i + 1, 10) * b_sub_hi
        m2_s_lo = m2_arb(Qf(b1_s)).lower()
        for j in range(200):
            t0_s = Fraction(1, 1) + Fraction(j, 100)
            t1_s = Fraction(1, 1) + Fraction(j + 1, 100)
            G_u = (-Q(1, 2) * m2_s_lo * (Qf(t0_s) ** 2)).exp()
            phi_l = phi_ball(Qf(b0_s), Qf(t1_s), M=10).lower()
            assert (G_u - phi_l) < Q(9, 1000) * (Qf(t0_s) ** 4)
        b_mid_s = (Qf(b0_s) + Qf(b1_s)) / arb(2)
        rad_b_s = (Qf(b1_s) - Qf(b0_s)) / arb(2)
        for j in range(20):
            t0_s = Fraction(3, 1) + Fraction(j, 40)
            t1_s = Fraction(3, 1) + Fraction(j + 1, 40)
            t_mid_s = (Qf(t0_s) + Qf(t1_s)) / arb(2)
            G_u = (-Q(1, 2) * m2_s_lo * (Qf(t0_s) ** 2)).exp()
            phi_l = phi_ball(b_mid_s, t_mid_s, M=10).lower() - Q(1, 2) * (rad_b_s + Q(1, 80))
            assert (G_u - phi_l) < Q(9, 1000) * (Qf(t0_s) ** 4)
    err_in_sub = (inv_sqrt_1ms_hi * Q(9, 1000) * Q(1, 20) / arb.pi()) * arb(3) * (arb.pi() / arb(2)).sqrt() / ((m2_sub_lo * Q(19, 20)) ** Q(5, 2))
    sup_tail_sub = max((-m2_sub_lo * (t_cut_A ** 2) / arb(4)).exp(), Q(26, 100) ** 10)
    err_tail_sub = inv_sqrt_1ms_hi * (
        sup_tail_sub.sqrt() * (M2_sub_hi * M2_sub_hi / (arb(2).sqrt() * R_tiny.lower())).sqrt()
        + (-m2_sub_lo * (t_cut_A ** 2) / arb(2)).exp()
    )
    assert EhG_sub_hi + err_in_sub + err_tail_sub < M2_sub_lo, f"Subcritical Case A failed: {EhG_sub_hi + err_in_sub + err_tail_sub} vs {M2_sub_lo}"

    # Case B (v_max^2 in [1/20, 39/40]): Psi_b(p) < M_2(b) * fac_s^{p/4} on [0, b_sub_hi] x [80/39, 40]
    c_dp_sub = (-sub_dp_max).lower()
    assert c_dp_sub * Q(2, 39) > M2_sub_hi * (arb(1) - fac_s ** Q(23, 40))
    # [23/10, 4] already certified by certify_sub_psi_M2 above!
    # On [4, 40] for b in [0, b_sub_hi], since L(b) <= M_2(b) on [0, lambda_0], certifying
    # Psi_b(p) < L(b) * fac_s^{p/4} suffices for ALL b in [0, b_sub_hi] (and even on [lam0, b_sub_hi] where L >= M2):
    certify_deficit_rect(Fraction(0, 1), b_sub_hi, Fraction(4, 1), Fraction(12, 1), Fraction(7, 2), extra_margin_fn=caseB_extra)
    c4_sub_tay = (k4_sub_lo / arb(24) - (m2_sub_hi ** 3) / arb(48)).lower()
    assert c4_sub_tay > arb(0)
    for p_k in range(12, 40):
        p0_k = arb(p_k)
        p1_k = arb(p_k + 1)
        def_lo_k = arb(0)
        for j in range(40):
            t0_k = Q(j, 40)
            t1_k = Q(j + 1, 40)
            G_lo_k = (-Q(1, 2) * m2_sub_hi * (t1_k ** 2)).exp()
            x_k = p0_k * c4_sub_tay * (t0_k ** 4)
            def_lo_k += Q(1, 40) * (G_lo_k ** p1_k) * (x_k / (arb(1) + x_k))
        tail_hi_k = (Q(26, 100) ** (p0_k - arb(2))) * arb(4) / (Q(7, 2) * (Z_sub_lo ** 2))
        extra_k = (arb.pi() / p0_k.sqrt()) * L_sub_hi * (arb(1) - fac_s ** (p1_k / arb(4)))
        assert def_lo_k > tail_hi_k + extra_k, f"Subcritical Case B p in [{p_k},{p_k+1}] failed"

    # Case C (v_max^2 in [39/40, 1]): cusp drop vs radial scaling on [0, b_sub_hi]
    cusp_sub_drop = (arb(2) * c_geom * (-arb(2) * Qf(b_sub_hi)).exp() / (Z2_arb(arb(0)).upper() ** 2)) * ((m2_sub_lo / arb(3)).sqrt() - m2_sub_hi / arb(8))
    radial_sub = M2_sub_hi * r_max / (arb(2) * (arb(1) - Q(1, 80)))
    assert cusp_sub_drop > radial_sub, f"Subcritical Case C failed: {cusp_sub_drop} vs {radial_sub}"
    print(f"[CHECK 11 PASS] Self-contained subcritical [0, lambda_0] certified! (Case A <= {(EhG_sub_hi + err_in_sub + err_tail_sub).upper()} < {M2_sub_lo}, Case C {cusp_sub_drop.lower()} > {radial_sub.upper()}) ({time.time()-t_start:.1f}s)", flush=True)

    # === CHECK 10: Self-AST Zero-Float Audit ===
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden_mods = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
            float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_mods:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden_mods:
                bad_imports += 1
    assert (float_lits, float_calls, bad_imports) == (0, 0, 0), f"AST audit failed: {(float_lits, float_calls, bad_imports)}"
    print(f"[CHECK 10 PASS] AST_AUDIT=({float_lits},{float_calls},{bad_imports})", flush=True)
    print(f"TOTAL_ELAPSED={time.time() - t_start:.2f}s", flush=True)
    print("ZERO_FLOAT_ALL_PASS", flush=True)
    return report


if __name__ == "__main__":
    rep = run_all_checks()
    out_path = Path(__file__).resolve().parent / "certified_report.json"
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
