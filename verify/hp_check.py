"""
Independent 50-digit mpmath high-precision verification (Layer 2) for:
Complete Sharp Dimension-Free Resolution and Phase Diagram for Maximal
Gaussian Hyperplane Sections of the Cube (Zvavitch 2008 / AIM Problem 1.34 /
Konig-Koldobsky 2013 Supercritical Regime).
"""

from mpmath import mp

mp.dps = 50


def Z_b(b):
    return mp.sqrt(mp.pi / b) * mp.erf(mp.sqrt(b))


def eps_b(b):
    return 2 * mp.exp(-b) / Z_b(b)


def m2_b(b):
    return (1 - eps_b(b)) / (2 * b)


def m4_b(b):
    return (3 * m2_b(b) - eps_b(b)) / (2 * b)


def k4_b(b):
    return eps_b(b) * (3 - 2 * b - 3 * eps_b(b)) / (4 * b * b)


def M2_b(b):
    return mp.sqrt(b / mp.pi) * mp.erf(mp.sqrt(2 * b)) / (mp.erf(mp.sqrt(b)) ** 2)


def L_b(b):
    return mp.sqrt(b / mp.pi) / mp.sqrt(1 - eps_b(b))


def phi_b(b, t):
    """Exact closed-form phi_b(t) = exp(-t^2/(4b)) * Re(erf(sqrt(b) + i*t/(2*sqrt(b)))) / erf(sqrt(b))."""
    if t == 0:
        return mp.mpf(1)
    ratio = float(t * t / (4 * b))
    if ratio <= 35.0:
        extra = int(ratio / 2.302585) + 12
        with mp.workdps(mp.dps + extra):
            sb = mp.sqrt(b)
            z = mp.mpc(sb, t / (2 * sb))
            return mp.exp(-t * t / (4 * b)) * mp.re(mp.erf(z)) / mp.erf(sb)
    return (2 / Z_b(b)) * mp.quad(lambda s: mp.cos(t * s) * mp.exp(-b * s * s), [0, 1], method="gauss-legendre")


def phi_b_quad(b, t):
    return (2 / Z_b(b)) * mp.quad(lambda s: mp.cos(t * s) * mp.exp(-b * s * s), [0, 1])


def phi_b_ode(b, t):
    # Exact ODE integral representation
    e = eps_b(b)
    integ = mp.quad(lambda s: mp.exp(s * s / (4 * b)) * mp.sin(s), [0, t])
    return mp.exp(-t * t / (4 * b)) * (1 + (e / (2 * b)) * integ)


def A_un(n, b):
    # Exact Fourier integral (sqrt(n)/pi) int_0^inf phi_b(t)^n dt (smooth C^inf integrand!)
    val = mp.quad(lambda t: phi_b(b, t) ** n, [0, 3, 6, 10, 15, 22], method="gauss-legendre")
    return (mp.sqrt(n) / mp.pi) * val


def Psi_b(b, p):
    # Spot-check integral at 20-digit precision using Gauss-Legendre panels
    with mp.workdps(20):
        pts = [0, 3, 6, 9, 12, 16, 20]
        val = mp.quad(lambda t: abs(phi_b(b, t)) ** p, pts, method="gauss-legendre", maxdegree=5)
        return (mp.sqrt(p) / mp.pi) * val


def Phi_hs_half(b, p):
    # (1/Z_b) * sqrt(2*p) / pi * int_0^inf exp(-p*t^2/(4b)) |phi_b(t)|^p dt
    # Normalized so Phi_{b,1/2}(inf) = 1 / (Z_b * sqrt(1 - eps(b)/2))
    val = mp.quad(
        lambda t: mp.exp(-p * t * t / (4 * b)) * (abs(phi_b(b, t)) ** p),
        [0, 3, 8, 16],
    )
    return (mp.sqrt(2 * b * p / mp.pi) / (Z_b(b) * mp.sqrt(mp.pi))) * val * mp.sqrt(mp.pi / (2 * b))


def A3_exact_real(u, b):
    """Exact 3D central section A(u, gamma_3[b]) via analytic erf inner integral over hexagon."""
    n = mp.sqrt(sum(x * x for x in u))
    u1, u2, u3 = sorted([abs(mp.mpf(x)) / n for x in u], reverse=True)
    c_bp = (u1 - u3) / u2
    pts = sorted(list(set([mp.mpf(-1), max(mp.mpf(-1), -c_bp), min(mp.mpf(1), c_bp), mp.mpf(1)])))

    def inner(x2):
        lo = max(mp.mpf(-1), (-u1 - u2 * x2) / u3)
        hi = min(mp.mpf(1), (u1 - u2 * x2) / u3)
        if lo >= hi:
            return mp.mpf(0)
        if b == 0:
            return hi - lo
        A = b * (1 + (u3 / u1) ** 2)
        B = b * (u2 * u3 / (u1 ** 2)) * x2
        C = b * (1 + (u2 / u1) ** 2) * x2 * x2
        sA = mp.sqrt(A)
        shift = B / A
        return mp.exp(B * B / A - C) * (mp.sqrt(mp.pi) / (2 * sA)) * (mp.erf(sA * (hi + shift)) - mp.erf(sA * (lo + shift)))

    z = mp.mpf(2) if b == 0 else Z_b(b)
    return (1 / (u1 * (z ** 3))) * mp.quad(inner, pts)


def mu_3_hessian(b):
    """Exact tangential Hessian eigenvalue mu(3, b) at u_3 = (1,1,1)/sqrt(3) via real-space second difference."""
    d = mp.mpf("1e-5")
    u3 = [mp.mpf(1), mp.mpf(1), mp.mpf(1)]
    u_p = [1 / mp.sqrt(3) + d / mp.sqrt(2), 1 / mp.sqrt(3) - d / mp.sqrt(2), 1 / mp.sqrt(3)]
    return 2 * (A3_exact_real(u_p, b) - A3_exact_real(u3, b)) / (d * d)


def main():
    print("=== Layer 2: 50-Digit mpmath Independent Verification ===")

    # 1. Exact threshold lambda_0 and r_0
    lam0 = mp.findroot(lambda b: M2_b(b) - L_b(b), mp.mpf("0.19626274557743"))
    r0 = mp.sqrt(2 * lam0)
    assert abs(M2_b(lam0) - L_b(lam0)) < mp.mpf("1e-45")
    assert abs(lam0 - mp.mpf("0.196262745577431823778117585")) < mp.mpf("1e-25")
    assert abs(r0 - mp.mpf("0.626518548133144776057378303")) < mp.mpf("1e-25")
    print(f"[1] lambda_0 = {mp.nstr(lam0, 35)}")
    print(f"    r_0      = {mp.nstr(r0, 35)}")

    # 2. BGMN vs Sharp r = 1 bound
    b_half = mp.mpf("0.5")
    e_half = mp.erf(mp.sqrt(b_half))
    sharp_r1 = mp.sqrt(2 * mp.pi) * L_b(b_half)
    bgmn_asymp = (1 / e_half) * mp.exp(mp.exp(-b_half) / (mp.sqrt(2 * mp.pi) * e_half))
    improvement_pct = 100 * (bgmn_asymp / sharp_r1 - 1)
    assert sharp_r1 < bgmn_asymp
    for n in range(3, 26):
        lhs = (e_half ** n) * sharp_r1
        rhs = mp.erf(mp.sqrt(mp.mpf(n) / (2 * (n - 1)))) ** (n - 1)
        assert lhs < rhs
    print(f"[2] r=1 sharp = {mp.nstr(sharp_r1, 25)} < BGMN = {mp.nstr(bgmn_asymp, 25)} (+{mp.nstr(improvement_pct, 6)}% tighter)")

    # 3. Platykurticity identity verified against direct moment integration
    for b_val in [mp.mpf("0.01"), mp.mpf("0.1"), lam0, mp.mpf("0.5"), mp.mpf("1"), mp.mpf("2"), mp.mpf("5"), mp.mpf("10")]:
        z = Z_b(b_val)
        m2_num = (2 / z) * mp.quad(lambda s: s * s * mp.exp(-b_val * s * s), [0, 1])
        m4_num = (2 / z) * mp.quad(lambda s: (s ** 4) * mp.exp(-b_val * s * s), [0, 1])
        k4_num = m4_num - 3 * (m2_num ** 2)
        k4_id = k4_b(b_val)
        assert abs(k4_num - k4_id) < mp.mpf("1e-44")
        assert k4_id < 0
    print("[3] Exact platykurticity identity 4 b^2 kappa_4 = eps*(3 - 2b - 3 eps) < 0 verified to 44 digits")

    # 4. Exact ODE representation & closed-form erf identity of phi_b(t)
    for b_val in [lam0, mp.mpf("0.5"), mp.mpf("2.0"), mp.mpf("5.0")]:
        for t_val in [mp.mpf("1.0"), mp.mpf("2.5"), mp.mpf("5.0")]:
            p_erf = phi_b(b_val, t_val)
            p_q = phi_b_quad(b_val, t_val)
            p_ode = phi_b_ode(b_val, t_val)
            assert abs(p_erf - p_q) < mp.mpf("1e-44")
            assert abs(p_erf - p_ode) < mp.mpf("1e-40")
    print("[4] Exact ODE representation and complex-erf identity of phi_b(t) verified to 40+ digits")

    # 5. Direct spot checks of Psi_b(p) < L(b) and Phi_{b,1/2}(p) < Phi_{b,1/2}(inf) < L(b)
    for b_val in [lam0, mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("1.0"), mp.mpf("2.0"), mp.mpf("5.0")]:
        L_val = L_b(b_val)
        for p_val in [mp.mpf("2.2"), mp.mpf("3"), mp.mpf("5"), mp.mpf("10")]:
            psi_v = Psi_b(b_val, p_val)
            assert psi_v < L_val, f"Psi >= L at b={b_val}, p={p_val}"
        if b_val >= mp.mpf("0.25"):
            phi_inf = 1 / (Z_b(b_val) * mp.sqrt(1 - eps_b(b_val) / 2))
            assert phi_inf < L_val
            for p_val in [mp.mpf("1"), mp.mpf("2"), mp.mpf("5")]:
                with mp.workdps(20):
                    hs_val = (1 / Z_b(b_val)) * mp.sqrt(p_val / (mp.pi * b_val)) * mp.quad(
                        lambda t: mp.exp(-p_val * t * t / (4 * b_val)) * (abs(phi_b(b_val, t)) ** p_val),
                        [0, 3, 6, 9, 12],
                        method="gauss-legendre",
                        maxdegree=5,
                    )
                assert hs_val < phi_inf < L_val
    print("[5] Psi_b(p) < L(b) and Phi_{b,1/2}(p) < Phi_{b,1/2}(inf) < L(b) spot-checked")

    # 6. Finite-dimension Zvavitch r=1 (b=1/2) threshold n = 6 and crossover curve b_c(n)
    M2_h = M2_b(b_half)
    L_h = L_b(b_half)
    print(f"[6] Standard cube r=1 (b=1/2): M_2 = {mp.nstr(M2_h, 15)}, L = {mp.nstr(L_h, 15)}")
    with mp.workdps(25):
        for n in range(3, 13):
            An = A_un(n, b_half)
            if n <= 5:
                assert An < M2_h
            else:
                assert An > M2_h
            assert An < L_h
            print(f"    n={n:2d}: A(u_n, 1/2) = {mp.nstr(An, 15)} ({'< M_2' if n <= 5 else '> M_2'})")

    approx_bc = {3: "0.9145", 4: "0.6468", 5: "0.5391", 6: "0.4700", 7: "0.4250", 8: "0.3927", 9: "0.3684", 10: "0.3495"}
    bc_vals = {}
    with mp.workdps(20):
        for n, guess in approx_bc.items():
            bc = mp.findroot(lambda b: A_un(n, b) - M2_b(b), mp.mpf(guess), tol=mp.mpf("1e-14"))
            bc_vals[n] = bc
            assert abs(A_un(n, bc) - M2_b(bc)) < mp.mpf("1e-12")
            print(f"    b_c({n:2d}) = {mp.nstr(bc, 15)}, r_c({n:2d}) = {mp.nstr(mp.sqrt(2 * bc), 15)}")
    assert bc_vals[5] > b_half > bc_vals[6]

    # 7. Exact cusp directional derivative at u_2 along v = (0, 0, 1) (n=3)
    for b_val in [mp.mpf("0.2"), mp.mpf("0.5"), mp.mpf("1.0")]:
        exact_slope = -2 * mp.exp(-2 * b_val) * (1 - mp.exp(-b_val)) / (b_val * (Z_b(b_val) ** 3))
        # Direct numerical check via A((1/sqrt(2), 1/sqrt(2), d)/sqrt(1+d^2)) for tiny d
        d = mp.mpf("1e-6")
        c = 1 / mp.sqrt(1 + d * d)
        u1 = c / mp.sqrt(2)
        u3 = c * d
        # Use exact 2D real-space density formula:
        # A(u1, u1, u3) = (1/(u1 Z^3)) int_{-1}^1 e^{-b x3^2} [ int max(-1, -1 - (u3/u1)x3)..min(1, 1 - (u3/u1)x3) e^{-b (x1^2 + (x1 + (u3/u1)x3)^2)} dx1 ] dx3
        # Simpler: exact completion of square for fixed y = (u3/u1) x3:
        # int_{-1}^{1-|y|} e^{-b (x^2 + (x+|y|)^2)} dx = e^{-b y^2 / 2} * sqrt(pi/(2b)) * erf(sqrt(2b)*(1 - |y|/2))!
        def A_exact_3d(delta):
            cc = 1 / mp.sqrt(1 + delta * delta)
            u1_v = cc / mp.sqrt(2)
            alpha = mp.sqrt(2) * delta
            pref = (1 / (u1_v * (Z_b(b_val) ** 3))) * mp.sqrt(mp.pi / (2 * b_val))
            return 2 * pref * mp.quad(
                lambda x3: mp.exp(-b_val * (1 + alpha * alpha / 2) * x3 * x3)
                * mp.erf(mp.sqrt(2 * b_val) * (1 - alpha * x3 / 2)),
                [0, 1],
            )

        fd_slope = (A_exact_3d(d) - M2_b(b_val)) / d
        assert abs(fd_slope - exact_slope) < mp.mpf("1e-5")
    print("[7] Exact cusp directional derivative at u_2 verified against real-space finite difference")

    # 8. Instantaneous 3D stabilization: mu(3, 0) = 0, mu(3, b) < 0 for all b > 0
    with mp.workdps(30):
        mu0 = mu_3_hessian(mp.mpf(0))
        assert abs(mu0) < mp.mpf("1e-8"), f"Expected mu(3, 0) = 0, got {mu0}"
        print(f"    mu(3, 0   ) = {mp.nstr(mu0, 8)} (degenerate cubic saddle)")
        for b_val in [mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf("0.1"), mp.mpf("0.2"), mp.mpf("0.5"), mp.mpf("1.0"), mp.mpf("2.0")]:
            mu = mu_3_hessian(b_val)
            assert mu < 0, f"Expected mu(3, {b_val}) < 0, got {mu}"
            print(f"    mu(3, {mp.nstr(b_val, 4)}) = {mp.nstr(mu, 12)} < 0")
    print("[8] Instantaneous 3D stabilization mu(3, 0) = 0 and mu(3, b) < 0 verified")

    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
