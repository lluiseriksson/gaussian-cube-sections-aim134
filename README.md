# Sharp Dimension-Free Upper Bounds and Phase-Transition Geometry for Gaussian Hyperplane Sections of the Cube

[![Verification Suite](https://github.com/lluiseriksson/gaussian-cube-sections-aim134/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/gaussian-cube-sections-aim134/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Self-contained resolution of the sharp dimension-free upper bound problem and local/asymptotic phase-transition geometry for central Gaussian hyperplane sections of the $n$-cube $r B_\infty^n = [-r, r]^n$ (Barthe, Guedon, Mendelson, and Naor 2005; Zvavitch 2008 / AIM Problem 1.34; Konig and Koldobsky 2013).

## Main Results

Let $b = r^2 / 2 > 0$, $Z_b = \int_{-1}^1 e^{-b s^2}\,ds = \sqrt{\pi/b}\operatorname{erf}(\sqrt{b})$, $\varepsilon(b) = 2 e^{-b} / Z_b$, and $\sigma^2(b) = (1 - \varepsilon(b)) / (2b)$. For any unit vector $u \in S^{n-1}$, the normalized Gaussian section functional
$$A(u, \gamma_n[b]) = \frac{r\,\gamma_{n-1}(r B_\infty^n \cap u^\perp)}{\sqrt{2\pi}\,\operatorname{erf}(r/\sqrt{2})^n} = \frac{1}{\pi}\int_0^\infty \prod_{j=1}^n \varphi_b(u_j t)\,dt$$
satisfies the following theorems across all dimensions $n \ge 2$ and all radii $r = \sqrt{2b} \ge 0$:

1. **Theorem 1 (Self-Contained Global Sharp Dimension-Free Upper Bound):** Let $\lambda_0 = 0.196262745577431823778117585\ldots$ ($r_0 = \sqrt{2\lambda_0} = 0.626518548133144776057378303\ldots$) be the unique positive solution of $M_2(b) = L(b)$, where $M_2(b) = A(u_2, \gamma_n[b])$ and $L(b) = \lim_{n \to \infty} A(u_n, \gamma_n[b]) = (\sqrt{2\pi}\,\sigma(b))^{-1}$. For every $b \ge 0$, every $n \ge 2$, and every $u \in S^{n-1}$,
   $$A(u, \gamma_n[b]) \le \max\{M_2(b),\, L(b)\},$$
   with $A(u, \gamma_n[b]) \le L(b)$ for all $b \ge \lambda_0$ (asymptotically sharp as $n \to \infty$) and $A(u, \gamma_n[b]) \le M_2(b)$ for all $b \in [0, \lambda_0]$ (sharp at $u_2$).
   - **Corollary (Strict Improvement over the BGMN / Zvavitch Bound at $r = 1$):** For the standard unit cube $B_\infty^n$ ($r = 1$, $b = 1/2$), this bound strictly improves the Barthe, Guedon, Mendelson, and Naor (2005) / Zvavitch (2008) upper bound $\gamma_{n-1}(\sqrt{\frac{n}{n-1}} B_\infty^{n-1})$ for every $n \ge 3$, reducing the asymptotic prefactor from $2.0878871026\ldots$ to $1.8533616766\ldots$ (an $11.233\%$ reduction; the prior bound exceeds the sharp limit by $12.654\%$).

2. **Theorem 2 (Exact Threshold Uniqueness, Universal Platykurticity, and Characteristic ODE):** The crossing $\lambda_0$ is unique; the truncated Gaussian $X^{(b)}$ is strictly platykurtic for every $b > 0$ via the exact identity $4 b^2 \kappa_4(X^{(b)}) = \varepsilon(b)(3 - 2b - 3\varepsilon(b)) < 0$; and $\varphi_b$ satisfies the linear ODE $\varphi_b'(t) + \frac{t}{2b}\varphi_b(t) = \frac{\varepsilon(b)}{2b}\sin t$, yielding analytic Gaussian sub-dominance on $(0, 2\pi]$ for all $b > 3/2$ and sharp second-order integration-by-parts decay.

3. **Theorem 3 (Universal Minimality of Coordinate Hyperplanes):** For every $b \ge 0$, every $n \ge 2$, and every $u \in S^{n-1}$, $A(u, \gamma_n[b]) \ge 1 / Z_b$, with equality if and only if $u = \pm e_j$ (proved via monotone Gaussian transport, coarea, and Borell's Gaussian isoperimetric inequality).

4. **Theorem 4 (First-Order Phase-Transition Geometry and Exact Standard-Cube Threshold $n = 6$):**
   - For every $b \ge 0$ and every $n \ge 2$, $u_2 = \frac{1}{\sqrt{2}}(1,1,0,\ldots,0)$ is a strict cusp local maximizer with exact negative directional derivative along every tangent direction $v \in T_{u_2} S^{n-1}$.
   - At $b = 0$, $u_3 = \frac{1}{\sqrt{3}}(1,1,1)$ has vanishing tangential Hessian $\mu(3,0) = 0$; as $b \to 0^+$, $\mu(3,b) = -\frac{3\sqrt{3}}{8} b + O(b^2) < 0$ (instantaneous 3D stabilization).
   - For every fixed $n \ge 3$, $u_n$ is the unique global maximizer (up to signs) for all sufficiently large $b \ge b_0(n)$ (proved via geodesic convexity, Reynolds transport second variation, and an exact bivariate quadratic-form bound).
   - At the standard cube $r = 1$ ($b = 1/2$), $A(u_n, \gamma_n[1/2]) > A(u_2, \gamma_n[1/2])$ holds if and only if $n \ge 6$ across all $n \ge 2$, certified via FLINT-Arb enclosures for $n \le 12$ and an explicit analytic lower bound for all $n \ge 13$.

## Five-Layer Verification Architecture

| Layer | Artifact | Scope & Guarantee |
| :--- | :--- | :--- |
| 1 | `verify/verify_zero_float.py` | Zero-float (`AST=(0,0,0)`) FLINT-Arb (`arb`/`acb`) + exact rational `Fraction` continuum certification of all compact domains, analytic tail bounds, tiny corner closure, and $r=1$ crossover threshold |
| 2 | `verify/hp_check.py` | Independent 50-digit `mpmath` cross-check (`HP_ALL_PASS`) |
| 3 | `tests/test_gaussian_cube.py` | `pytest -W error` suite including adversarial negative controls |
| 4 | `lean/GaussianCubeSections.lean` | Lean 4.36.0 `Init`-only formalization (`-DwarningAsError=true`, 21 theorems, zero `sorry`/`admit`/`native_decide`, all axioms audited $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$) |
| 5 | `paper/main.tex`, `paper/main.pdf` | Publication-grade manuscript documenting every analytic inequality, tail bound, cutoff, and certified margin |

## Reproducing All Checks

```bash
python -u verify/verify_zero_float.py
python -u verify/hp_check.py
pytest -W error -v
cd lean && lake build
```

## License

MIT License (see `LICENSE`).
