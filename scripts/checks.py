"""Three extra checks that the paper and the README mention.

Usage: python3 checks.py rods | tangent | halfstep     (any combination; no argument runs all three)

rods      The rod equations of motion in rods.py against an independent SymPy derivation
          (uniform thin rods, Lagrangian written out from the positions of the rod centres).
tangent   The Lyapunov exponent of the 30 pairs of the first analysis with a second method:
          SciPy's DOP853 solver applied to the equations of motion together with their linearized
          (tangent) equations, instead of RK4 with a twin trajectory. Same run length (400 s) and
          the same labels as dp.lyapunov(). Takes about 15 minutes.
halfstep  The model columns of Table 3 (how many of the nine nearby starts fold, without and with
          friction) with the RK4 step halved from 0.001 s to 0.0005 s.
"""
import sys
import time

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

import dp
import rods

REG, WEAK = 0.03, 0.10      # lambda (1/s) over a 400 s run: regular < 0.03 <= weakly chaotic <= 0.10 < chaotic


def verdict(lam):
    return "regular" if lam < REG else ("weakly chaotic" if lam <= WEAK else "chaotic")


def check_rods(n=2000, seed=1):
    t = sp.symbols("t")
    m1, m2, L1, L2, g = sp.symbols("m1 m2 L1 L2 g", positive=True)
    q1, q2 = sp.Function("q1")(t), sp.Function("q2")(t)
    # centres of the two rods; the second rod is hinged at the end of the first
    xc1, yc1 = L1 / 2 * sp.sin(q1), -L1 / 2 * sp.cos(q1)
    xc2, yc2 = L1 * sp.sin(q1) + L2 / 2 * sp.sin(q2), -L1 * sp.cos(q1) - L2 / 2 * sp.cos(q2)
    half = sp.Rational(1, 2)
    T = (half * m1 * (xc1.diff(t) ** 2 + yc1.diff(t) ** 2) + half * (m1 * L1 ** 2 / 12) * q1.diff(t) ** 2
         + half * m2 * (xc2.diff(t) ** 2 + yc2.diff(t) ** 2) + half * (m2 * L2 ** 2 / 12) * q2.diff(t) ** 2)
    V = m1 * g * yc1 + m2 * g * yc2
    Lag = T - V
    A1, A2, W1, W2, Q1, Q2 = sp.symbols("A1 A2 W1 W2 Q1 Q2")
    eqs = [sp.diff(Lag.diff(q.diff(t)), t) - Lag.diff(q) for q in (q1, q2)]
    eqs = [e.subs({q1.diff(t, 2): A1, q2.diff(t, 2): A2}).subs({q1.diff(t): W1, q2.diff(t): W2}).subs({q1: Q1, q2: Q2})
           for e in eqs]
    sol = sp.solve(eqs, [A1, A2], dict=True)[0]
    f_sym = sp.lambdify((Q1, Q2, W1, W2, m1, m2, L1, L2, g), [sol[A1], sol[A2]], "numpy")
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        th = rng.uniform(-np.pi, np.pi, 2)
        w = rng.uniform(-8, 8, 2)
        pm = dict(m1=rng.uniform(0.2, 3), m2=rng.uniform(0.2, 3), L1=rng.uniform(0.2, 2), L2=rng.uniform(0.2, 2))
        ref = np.array(f_sym(th[0], th[1], w[0], w[1], g=9.81, **pm), dtype=float)
        mine = np.array(rods.accel(th[0], th[1], w[0], w[1], **rods.coeffs("rods", **pm)))
        worst = max(worst, np.max(np.abs(ref - mine) / (1 + np.abs(ref))))
    print(f"rods: largest relative difference from the SymPy derivation at {n} random states: {worst:.1e}")
    return worst


def _tangent_rhs():
    """Right-hand side of the point-mass equations of motion plus the tangent equations d(dy)/dt = J(y) dy."""
    th1, th2, w1, w2 = sp.symbols("th1 th2 w1 w2")
    P = dp.PARAMS
    m1, m2, L1, L2, g = P["m1"], P["m2"], P["L1"], P["L2"], P["g"]
    d = th1 - th2
    den = 2 * m1 + m2 - m2 * sp.cos(2 * d)
    a1 = (-g * (2 * m1 + m2) * sp.sin(th1) - m2 * g * sp.sin(th1 - 2 * th2)
          - 2 * sp.sin(d) * m2 * (w2 ** 2 * L2 + w1 ** 2 * L1 * sp.cos(d))) / (L1 * den)
    a2 = (2 * sp.sin(d) * (w1 ** 2 * L1 * (m1 + m2) + g * (m1 + m2) * sp.cos(th1)
                           + w2 ** 2 * L2 * m2 * sp.cos(d))) / (L2 * den)
    f = sp.Matrix([w1, w2, a1, a2])
    J = f.jacobian([th1, th2, w1, w2])
    f_num = sp.lambdify((th1, th2, w1, w2), [a1, a2], "math")
    J_num = sp.lambdify((th1, th2, w1, w2), J, "numpy")

    def rhs(t, z):
        a = f_num(z[0], z[1], z[2], z[3])
        dv = J_num(z[0], z[1], z[2], z[3]) @ z[4:]
        return [z[2], z[3], a[0], a[1], dv[0], dv[1], dv[2], dv[3]]
    return rhs


def tangent_lyapunov(th1_deg, th2_deg, T=400.0, block=1.0, rtol=1e-10, atol=1e-12, seed=0, rhs=None):
    """Largest Lyapunov exponent of one release from rest: the tangent vector is integrated with the
    trajectory (DOP853) and renormalized every `block` seconds."""
    rhs = rhs or _tangent_rhs()
    v = np.random.default_rng(seed).normal(size=4)
    v /= np.linalg.norm(v)
    z = np.r_[np.deg2rad(th1_deg), np.deg2rad(th2_deg), 0.0, 0.0, v]
    total = 0.0
    for k in range(int(round(T / block))):
        s = solve_ivp(rhs, (k * block, (k + 1) * block), z, method="DOP853", rtol=rtol, atol=atol)
        z = s.y[:, -1]
        norm = np.linalg.norm(z[4:])
        total += np.log(norm)
        z[4:] /= norm
    return total / T


def check_tangent(T=400.0):
    from reanalysis_30 import PAIRS
    th1 = np.array([a for a, _ in PAIRS], float)
    th2 = np.array([b for _, b in PAIRS], float)
    twin = dp.lyapunov(dp.initial_state(th1, th2), T=T, dt=0.002)["lam"]
    rhs = _tangent_rhs()
    print(f"tangent: {len(PAIRS)} pairs, {T:g} s each")
    print(" th1  th2 | RK4 + twin | DOP853 + tangent | labels")
    same = 0
    t0 = time.time()
    for i, (a, b) in enumerate(PAIRS):
        lam = tangent_lyapunov(a, b, T=T, rhs=rhs)
        va, vb = verdict(twin[i]), verdict(lam)
        same += va == vb
        print(f"{a:4d} {b:4d} | {twin[i]:7.3f} /s | {lam:13.3f} /s | {va}" + ("" if va == vb else f"  vs  {vb}   <-- differ"),
              flush=True)
    print(f"tangent: same label for {same} of {len(PAIRS)} pairs ({time.time() - t0:.0f} s)")
    return same


def check_halfstep():
    import experiment as X
    for name, tau in (("no friction", 0.0), ("friction", X.TAU_MID)):
        a = X.nearby_folds(tau, dt=0.001)
        b = X.nearby_folds(tau, dt=0.0005)
        print(f"halfstep, {name}: starts that fold (of 9) with dt = 0.001 s: {list(a.values())}")
        print(f"halfstep, {name}: starts that fold (of 9) with dt = 0.0005 s: {list(b.values())}"
              + ("   same" if a == b else "   <-- differ"))


if __name__ == "__main__":
    which = sys.argv[1:] or ["rods", "tangent", "halfstep"]
    if "rods" in which:
        check_rods()
    if "halfstep" in which:
        check_halfstep()
    if "tangent" in which:
        check_tangent()
