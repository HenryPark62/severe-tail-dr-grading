"""Numerical checks of the population results added in Section 4 (2026-11-11).

Random posteriors (K = 3..7, Dirichlet), the symmetric two-grade cost and random
nonnegative cost matrices. Checked claims:

  frontier    p*_lambda minimizes KL(eta||p) subject to a.p <= T(lambda)   (Theorem frontier)
  envelope    dCE/dlambda = -lambda dT/dlambda, i.e. V'(t) = -lambda       (Theorem frontier)
  mlr         p_j/p_k nondecreasing in lambda when a_j < a_k                (Theorem decision)
  decision    a and eta of the arg-max nonincreasing in lambda              (Theorem decision)
  mode_in_M   a mode of eta in M stays a mode                              (Theorem decision)
  mmatrix     nu > 0  <=>  N is a nonsingular M-matrix (PD if symmetric)    (Theorem inverse)
  lambda0     nu > 0  <=>  lambda < sum eta_k / a_k                         (Theorem inverse)
  inverse     eta = N^{-1}1 / 1'N^{-1}1 when nu > 0                          (Theorem inverse)
  image       N an M-matrix at a random p  =>  de-tilted eta maps back to p (Theorem inverse)
  sharp_T     lambda (T - a_min) -> 1 - eta_M                               (Proposition sharp)
  sharp_kl    KL asymptotics for small and large lambda                     (Proposition sharp)
  rps_proper  CE + c * squared-CDF is minimized by eta                      (Proposition comparators)
  waterfill   CDW-CE optimum p_k = (1 - w_k/mu)_+                           (Proposition comparators)

Prints the number of failures per claim; all should be zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from mpmath import log as mlog
from mpmath import mp, mpf
from scipy.optimize import brentq, minimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "revision_detilt_20261111"
mp.dps = 60


def two_grade(k: int) -> np.ndarray:
    g = np.arange(k)
    return (np.abs(g[:, None] - g[None, :]) >= 2).astype(float)


def tilt(eta: np.ndarray, cost: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    a = cost.T @ eta
    if lam == 0:
        return eta.copy(), 1.0
    f = lambda nu: np.sum(eta / (nu + lam * a)) - 1.0
    lo = -lam * a.min()
    hi = 1.0
    while f(hi) > 0:
        hi *= 2
    nu = brentq(f, lo + 1e-14 * max(1.0, abs(lo)), hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    p = eta / (nu + lam * a)
    return p / p.sum(), nu


def tilt_mp(eta: np.ndarray, a: np.ndarray, lam: float):
    e = [mpf(float(x)) for x in eta]
    s = sum(e)
    e = [x / s for x in e]
    c = [mpf(float(x)) for x in a]
    lam = mpf(lam)
    f = lambda nu: sum(x / (nu + lam * y) for x, y in zip(e, c)) - 1
    lo, hi = -lam * min(c) + mpf(10) ** -50, mpf(2)
    while f(hi) > 0:
        hi *= 2
    for _ in range(400):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    nu = (lo + hi) / 2
    return e, [x / (nu + lam * y) for x, y in zip(e, c)]


def random_case(rng: np.random.Generator, symmetric: bool):
    k = int(rng.integers(3, 8))
    eta = rng.dirichlet(np.full(k, rng.choice([0.3, 1.0, 3.0])))
    eta = np.clip(eta, 1e-6, None)
    eta /= eta.sum()
    if symmetric:
        cost = two_grade(k)
    else:
        cost = rng.random((k, k)) * (rng.random((k, k)) < 0.6)
        np.fill_diagonal(cost, 0.0)
    return eta, cost


def waterfill(w: np.ndarray) -> np.ndarray:
    ws = np.sort(w)
    for m in range(len(w), 1, -1):
        mu = ws[:m].sum() / (m - 1)
        if ws[m - 1] < mu and (m == len(w) or ws[m] >= mu):
            return np.clip(1.0 - w / mu, 0.0, None)
    return (w == ws[0]).astype(float) / (w == ws[0]).sum()


def main(n_cases: int = 1500, seed: int = 20261111) -> None:
    rng = np.random.default_rng(seed)
    fails = {k: 0 for k in ["frontier", "envelope", "mlr", "decision", "mode_in_M", "mmatrix", "lambda0",
                            "inverse", "image", "sharp_T", "sharp_kl_small", "sharp_kl_large", "rps_proper", "waterfill"]}
    cases = 0
    for t in range(n_cases):
        eta, cost = random_case(rng, symmetric=(t % 2 == 0))
        k = len(eta)
        a = cost.T @ eta
        if np.allclose(a, a[0]):
            continue
        cases += 1
        lams = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 50)])
        fits = [tilt(eta, cost, lam) for lam in lams]
        probs = np.array([f[0] for f in fits])
        nus = np.array([f[1] for f in fits])

        for j in range(k):
            for m in range(k):
                if a[j] < a[m] - 1e-12:
                    r = probs[:, j] / probs[:, m]
                    fails["mlr"] += int(np.any(np.diff(r) < -1e-9 * r[:-1]))
        mode = probs.argmax(axis=1)
        fails["decision"] += int(np.any(np.diff(a[mode]) > 1e-12) or np.any(np.diff(eta[mode]) > 1e-12))
        in_m = a <= a.min() + 1e-15
        if in_m[eta.argmax()]:
            fails["mode_in_M"] += int(np.any(probs[:, eta.argmax()] < probs.max(axis=1) - 1e-12))

        lam0 = np.inf if a.min() <= 0 else float(np.sum(eta / a))
        for lam, p, nu in zip(lams[1:], probs[1:], nus[1:]):
            if abs(nu) < 1e-8:
                continue
            n_mat = np.diag(1.0 / p) - lam * cost.T
            mm = bool(np.all(np.linalg.eigvals(n_mat).real > 0))
            if t % 2 == 0:
                mm = mm and bool(np.all(np.linalg.eigvalsh(n_mat) > 0))
            fails["mmatrix"] += int(mm != (nu > 0))
            if abs(lam - lam0) > 1e-6 * lam0:
                fails["lambda0"] += int((nu > 0) != (lam < lam0))
            if nu > 1e-6:
                x = np.linalg.solve(n_mat, np.ones(k))
                fails["inverse"] += int(np.max(np.abs(x / x.sum() - eta)) > 1e-6)

        for lam in (0.3, 2.0, 10.0):
            q = rng.dirichlet(np.ones(k))
            n_mat = np.diag(1.0 / q) - lam * cost.T
            if np.all(np.linalg.eigvals(n_mat).real > 0):
                x = np.linalg.solve(n_mat, np.ones(k))
                e2 = x / x.sum()
                p2, nu2 = tilt(e2, cost, lam)
                fails["image"] += int(e2.min() <= 0 or nu2 <= 0 or np.max(np.abs(p2 - q)) > 1e-7)

        for lam in (0.5, 3.0, 20.0):
            p, _ = tilt(eta, cost, lam)
            target = a @ p
            kl = lambda z: float(np.sum(eta * np.log(eta / (np.exp(z - z.max()) / np.exp(z - z.max()).sum()))))
            con = {"type": "ineq", "fun": lambda z: target - a @ (np.exp(z - z.max()) / np.exp(z - z.max()).sum())}
            best = np.inf
            for _ in range(3):
                r = minimize(kl, np.log(rng.dirichlet(np.ones(k))), constraints=[con], method="SLSQP",
                             options={"ftol": 1e-12, "maxiter": 500})
                if r.success and con["fun"](r.x) > -1e-8:
                    best = min(best, r.fun)
            fails["frontier"] += int(best < float(np.sum(eta * np.log(eta / p))) - 1e-6)

            h = 1e-5 * lam
            ce = lambda l: float(-(eta * np.log(tilt(eta, cost, l)[0])).sum())
            dce = (ce(lam + h) - ce(lam - h)) / (2 * h)
            z = float((p ** 2 / eta).sum())
            qd = p ** 2 / eta / z
            dt = -z * float(qd @ a ** 2 - (qd @ a) ** 2)
            fails["envelope"] += int(abs(dce + lam * dt) > 1e-5 * max(1.0, abs(lam * dt)))

        # sharp asymptotics (high precision)
        gap = float(np.min(a[~in_m] - a.min()))
        lam_big = 1e6 / gap
        e_mp, p_mp = tilt_mp(eta, a, lam_big)
        t_val = sum(mpf(float(x)) * y for x, y in zip(a, p_mp))
        eta_m = float(eta[in_m].sum())
        fails["sharp_T"] += int(abs(float(mpf(lam_big) * (t_val - mpf(float(a.min())))) - (1 - eta_m)) > 1e-4 * (1 - eta_m))
        kl_big = float(sum(x * mlog(x / y) for x, y in zip(e_mp, p_mp)))
        pred = eta_m * np.log(eta_m) + (1 - eta_m) * np.log(lam_big) + float(np.sum(eta[~in_m] * np.log(a[~in_m] - a.min())))
        fails["sharp_kl_large"] += int(abs(kl_big - pred) > 1e-3)
        lam_small = 1e-4
        e_mp, p_mp = tilt_mp(eta, a, lam_small)
        kl_small = float(sum(x * mlog(x / y) for x, y in zip(e_mp, p_mp)))
        var = float(eta @ (a - eta @ a) ** 2)
        fails["sharp_kl_small"] += int(var > 1e-8 and abs(kl_small / (lam_small ** 2 * var / 2) - 1) > 1e-2)

        # comparators
        g = np.arange(k)
        for c in (0.5, 1.0, 2.0):
            obj = lambda z: float(-(eta * np.log(np.exp(z - z.max()) / np.exp(z - z.max()).sum())).sum()
                                  + c / k * sum(eta[y] * np.sum((np.cumsum(np.exp(z - z.max()) / np.exp(z - z.max()).sum()) - (g >= y)) ** 2)
                                                for y in range(k)))
            r = minimize(obj, rng.normal(size=k), method="BFGS", options={"gtol": 1e-10})
            pr = np.exp(r.x - r.x.max())
            pr /= pr.sum()
            fails["rps_proper"] += int(np.max(np.abs(pr - eta)) > 1e-4)
        alpha = float(rng.choice([0.5, 1.0, 2.0]))
        w = np.array([eta @ np.abs(j - g) ** alpha for j in g])
        pw = waterfill(w)
        f = lambda q: float(-np.sum(w * np.log(np.clip(1 - q, 1e-15, None))))
        best = np.inf
        for _ in range(4):
            r = minimize(f, rng.dirichlet(np.ones(k)), method="SLSQP", bounds=[(0, 1 - 1e-9)] * k,
                         constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1}], options={"ftol": 1e-14, "maxiter": 1000})
            if r.success:
                best = min(best, r.fun)
        fails["waterfill"] += int(f(pw) > best + 1e-7)

    result = {"cases": cases, "failures": fails}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "theory_extension_checks.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
