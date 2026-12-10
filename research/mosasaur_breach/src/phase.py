"""§5  Regime maps (phase diagrams), critical values, dimensionless collapse."""
import json, os, time
import numpy as np
from common import BASE, scaled, pmap, evaluate, DAT, animal
from flex import RHO, G, NU

BEST = dict(gam1=40, flip_after_exit=1, gam_post=10)     # best simple strategy found in §3 (flex)
VERT = dict(gam1=90)
DT = 2.5e-4


def dimless(akw, r):
    """dimensionless groups of a run."""
    an = animal(**akw)
    L = an.L; M = an.M
    v = r.get("v_head_exit", np.nan)
    Fr = v / np.sqrt(G * L)
    Pi = an.P_max / (M * G * np.sqrt(G * L))                       # relative muscle power
    Re = v * L / NU
    Cf = 0.075 / (np.log10(max(Re, 1e5)) - 2) ** 2
    Dstar = 0.5 * RHO * Cf * an.p["form"] * an.p["k_swim"] * an.per.sum() * L / M   # drag number (L / drag length)
    sigma = an.rho_mean / RHO
    mu_a = RHO * np.pi * (an.w ** 2).sum() * an.ds / M             # normal added mass / body mass
    St = 2 * an.p["f_max"] * an.p["heave"] / max(v, 1e-3)
    # terminal Froude number from power balance in deep water (eta ~0.7 representative)
    vt = (2 * 0.7 * an.P_max / (RHO * Cf * an.p["form"] * an.p["k_swim"] * an.per.sum())) ** (1 / 3)
    return dict(Fr=Fr, Pi=Pi, Re=Re, Dstar=Dstar, sigma=sigma, mu_a=mu_a, St=St, Fr_t=vt / np.sqrt(G * L))


def rigid_if0(akw):
    """flex = 0 means a rigid body: use the single-link model (zero joint range with stops is numerically degenerate)."""
    return dict(akw, NL=1, flex=0.5) if akw.get("flex", 1) == 0 else akw


def grid(name, axes, make):
    """axes: dict name->values ; make(**point) -> (akw, ctrl, runup, dt)"""
    keys = list(axes)
    pts = [dict(zip(keys, v)) for v in np.array(np.meshgrid(*[axes[k] for k in keys], indexing="ij")).reshape(len(keys), -1).T]
    jobs = [make(**p) for p in pts]
    jobs = [(a, c, ru, dt if isinstance(dt, dict) else dict(dt=float(dt))) for a, c, ru, dt in jobs]
    res = pmap(jobs)
    rows = []
    for p, j, r in zip(pts, jobs, res):
        d = {**r, **{k: float(v) for k, v in p.items()}}
        if "error" not in r:
            d.update(dimless(j[0], r))
        rows.append(d)
    print(name, "done", flush=True)
    return dict(axes={k: list(map(float, v)) for k, v in axes.items()}, rows=rows)


def bisect(fun, lo, hi, n=9):
    """fun(x) -> clearance (monotone assumed only locally; the bracket is checked)."""
    flo, fhi = fun(lo), fun(hi)
    hist = [(lo, flo), (hi, fhi)]
    if np.sign(flo) == np.sign(fhi):
        return dict(x=None, bracket=[lo, hi], f=[flo, fhi], hist=hist)
    for _ in range(n):
        mid = 0.5 * (lo + hi); fm = fun(mid); hist.append((mid, fm))
        if np.sign(fm) == np.sign(flo): lo, flo = mid, fm
        else: hi, fhi = mid, fm
    return dict(x=0.5 * (lo + hi), bracket=[lo, hi], hist=hist)


if __name__ == "__main__":
    t0 = time.time(); OUT = {}
    Ls = [3, 4, 5, 6.5, 8, 10, 13, 16, 18]
    Ps = [40, 60, 80, 100, 120, 150, 200, 250, 320, 400]
    for tag, ctrl in [("vertical", VERT), ("best", BEST)]:
        OUT[f"L_P_{tag}"] = grid(f"L x P_spec ({tag})", dict(L=Ls, P=Ps),
            lambda L, P, ctrl=ctrl: (scaled(L, P_spec=P), ctrl, 6.0 * L, DT * min(1, L / 13)))
    OUT["angle_runup"] = grid("angle x runup/L", dict(angle=[20, 30, 40, 45, 50, 60, 75, 90], ru=[0.5, 1, 1.5, 2, 3, 4, 6, 9]),
        lambda angle, ru: (BASE, dict(gam1=angle, flip_after_exit=1 if angle < 75 else 0, gam_post=max(angle - 30, 0)),
                           ru * 13.0, DT))
    OUT["drag_P"] = grid("k_swim x P_spec (best)", dict(k=[1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0], P=[60, 80, 100, 120, 150, 200, 250, 320]),
        lambda k, P: (dict(BASE, k_swim=k, P_spec=P), BEST, 80.0, DT))
    OUT["flex_P"] = grid("flexibility x P_spec (best + active arch)", dict(flex=[0.0, 0.25, 0.5, 1.0, 1.5, 2.5], P=[100, 120, 140, 160, 200]),
        lambda flex, P: (rigid_if0(dict(BASE, flex=flex, P_spec=P)), dict(BEST, curv_amp=1.0, curv_mode=0, curv_t0=0.0), 80.0, DT))
    OUT["flex_P_nocurl"] = grid("flexibility x P_spec (best, no arch)", dict(flex=[0.0, 0.25, 0.5, 1.0, 1.5, 2.5], P=[100, 120, 140, 160, 200]),
        lambda flex, P: (rigid_if0(dict(BASE, flex=flex, P_spec=P)), BEST, 80.0, DT))
    json.dump(OUT, open(os.path.join(DAT, "phase.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("grids", time.time() - t0, flush=True)

    # ---------------- critical values around the base case (single parameter, others at base)
    crit = {}
    def clr(akw, ctrl, ru=80.0):
        return evaluate((akw, ctrl, ru, dict(dt=DT * min(1.0, akw["L"] / 13.0))))["max_clear"]
    for tag, ctrl in [("vertical", VERT), ("best", BEST)]:
        crit[f"P_spec|{tag}"] = bisect(lambda P: clr(dict(BASE, P_spec=P), ctrl), 60.0, 400.0)
        crit[f"k_swim|{tag}"] = bisect(lambda k: clr(dict(BASE, k_swim=k), ctrl), 0.6, 3.0)
        crit[f"mass|{tag}"] = bisect(lambda m: clr(dict(BASE, mass=m), ctrl), 4000.0, 14000.0)
        crit[f"L(isometric)|{tag}"] = bisect(lambda L: clr(scaled(L), ctrl, 6.0 * L), 3.0, 18.0)
        print(tag, {k: v["x"] for k, v in crit.items()}, flush=True)
    crit["runup|best"] = bisect(lambda ru: clr(BASE, BEST, ru), 10.0, 200.0)
    OUT["critical"] = crit
    json.dump(OUT, open(os.path.join(DAT, "phase.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("total", time.time() - t0)
