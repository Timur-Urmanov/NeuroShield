"""Re-optimisation of the exit strategy with the V3 mechanisms (differential evolution).
The v2 optimum was tuned for v2 physics and the centreline criterion; with the contour criterion and lungs it
must be searched again.  Search space = v2 controls + roll manoeuvre + run-up length.
Usage: python reopt3.py <config> [<config> ...]   configs: see CFG.   Output: data/reopt3_<config>.json
"""
import os, sys, time, json
import numpy as np
from scipy.optimize import differential_evolution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex3 import HYPOTHESES
from common3 import BASE2, OPT2, DAT, save, pmap, evaluate, load


def kw_cal():
    try:
        return load("validation3.json")["calibration"]["k_W_set1"]
    except Exception:
        return None


def cfg(name):
    L = dict(BASE2, lungs=True, contour=True, roll_model=True)
    if name == "contour_P120": return dict(BASE2, contour=True, roll_model=True)
    if name == "lungs_P120": return L
    if name == "lungs_P160": return dict(L, P_spec=160.0)
    if name.startswith("phys_"):
        h = {"A": "A_ectotherm", "B": "B_gigantotherm", "C": "C_intermediate", "D": "D_endotherm"}[name[5]]
        return dict(L, physiology=True, phys=dict(HYPOTHESES[h], k_W=kw_cal()))
    raise ValueError(name)


BOUNDS = [(20, 90), (20, 90), (0, 12), (-1, 1), (0, 1), (0, 1.2), (0, 60), (0, 1), (0, 90), (2, 15), (20, 150)]
NAMES = ["gam1", "gam2", "d_switch", "curv_amp", "curv_mode", "curv_t0", "gam_post", "flip_after", "roll", "roll_depth", "runup"]


def x2(x):
    c = dict(gam1=x[0], gam2=x[1], d_switch=x[2], curv_amp=x[3], curv_mode=int(round(x[4])), curv_t0=x[5],
             gam_post=x[6], flip_after_exit=int(round(x[7])), roll=x[8], roll_depth=x[9], roll_rate=60.0)
    return c, float(x[10])


def optimise(name, maxiter=10, popsize=7):
    akw = cfg(name); hist = []
    t0 = time.time()

    def vec(X):
        X = X.T
        jobs = [(akw, *x2(x), dict(dt=2.5e-4)) for x in X]
        res = pmap(jobs)
        f = []
        for x, r in zip(X, res):
            c = r.get("max_clear", -20.0)
            if c is None or not np.isfinite(c): c = -20.0
            hist.append(dict(x=list(map(float, x)), clear=c, frac=r.get("max_frac_out", 0),
                             E_an=r.get("E_an_used_exit"), v=r.get("v_head_exit")))
            f.append(-c)
        return np.array(f)

    # seed the population with the v2 optimum (no roll, run-up 80)
    de = differential_evolution(vec, BOUNDS, popsize=popsize, maxiter=maxiter, tol=1e-3, seed=3, polish=False,
                                vectorized=True, updating="deferred", init="sobol",
                                x0=[OPT2["gam1"], OPT2["gam2"], OPT2["d_switch"], OPT2["curv_amp"], 0, OPT2["curv_t0"],
                                    OPT2["gam_post"], 1, 0, 8, 80])
    c, ru = x2(de.x)
    rb = evaluate((akw, c, ru, dict(dt=2.5e-4)))
    rb2 = evaluate((akw, c, ru, dict(dt=1.25e-4)))
    r_v2 = evaluate((akw, OPT2, 80.0, dict(dt=2.5e-4)))
    out = dict(config=name, ctrl=c, runup=ru, result=rb, result_dt_half=dict(clear=rb2["max_clear"]),
               v2_optimum_here=r_v2["max_clear"], nfev=int(de.nfev), cpu_s=time.time() - t0, history=hist,
               k_W=akw.get("phys", {}).get("k_W") if akw.get("phys") else None)
    save(out, "reopt3_%s.json" % name)
    print(name, "best", c, ru, rb["max_clear"], "(dt/2: %.3f)" % rb2["max_clear"], "v2-opt here", r_v2["max_clear"],
          "nfev", de.nfev, flush=True)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:] or ["contour_P120", "lungs_P120", "lungs_P160"]:
        optimise(n)
