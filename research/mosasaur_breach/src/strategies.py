"""§3  Alternative jump strategies for the base mosasaur, rigid vs flexible, optimisation, minimum energy."""
import sys, os, json, time
import numpy as np
from scipy.optimize import differential_evolution
from common import BASE, OPT, CONS, pmap, evaluate, DAT, FIG

DT = dict(dt=2.5e-4)
RUN = 80.0
OUT = {}


def fam(name, ctrls, akw=BASE, runup=RUN):
    jobs = [(akw, c, runup, DT) for c in ctrls]
    res = pmap(jobs)
    rows = [dict(ctrl=c, **r) for c, r in zip(ctrls, res)]
    best = max(rows, key=lambda r: r.get("max_clear", -99))
    print(f"{name:45s} n={len(rows):3d} best clear={best['max_clear']:+.2f} m frac={best['max_frac_out']:.3f}"
          f" ctrl={best['ctrl']}", flush=True)
    return dict(rows=rows, best=best)


if __name__ == "__main__":
    t0 = time.time()
    rigid = dict(BASE, NL=1)
    fams = {}
    for tag, akw in [("flex", BASE), ("rigid", rigid)]:
        F = {}
        F["1 вертикаль, ориентация удерживается"] = fam(f"[{tag}] vertical", [dict(gam1=90)], akw)
        F["2 постоянный угол"] = fam(f"[{tag}] constant angle",
                                     [dict(gam1=g) for g in range(20, 90, 5)], akw)
        F["3 крутой разгон + переориентация"] = fam(f"[{tag}] steep then turn",
            [dict(gam1=g1, gam2=g2, d_switch=d) for g1 in (75, 90) for g2 in (35, 45, 55, 65) for d in (1, 2, 4, 6)], akw)
        F["5 ласты после выхода головы"] = fam(f"[{tag}] flippers after head exit",
            [dict(gam1=g, flip_after_exit=1, gam_post=gp) for g in (35, 40, 45, 50, 60, 75, 90)
             for gp in (0, 10, 20, 30, 45)], akw)
        if tag == "flex":
            F["4 активный изгиб при выходе"] = fam(f"[{tag}] active curvature",
                [dict(gam1=g, curv_amp=a, curv_mode=m, curv_t0=t0_)
                 for g in (35, 40, 45, 50, 60, 90) for a in (-1, -0.5, 0.5, 1) for m in (0, 1) for t0_ in (0, 0.3, 0.6, 0.9)], akw)
            F["6 без ласт, руление изгибом тела"] = fam(f"[{tag}] no flippers, body steering",
                [dict(gam1=g, use_flip=0, use_body_steer=1) for g in (35, 45, 60, 90)], dict(akw, S_fore=0.0, S_hind=0.0))
        fams[tag] = F
    OUT["families"] = {tag: {k: dict(best=v["best"], rows=v["rows"]) for k, v in F.items()} for tag, F in fams.items()}
    json.dump(OUT, open(os.path.join(DAT, "strategies.json"), "w"), indent=1, ensure_ascii=False, default=float)

    # ---------------- combined optimisation (differential evolution), flexible body
    bounds = [(20, 90), (20, 90), (0, 6), (-1, 1), (0, 1), (0, 1.2), (0, 60), (0, 1)]
    names = ["gam1", "gam2", "d_switch", "curv_amp", "curv_mode", "curv_t0", "gam_post", "flip_after"]

    def x2ctrl(x):
        return dict(gam1=x[0], gam2=x[1], d_switch=x[2], curv_amp=x[3], curv_mode=int(round(x[4])),
                    curv_t0=x[5], gam_post=x[6], flip_after_exit=int(round(x[7])))

    history = []

    def batch_obj(X):
        X = np.atleast_2d(X)
        jobs = [(BASE, x2ctrl(x), RUN, DT) for x in X]
        res = pmap(jobs)
        f = []
        for x, r in zip(X, res):
            c = r.get("max_clear", -20.0)
            history.append(dict(x=list(map(float, x)), clear=c, frac=r.get("max_frac_out", 0)))
            f.append(-c)
        return np.array(f)

    class VecObj:
        def __call__(self, x):         # scalar fallback (not used with vectorized=True)
            return batch_obj(x)[0]

    def vec(X):                        # scipy vectorized: X shape (n_params, S)
        return batch_obj(X.T)

    de = differential_evolution(vec, bounds, popsize=7, maxiter=10, tol=1e-3, seed=1, polish=False,
                                vectorized=True, updating="deferred", init="sobol")
    best = x2ctrl(de.x)
    rb = evaluate((BASE, best, RUN, DT))
    OUT["optimum_flex"] = dict(ctrl=best, result=rb, nfev=int(de.nfev), history=history)
    print("DE optimum (flex):", best, rb["max_clear"], rb["max_frac_out"], flush=True)
    # same controls on the rigid body (curvature has no effect there)
    rr = evaluate((rigid, best, RUN, DT))
    OUT["optimum_on_rigid"] = rr
    json.dump(OUT, open(os.path.join(DAT, "strategies.json"), "w"), indent=1, ensure_ascii=False, default=float)

    # ---------------- minimum muscle energy for full clearance
    print("minimum-energy search", flush=True)
    emin = {}
    for tag, akw in [("base P=120", BASE), ("base P=160", dict(BASE, P_spec=160.0)),
                     ("base P=200", dict(BASE, P_spec=200.0)), ("optimistic", OPT)]:
        ctrls = []; meta = []
        for ru in (10, 15, 20, 30, 40, 60, 80, 120):
            for g in (30, 40, 50, 60, 75, 90):
                for fl in (0, 1):
                    c = dict(gam1=g, flip_after_exit=fl, gam_post=max(g - 20, 0))
                    ctrls.append(c); meta.append((ru, g, fl))
        jobs = [(akw, c, float(m[0]), DT) for c, m in zip(ctrls, meta)]
        res = pmap(jobs)
        rows = [dict(runup=m[0], gam1=m[1], flip=m[2], **r) for m, r in zip(meta, res)]
        ok = [r for r in rows if r.get("max_clear", -1) > 0]
        best = min(ok, key=lambda r: r["E_at_fullexit"]) if ok else None
        emin[tag] = dict(rows=rows, best=best)
        print(tag, "full-exit cases:", len(ok), "min energy:",
              None if best is None else (best["E_at_fullexit"] / 1e6, best["runup"], best["gam1"], best["flip"]), flush=True)
    OUT["min_energy"] = emin
    json.dump(OUT, open(os.path.join(DAT, "strategies.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("total time", time.time() - t0)
